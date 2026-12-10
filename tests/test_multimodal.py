import base64
import io
import json

import httpx
import pytest
from PIL import Image
from pytrio.types import SampleResponse, SampleSequence

from pytrio_shim import anthropic, chat, multimodal, responses, template
from pytrio_shim.shim import Shim, create_app
from rondo import trajectory
from samples import MODEL, read_sse

SID = "multimodal-session"


class ImageProcessor:
    merge_size = 2

    def get_number_of_image_patches(self, height, width, images_kwargs):
        assert (height, width, images_kwargs) == (4, 4, {})
        return 16


def png(mode="RGB"):
    image = Image.new(mode, (4, 4), (255, 0, 0, 128) if mode == "RGBA" else "red")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def uri(data=None):
    return multimodal.data_uri(data or png(), "image/png")


def test_image_encoder_builds_visual_chunks_and_caches_by_content(tokenizer):
    encoder = multimodal.ImageEncoder(tokenizer, ImageProcessor())
    messages = [{"role": "user", "content": [
        {"type": "text", "text": "Look at this."},
        {"type": "image", "image": uri()},
    ]}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    tokens = tokenizer.encode(text, add_special_tokens=False)

    prompt = encoder.prompt(tokens, messages)

    assert len(prompt) == len(tokens) + 3
    assert len(prompt.model_input) == len(prompt)
    images = [chunk for chunk in prompt.model_input.chunks if isinstance(chunk, multimodal.trio.ImageChunk)]
    assert len(images) == 1 and images[0].expected_tokens == 4
    assert images[0].data == png() and images[0].format == "png"
    assert encoder.prepare(uri()) is encoder.prepare(uri())


def test_image_encoder_flattens_alpha_onto_white(tokenizer):
    encoder = multimodal.ImageEncoder(tokenizer, ImageProcessor())
    asset = encoder.prepare(uri(png("RGBA")))
    with Image.open(io.BytesIO(asset.data)) as image:
        assert image.mode == "RGB"
        assert image.getpixel((0, 0)) == (255, 127, 127)


def test_image_encoder_rejects_mismatched_format_even_after_a_cache_hit(tokenizer):
    encoder = multimodal.ImageEncoder(tokenizer, ImageProcessor())
    encoder.prepare(uri())
    with pytest.raises(AssertionError, match="declared format"):
        encoder.prepare(multimodal.data_uri(png(), "image/jpeg"))


def test_image_encoder_converts_gif_to_png(tokenizer):
    buffer = io.BytesIO()
    Image.new("P", (4, 4), 1).save(buffer, format="GIF")
    encoder = multimodal.ImageEncoder(tokenizer, ImageProcessor())
    asset = encoder.prepare(multimodal.data_uri(buffer.getvalue(), "image/gif"))
    assert asset.format == "png"
    with Image.open(io.BytesIO(asset.data)) as image:
        assert image.format == "PNG" and image.mode == "RGB"


def test_text_prompts_do_not_require_an_image_marker():
    class TextTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [1, 2]

    encoder = multimodal.ImageEncoder(TextTokenizer())
    prompt = encoder.prompt([3, 4], [])
    assert prompt.tokens == [3, 4] and not prompt.has_images


@pytest.mark.parametrize("api", ["responses", "chat", "anthropic"])
def test_frontends_preserve_inline_images(api):
    if api == "responses":
        body = {"input": [{"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "Look"},
            {"type": "input_image", "image_url": uri()},
        ]}], "tools": []}
        messages, _ = responses.parse_request(body)
    elif api == "chat":
        body = {"messages": [{"role": "user", "content": [
            {"type": "text", "text": "Look"},
            {"type": "image_url", "image_url": {"url": uri()}},
        ]}], "tools": []}
        messages, _ = chat.parse_request(body)
    else:
        body = {"messages": [{"role": "user", "content": [
            {"type": "text", "text": "Look"},
            {"type": "image", "source": {
                "type": "base64", "media_type": "image/png",
                "data": base64.b64encode(png()).decode(),
            }},
        ]}], "tools": []}
        messages, _ = anthropic.parse_request(body)
    content = messages[-1]["content"]
    assert isinstance(content, list)
    assert [part["type"] for part in content] == ["text", "image"]
    assert content[1]["image"] == uri()


def test_responses_preserves_mcp_tool_images():
    body = {"input": [{
        "type": "function_call_output",
        "call_id": "call_1",
        "output": [{"type": "image", "data": base64.b64encode(png()).decode(), "mimeType": "image/png"}],
    }]}
    messages, _ = responses.parse_request(body)
    assert messages == [{"role": "tool", "content": [{"type": "image", "image": uri()}]}]


class MultimodalSampler:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.prompts = []

    async def sample_async(self, prompt, sampling_params):
        self.prompts.append(prompt)
        tokens = self.tokenizer.encode("</think>\n\nDone.", add_special_tokens=False) + [template.IM_END]
        return SampleResponse(
            sequences=[SampleSequence(tokens=tokens, logprobs=[-0.1] * len(tokens), stop_reason="stop")],
            input_tokens=prompt.length,
            output_tokens=len(tokens),
        )


async def test_codex_image_request_samples_and_reports_expanded_token_count(tokenizer):
    sampler = MultimodalSampler(tokenizer)
    shim = Shim(sampler, tokenizer, model=MODEL, image_processor=ImageProcessor())
    shim.open(SID)
    body = {
        "model": MODEL,
        "input": [{"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "Look"},
            {"type": "input_image", "image_url": uri()},
        ]}],
        "tools": [],
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(shim)), base_url="http://shim"
    ) as client:
        response = await client.post("/v1/responses", json=body, headers={"authorization": f"Bearer {SID}"})
    [record] = shim.close(SID)

    assert response.status_code == 200
    assert any(isinstance(chunk, multimodal.trio.ImageChunk) for chunk in sampler.prompts[0].chunks)
    assert len(record["prompt_layout"]) == len(record["prompt_tokens"])
    assert sum(image is not None for image in record["prompt_layout"]) == 1
    events = read_sse(response.text)
    completed = json.loads(events[-1][1])
    assert completed["response"]["usage"]["input_tokens"] == len(record["prompt_tokens"]) + 3


def asset(name, expected=3):
    return multimodal.ImageAsset(name, png(), "png", expected)


def multimodal_requests():
    first_image, second_image = asset("first"), asset("second")
    first = {
        "prompt_tokens": [10, 90, 11],
        "prompt_layout": [None, first_image, None],
        "response_tokens": [20, 21],
        "logprobs": [-0.2, -0.3],
    }
    second = {
        "prompt_tokens": [10, 90, 11, 20, 21, 12, 90, 13],
        "prompt_layout": [None, first_image, None, None, None, None, second_image, None],
        "response_tokens": [22],
        "logprobs": [-0.4],
    }
    return first, second


def test_multimodal_trajectory_expands_images_and_preserves_response_alignment():
    first, second = multimodal_requests()
    assert trajectory.linked(first, second)

    datum = trajectory.sequence([first, second], 0.5)

    assert len(datum.model_input) == 12
    assert sum(isinstance(chunk, multimodal.trio.ImageChunk) for chunk in datum.model_input.chunks) == 2
    assert list(datum.loss_fn_inputs["target_tokens"].data) == [0, 0, 0, 0, 20, 21, 12, 0, 0, 0, 0, 22]
    assert list(datum.loss_fn_inputs["logprobs"].data) == pytest.approx([0, 0, 0, 0, -0.2, -0.3, 0, 0, 0, 0, 0, -0.4])
    assert list(datum.loss_fn_inputs["advantages"].data) == [0, 0, 0, 0, 0.5, 0.5, 0, 0, 0, 0, 0, 0.5]

    from pytrio.client.training_batch import plan_training_batch
    from pytrio.model.limits import TrainingLimits

    plan_training_batch(
        [datum],
        loss_fn="importance_sampling",
        auto_shift=False,
        limits=TrainingLimits(max_batch_size=None, max_tokens_per_request=None, max_seq_len=None),
        tokenizer_vocab_size=100,
    )


def test_multimodal_trajectory_breaks_when_history_image_changes():
    first, second = multimodal_requests()
    changed = dict(second)
    changed["prompt_layout"] = list(second["prompt_layout"])
    changed["prompt_layout"][1] = asset("replacement")
    assert not trajectory.linked(first, changed)
    assert trajectory.chains([first, changed]) == [[first], [changed]]


async def test_reasoning_budget_continuation_retains_images(tokenizer):
    class Sampler:
        def __init__(self):
            self.prompts = []
            self.responses = [
                (tokenizer.encode("long reasoning", add_special_tokens=False)[:2], "length"),
                (tokenizer.encode("\n\nDone.", add_special_tokens=False) + [template.IM_END], "stop"),
            ]

        async def sample_async(self, prompt, sampling_params):
            self.prompts.append(prompt)
            tokens, stop_reason = self.responses[len(self.prompts) - 1]
            return SampleResponse(
                sequences=[SampleSequence(tokens=tokens, logprobs=[-0.1] * len(tokens), stop_reason=stop_reason)],
                input_tokens=prompt.length,
                output_tokens=len(tokens),
            )

    encoder = multimodal.ImageEncoder(tokenizer, ImageProcessor())
    messages = [{"role": "user", "content": [{"type": "image", "image": uri()}]}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    prompt = encoder.prompt(tokenizer.encode(text, add_special_tokens=False), messages)
    sampler = Sampler()
    shim = Shim(
        sampler, tokenizer, model=MODEL, max_tokens=40,
        reasoning_budget=2, image_processor=ImageProcessor(),
    )
    session = shim.open(SID)

    reply = await shim.sample(session, prompt, chat, None)
    [record] = shim.close(SID)

    assert reply["text"] == "Done."
    assert len(sampler.prompts) == 2
    assert all(any(isinstance(chunk, multimodal.trio.ImageChunk) for chunk in value.chunks) for value in sampler.prompts)
    assert sampler.prompts[1].length == len(prompt) + 3
    assert record["forced_close"] is True
    assert record["response_train_mask"][:4] == [True, True, False, True]
    datum = trajectory.sequence([record], 0.5)
    assert len(datum.model_input) == len(datum.loss_fn_inputs["advantages"])



def test_multimodal_compaction_summary_is_masked_without_misaligning_images():
    first, compact = multimodal_requests()
    compact["is_compaction"] = True
    compact["response_train_mask"] = [True]  # is_compaction 是最终防线，不能误训摘要
    datum = trajectory.sequence([first, compact], 0.5)

    assert len(datum.model_input) == len(datum.loss_fn_inputs["advantages"]) == 12
    assert sum(isinstance(chunk, multimodal.trio.ImageChunk) for chunk in datum.model_input.chunks) == 2
    assert list(datum.loss_fn_inputs["target_tokens"].data) == [0, 0, 0, 0, 20, 21, 12, 0, 0, 0, 0, 22]
    assert list(datum.loss_fn_inputs["logprobs"].data) == pytest.approx([0, 0, 0, 0, -0.2, -0.3, 0, 0, 0, 0, 0, 0])
    assert list(datum.loss_fn_inputs["advantages"].data) == [0, 0, 0, 0, 0.5, 0.5, 0, 0, 0, 0, 0, 0]
