"""图文请求 → PyTRIO ModelInput；图片同时保留 token 位置和视觉展开长度。"""

import base64
import io
from dataclasses import dataclass
from hashlib import sha256

import pytrio as trio
from PIL import Image

from pytrio_shim import template


@dataclass(frozen=True)
class ImageAsset:
    digest: str
    data: bytes
    format: str
    expected_tokens: int

    def chunk(self) -> trio.ImageChunk:
        return trio.ImageChunk(
            data=self.data,
            format=self.format,
            expected_tokens=self.expected_tokens,
        )


@dataclass
class RenderedPrompt:
    tokens: list[int]
    layout: list[ImageAsset | None]

    @classmethod
    def text(cls, tokens: list[int]) -> "RenderedPrompt":
        return cls(list(tokens), [None] * len(tokens))

    def __len__(self) -> int:
        return len(self.tokens) + sum(
            image.expected_tokens - 1 for image in self.layout if image is not None
        )

    @property
    def has_images(self) -> bool:
        return any(image is not None for image in self.layout)

    @property
    def model_input(self) -> trio.ModelInput:
        return model_input(self.tokens, self.layout)

    def extend(self, tokens: list[int]) -> "RenderedPrompt":
        return RenderedPrompt(
            self.tokens + list(tokens), self.layout + [None] * len(tokens)
        )


def model_input(tokens: list[int], layout: list[ImageAsset | None]) -> trio.ModelInput:
    if not any(image is not None for image in layout):
        return trio.ModelInput.from_ints(tokens)
    chunks = []
    text = []

    def flush():
        if text:
            chunks.append(trio.types.EncodedTextChunk(tokens=list(text)))
            text.clear()

    for token, image in zip(tokens, layout, strict=True):
        if image is None:
            text.append(token)
        else:
            flush()
            chunks.append(image.chunk())
    flush()
    return trio.ModelInput(chunks=chunks)


def images_of(messages) -> list[str]:
    return [
        part["image"]
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image"
    ]


def data_uri(data: bytes, mime_type: str) -> str:
    return f"data:{mime_type};base64,{base64.b64encode(data).decode('ascii')}"


def decode_data_uri(uri: str) -> tuple[bytes, str]:
    header, encoded = uri.split(",", 1)
    assert header.startswith("data:") and header.endswith(";base64")
    mime = header[5:].removesuffix(";base64")
    formats = {"image/png": "png", "image/jpeg": "jpeg", "image/gif": "gif", "image/webp": "webp"}
    return base64.b64decode(encoded), formats[mime]


class ImageEncoder:
    def __init__(self, tokenizer, processor=None):
        self.tokenizer = tokenizer
        self._processor = processor
        self.cache: dict[str, ImageAsset] = {}
        self._marker = None

    @property
    def marker(self):
        if self._marker is None:
            marker = self.tokenizer.encode("<|image_pad|>", add_special_tokens=False)
            assert len(marker) == 1, "<|image_pad|> must encode as exactly one token"
            self._marker = marker[0]
        return self._marker

    @property
    def processor(self):
        if self._processor is None:
            from pytrio.model.image_processor import get_image_processor

            source = self.tokenizer.name_or_path.split(":", 1)[0]
            self._processor = get_image_processor(source)
        return self._processor

    def prepare(self, uri: str) -> ImageAsset:
        data, image_format = decode_data_uri(uri)
        source_digest = f"{sha256(data).hexdigest()}:{image_format}"
        if source_digest in self.cache:
            return self.cache[source_digest]
        with Image.open(io.BytesIO(data)) as opened:
            assert opened.format.lower() == image_format, "image data and declared format differ"
            width, height = opened.size
            alpha = opened.mode in ("RGBA", "LA") or "transparency" in opened.info
            if opened.mode != "RGB" or alpha or image_format not in ("png", "jpeg"):
                if alpha:
                    foreground = opened.convert("RGBA")
                    background = Image.new("RGBA", foreground.size, (255, 255, 255, 255))
                    converted = Image.alpha_composite(background, foreground).convert("RGB")
                else:
                    converted = opened.convert("RGB")
                buffer = io.BytesIO()
                converted.save(buffer, format="PNG")
                data, image_format = buffer.getvalue(), "png"

        patches = self.processor.get_number_of_image_patches(height, width, images_kwargs={})
        expected_tokens = patches // int(self.processor.merge_size) ** 2
        assert expected_tokens > 0
        asset = ImageAsset(sha256(data).hexdigest(), data, image_format, expected_tokens)
        self.cache[source_digest] = asset
        return asset

    def prompt(self, tokens: list[int], messages) -> RenderedPrompt:
        uris = images_of(messages)
        if not uris:
            return RenderedPrompt.text(tokens)
        positions = [index for index, token in enumerate(tokens) if token == self.marker]
        assert len(positions) == len(uris), (
            f"chat template image mismatch: template={len(positions)}, inputs={len(uris)}"
        )
        assets = [self.prepare(uri) for uri in uris]
        layout: list[ImageAsset | None] = [None] * len(tokens)
        for position, asset in zip(positions, assets, strict=True):
            layout[position] = asset
        return RenderedPrompt(tokens, layout)


def render_input(
    tokenizer, encoder: ImageEncoder, messages, tools=(), memo=None, last=None,
    thinking=True, reasoning_effort=None,
) -> RenderedPrompt:
    tokens = template.render_prompt(
        tokenizer, messages, tools, memo, last, thinking=thinking, reasoning_effort=reasoning_effort
    )
    return encoder.prompt(tokens, messages)
