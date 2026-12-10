FROM python:3.12-slim

ARG NESO_REVISION=d0c7587bb7fcb87f35763e71c6cdf234fdb729c6
ARG LIBERO_REVISION=8f1084e3132a39270c3a13ebe37270a43ece2a01
RUN apt-get update && apt-get install -y --no-install-recommends \
    bash build-essential git libgl1 libglib2.0-0 libosmesa6 libegl1 libgles2 patchelf \
    && rm -rf /var/lib/apt/lists/*
RUN test -n "$LIBERO_REVISION" \
    && git clone https://github.com/molinx-ai/Neso.git /opt/neso \
    && git -C /opt/neso checkout "$NESO_REVISION" \
    && git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git /opt/LIBERO \
    && git -C /opt/LIBERO checkout "$LIBERO_REVISION" \
    && python -m venv /opt/neso/.venv \
    && /opt/neso/.venv/bin/pip install --no-cache-dir -r /opt/neso/requirements.txt \
    && /opt/neso/.venv/bin/pip install --no-cache-dir -e /opt/LIBERO

RUN /opt/neso/.venv/bin/pip install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu \
    && /opt/neso/.venv/bin/pip install --no-cache-dir \
    robosuite==1.4.0 bddl==1.0.1 cloudpickle==2.1.0 gym==0.25.2 \
    easydict==1.9 hydra-core==1.2.0 opencv-python-headless==4.10.0.84 \
    matplotlib==3.9.4 pyyaml==6.0.3 termcolor==3.2.0 imageio==2.37.2 h5py==3.15.1
RUN /opt/neso/.venv/bin/pip uninstall -y mujoco-core mujoco-studio mujoco-studio-wasm \
    && /opt/neso/.venv/bin/pip install --no-cache-dir \
    numpy==1.26.4 mujoco==3.2.7 opencv-python==4.10.0.84 contourpy==1.3.1 future==0.18.2 \
    && /opt/neso/.venv/bin/pip check
RUN mkdir -p /opt/libero-config \
    && printf '%s\n' \
    'benchmark_root: /opt/LIBERO/libero/libero' \
    'bddl_files: /opt/LIBERO/libero/libero/bddl_files' \
    'init_states: /opt/LIBERO/libero/libero/init_files' \
    'datasets: /opt/LIBERO/libero/datasets' \
    'assets: /opt/LIBERO/libero/libero/assets' \
    > /opt/libero-config/config.yaml

ENV PYTHONPATH=/opt/neso:/opt/LIBERO \
    LIBERO_CONFIG_PATH=/opt/libero-config \
    NUMBA_CACHE_DIR=/tmp/numba-cache \
    MPLCONFIGDIR=/tmp/matplotlib \
    XDG_CACHE_HOME=/tmp/.cache \
    MUJOCO_GL=osmesa \
    PYOPENGL_PLATFORM=osmesa
WORKDIR /work
