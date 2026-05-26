# Reproduce the D-MAKER paper experiments inside a self-contained container.
#
# Build:
#     docker build -t dmaker_light:1.0 -f Dockerfile .
#
# Run the algorithm-only experiments (no GPU, no training, ~5 min):
#     docker run --rm -v "$(pwd)/results:/work/results" dmaker_light:1.0 \
#         python run_all.py --skip-train --skip-uci --skip-geom
#
# Run the full pipeline with GPU (requires nvidia-docker):
#     docker run --rm --gpus all -v "$(pwd)/results:/work/results" dmaker_light:1.0 \
#         python run_all.py
#
# Note: this image does not include the trained ResNet-18 checkpoints.  Inside
# the container, run ``python -m dmaker_light.download_checkpoints``
# to fetch them, or rerun ``train.train_resnet18`` to regenerate.

FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /work

# System deps for matplotlib + Pillow + clean Python builds
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libgl1 \
        libglib2.0-0 \
        ca-certificates \
        wget \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps first so they cache across source-only changes
COPY requirements.txt /tmp/requirements.txt
RUN pip install --upgrade pip \
    && pip install -r /tmp/requirements.txt

# Copy the reproduction package
COPY . /work/.

# Smoke test: make sure the unit tests pass at build time
RUN python -m pytest dmaker_light/tests/test_core.py -q

CMD ["bash"]
