# Reproducible GPU environment: CUDA toolkit (nvcc) + Ubuntu 24.04 (Python 3.12).
#   docker build -t emmy-whisper -f docker/Dockerfile .
#   docker run --gpus all --rm -it -v "$PWD/results:/work/results" emmy-whisper bash run_all.sh
FROM nvidia/cuda:12.8.0-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3-pip build-essential git ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/* \
    && python3.12 -m venv /opt/venv

WORKDIR /work
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY . .
# TORCH_CUDA_ARCH_LIST covers RTX 3090 (8.6), RTX 4090 (8.9) and RTX 5090 (12.0); no GPU is needed to build.
RUN make all && make test && make emulate \
    && TORCH_CUDA_ARCH_LIST="8.6;8.9;12.0" pip install -e . --no-build-isolation

CMD ["bash"]
