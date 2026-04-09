# IAF-OPT — Reproducible Environment
# ====================================
# Builds a Docker image that exactly reproduces the experimental
# environment described in Section 6.5 (Implementation Details) of the
# paper.
#
# Build:
#   docker build -t iaf-opt:paper .
#
# Run interactive shell:
#   docker run --gpus all -it \
#       -v $(pwd)/data:/workspace/data \
#       -e OPENAI_API_KEY=$OPENAI_API_KEY \
#       iaf-opt:paper bash
#
# Run full experiment (Table 1):
#   docker run --gpus all \
#       -v $(pwd)/data:/workspace/data \
#       -v $(pwd)/results:/workspace/results \
#       -e OPENAI_API_KEY=$OPENAI_API_KEY \
#       iaf-opt:paper \
#       python scripts/run_experiment.py --config configs/default.yaml

FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04

LABEL maintainer="authors@anonymous-review.example"
LABEL description="IAF-OPT: Intervention Alignment Failure and Safe Resource Recommendation"
LABEL paper="Artificial Intelligence in Medicine (2026)"

# ---- System dependencies ----
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 \
        python3.11-dev \
        python3-pip \
        python3.11-venv \
        git \
        wget \
        curl \
        build-essential \
        libssl-dev \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Make python3.11 the default python
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1 \
 && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
 && python -m pip install --upgrade pip setuptools wheel

# ---- Working directory ----
WORKDIR /workspace

# ---- Python dependencies (pinned for reproducibility) ----
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pin exact PyTorch version used in the paper (CUDA 12.1):
RUN pip install --no-cache-dir \
        torch==2.1.2+cu121 \
        torchvision==0.16.2+cu121 \
        --index-url https://download.pytorch.org/whl/cu121

# ---- Install the IAF-OPT package ----
COPY . .
RUN pip install --no-cache-dir -e ".[dev]"

# ---- Pre-download model checkpoints at build time ----
# MentalBERT encoder (public HuggingFace model)
RUN python -c "from transformers import AutoModel, AutoTokenizer; \
    AutoTokenizer.from_pretrained('mental/mental-bert-base-uncased'); \
    AutoModel.from_pretrained('mental/mental-bert-base-uncased')" \
    || echo "Model pre-download optional; will download at runtime."

# SBERT retrieval encoder
RUN python -c "from sentence_transformers import SentenceTransformer; \
    SentenceTransformer('sentence-transformers/all-mpnet-base-v2')" \
    || echo "SBERT model will download at runtime."

# RoBERTa risk classifier (base)
RUN python -c "from transformers import AutoModel, AutoTokenizer; \
    AutoTokenizer.from_pretrained('roberta-base'); \
    AutoModel.from_pretrained('roberta-base')" \
    || echo "RoBERTa model will download at runtime."

# ---- Data directory ----
RUN mkdir -p /workspace/data /workspace/results /workspace/logs

# ---- Environment variables ----
ENV PYTHONPATH=/workspace
ENV HF_HOME=/workspace/.cache/huggingface
ENV TRANSFORMERS_CACHE=/workspace/.cache/huggingface/transformers
ENV IAF_OPT_DATA_DIR=/workspace/data
ENV IAF_OPT_RESULTS_DIR=/workspace/results

# ---- Healthcheck ----
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s \
    CMD python -c "import iaf_opt; print('IAF-OPT package OK')" || exit 1

# ---- Default command: run the full experiment ----
CMD ["python", "scripts/run_experiment.py", \
     "--config", "configs/default.yaml", \
     "--output_dir", "/workspace/results"]
