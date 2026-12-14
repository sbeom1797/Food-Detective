
# ==================================================
# FOOD DETECTIVE
# Linux CPU Docker Runtime
# ==================================================

FROM python:3.13-slim-bookworm


# ==================================================
# 1. Runtime Environment
# ==================================================

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PYTHONIOENCODING=UTF-8 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    ANONYMIZED_TELEMETRY=False \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    FOOD_DETECTIVE_RATE_LIMIT_ENABLED=true \
    FOOD_DETECTIVE_LEGACY_WEBHOOK_ENABLED=false \
    YOLO_CONFIG_DIR=/home/appuser/.config/Ultralytics


# ==================================================
# 2. Working Directory
# ==================================================

WORKDIR /app

ENV PYTHONPATH=/app


# ==================================================
# 3. Linux System Dependencies
# ==================================================

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libheif1 \
        ca-certificates \
        fonts-dejavu-core \
        fonts-nanum \
    && rm -rf /var/lib/apt/lists/*


# ==================================================
# 4. Python Installation Tools
# ==================================================

RUN python -m pip install --upgrade \
    pip \
    setuptools \
    wheel


# ==================================================
# 5. CPU PyTorch
# ==================================================

ARG TORCH_VERSION=2.14.1

ARG TORCHVISION_VERSION=0.29.1

RUN python -m pip install \
    "torch==${TORCH_VERSION}" \
    "torchvision==${TORCHVISION_VERSION}" \
    --index-url https://download.pytorch.org/whl/cpu


# ==================================================
# 6. Runtime Python Dependencies
# ==================================================

COPY requirements-docker.txt /app/requirements-docker.txt

RUN printf "torch==%s\ntorchvision==%s\n" \
    "${TORCH_VERSION}" \
    "${TORCHVISION_VERSION}" \
    > /tmp/torch-constraints.txt \
    && python -m pip install \
        -r /app/requirements-docker.txt \
        -c /tmp/torch-constraints.txt \
    && python -m pip check \
    && rm /tmp/torch-constraints.txt


# ==================================================
# 7. Non-root User
# ==================================================

RUN groupadd --gid 10001 appuser \
    && useradd \
        --uid 10001 \
        --gid 10001 \
        --create-home \
        --shell /usr/sbin/nologin \
        appuser


# ==================================================
# 8. Application Source
# ==================================================

COPY --chown=10001:10001 backend/ /app/backend/

COPY --chown=10001:10001 frontend/ /app/frontend/

COPY --chown=10001:10001 .streamlit/ /app/.streamlit/


# ==================================================
# 9. Models and Knowledge Artifacts
# ==================================================

COPY --chown=10001:10001 models/ /app/models/

COPY --chown=10001:10001 documents/ /app/documents/

COPY --chown=10001:10001 vectorstore/ /app/vectorstore/

COPY --chown=10001:10001 data/processed/ /app/data/processed/


# ==================================================
# 10. Writable Runtime Directories
# ==================================================

RUN mkdir -p \
        /app/data/runtime \
        /home/appuser/.cache \
        /home/appuser/.config/Ultralytics \
    && chown -R 10001:10001 \
        /app/data/runtime \
        /home/appuser


# ==================================================
# 11. Runtime Database
# ==================================================

ENV FOOD_DETECTIVE_DATABASE_PATH=/app/data/runtime/food_detective.sqlite3

ENV HOME=/home/appuser


# ==================================================
# 12. CPU Runtime Validation
# ==================================================

RUN python -c "import torch, torchvision; print('PyTorch:', torch.__version__); print('Torchvision:', torchvision.__version__); assert torch.version.cuda is None; assert torch.version.hip is None"


# ==================================================
# 13. Runtime User
# ==================================================

USER appuser


# ==================================================
# 14. Application Ports
# ==================================================

EXPOSE 8000 8501


# ==================================================
# 15. Default FastAPI Command
# ==================================================

CMD ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-proxy-headers"]
