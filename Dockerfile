FROM python:3.11-slim AS builder
WORKDIR /app
COPY pyproject.toml ./
# Dependencies only (the code is copied below): a change in src/ does not
# download PyTorch again. The CPU build avoids several GB of CUDA libraries.
RUN mkdir src && pip install --no-cache-dir --prefix=/install \
    --extra-index-url https://download.pytorch.org/whl/cpu ".[serving,cv-cpu]"

FROM python:3.11-slim
WORKDIR /app
# System libraries required by OpenCV, a dependency of Ultralytics
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /install /usr/local
COPY src ./src
RUN useradd --create-home appuser
USER appuser
# The API never needs the network: no package installation, no online check
ENV YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
# Shown by /health; GitHub Actions gives the commit (.github/workflows/deploy.yml)
ARG VERSION=local
ENV DENTVISION_VERSION=$VERSION
LABEL org.opencontainers.image.source=https://github.com/zouloulou75/dentvision-ai
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1
# Models are not in the image: mount them with -v "$PWD/models:/app/models:ro"
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
