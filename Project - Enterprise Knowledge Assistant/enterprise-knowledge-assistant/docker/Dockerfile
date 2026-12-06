# One image, two entrypoints (api and ui) — selected by the `command` in
# docker-compose.yml / the container app definition, per the deployment spec.
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch first. Without the explicit index, pip resolves the CUDA
# build of torch as a dependency of sentence-transformers — several GB of GPU
# libraries that a CPU container never uses.
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

# constraints.txt locks every transitive dependency, so the build is
# reproducible and pip never has to backtrack through resolver choices.
COPY requirements.txt constraints.txt ./
RUN pip install -r requirements.txt -c constraints.txt

COPY app/ app/
COPY ui/ ui/
COPY eval/ eval/
COPY scripts/ scripts/
COPY seed/ seed/

EXPOSE 8000 8501

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
