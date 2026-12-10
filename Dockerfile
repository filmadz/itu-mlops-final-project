# Serving image for the vial classifier (runs on Azure Container Apps, port 5001).
# The build context needs models/ (exported model) and artifacts/ (drift
# baseline); the Dagger `image` function assembles it, see dagger/main.go.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# CPU-only PyTorch: the default Linux wheels bundle ~2 GB of CUDA libraries
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# The package (pyproject.toml reads its dependencies from requirements.txt)
COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
RUN pip install . fastapi uvicorn

# The model and drift baseline produced by the training pipeline
COPY models ./models
COPY artifacts ./artifacts

# Public port of the FastAPI app (the MLflow scoring server listens on 5002 internally)
EXPOSE 5001

CMD ["python", "-m", "vial_classifier.serve"]