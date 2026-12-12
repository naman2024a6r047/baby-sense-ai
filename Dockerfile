# Stage 1: Build React frontend bundle automatically on every push
FROM node:22-alpine AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm install
COPY frontend/ ./
RUN npm run build

# Stage 2: Lightweight Python ONNX + FastAPI runtime (no PyTorch/CUDA bloat)
FROM python:3.12-slim
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-serve.txt ./
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY api/ ./api/
COPY src/ ./src/
COPY artifacts/onnx/ ./artifacts/onnx/
COPY donateacry-corpus-master/donateacry_corpus_cleaned_and_updated_data/ ./donateacry-corpus-master/donateacry_corpus_cleaned_and_updated_data/
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

# Hugging Face Spaces uses port 7860; Render/Railway inject PORT
ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "uvicorn api.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
