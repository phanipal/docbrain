FROM python:3.14-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    ghostscript \
    poppler-utils \
    libgl1 \
    libglib2.0-0 \
    curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN python -m spacy download en_core_web_sm

COPY . .

ENV PYTHONUNBUFFERED=1 \
    DOCBRAIN_DB_PATH=/data/chroma_db \
    DOCBRAIN_UPLOAD_DIR=/data/uploads \
    DOCBRAIN_CLASSIFIER_PATH=/data/models/classifier.joblib

EXPOSE 8000 8501
