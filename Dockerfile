FROM python:3.11-slim

WORKDIR /app

# Install minimal system deps for OpenCV headless
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements_deploy.txt .
RUN pip install --no-cache-dir -r requirements_deploy.txt

# Copy only files needed for inference + web dashboard
COPY config.py app.py ./
COPY models/__init__.py models/physio_model.py models/facial_model.py models/fusion_model.py models/registry.py ./models/
COPY templates/ ./templates/
COPY checkpoints/physio_best.pth checkpoints/facial_best.pth checkpoints/fusion_best.pth ./checkpoints/

ENV PORT=7860
ENV DISABLE_LOCAL_CAMERA=1
ENV PYTHONUNBUFFERED=1

EXPOSE 7860

CMD ["python", "app.py"]
