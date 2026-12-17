FROM python:3.11-slim

WORKDIR /app

# Install minimal system deps for OpenCV headless
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements_deploy.txt .
RUN pip install --no-cache-dir -r requirements_deploy.txt

# Copy only files needed for inference + web dashboard. The list lives in
# .dockerignore, so the build works even if checkpoints/ is missing (e.g. a
# Hugging Face Space uploaded through the web UI). app.py only needs
# checkpoints/fusion_best.pth: if present it is baked into the image,
# otherwise the app downloads it from FUSION_CHECKPOINT_URL at start.
COPY . .

ENV PORT=7860
ENV DISABLE_LOCAL_CAMERA=1
ENV PYTHONUNBUFFERED=1
# Download link for fusion_best.pth (GitHub Release v1.0). Override it with a
# Space variable / `docker run -e` to use another model file.
ENV FUSION_CHECKPOINT_URL="https://github.com/Yuvi-Sharma07/Neural-Palp-Multimodal-Stress-Detection-System/releases/download/v1.0/fusion_best.pth"

EXPOSE 7860

CMD ["python", "app.py"]
