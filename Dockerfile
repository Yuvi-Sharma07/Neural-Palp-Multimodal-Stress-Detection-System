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
COPY models/ ./models/
COPY templates/ ./templates/
# app.py only needs checkpoints/fusion_best.pth (it contains the physio + facial
# sub-models). Checkpoints are not in git: the folder holds only a .gitkeep, so
# this COPY never fails. If fusion_best.pth is present it is baked into the
# image; otherwise set FUSION_CHECKPOINT_URL and the app downloads it at start.
COPY checkpoints/ ./checkpoints/

ENV PORT=7860
ENV DISABLE_LOCAL_CAMERA=1
ENV PYTHONUNBUFFERED=1
# Optional: direct download link for fusion_best.pth (see DEPLOY_GUIDE.md)
ENV FUSION_CHECKPOINT_URL=""

EXPOSE 7860

CMD ["python", "app.py"]
