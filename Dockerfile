FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    YOLO_CONFIG_DIR=/tmp/ultralytics

WORKDIR /app

# OpenCV's Linux wheel needs these system libraries.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# CPU wheels keep this demo independent of a GPU and avoid CUDA dependencies.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0

COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
RUN pip install .

COPY app.py ./
COPY models/best.pt ./models/best.pt

EXPOSE 8501
CMD ["sh", "-c", "streamlit run app.py --server.address 0.0.0.0 --server.port ${PORT:-8501} --server.headless true"]
