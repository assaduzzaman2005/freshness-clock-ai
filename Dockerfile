FROM python:3.11-slim

WORKDIR /app

# System libs required by OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY models ./models
COPY backend ./backend

EXPOSE 7860
CMD ["uvicorn", "backend.server:app", "--host", "0.0.0.0", "--port", "7860"]
