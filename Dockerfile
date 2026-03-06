FROM python:3.10-slim

WORKDIR /app

# Install system deps needed for numpy/faiss
RUN apt-get update && apt-get install -y \
    build-essential \
    libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python deps
RUN pip install --upgrade pip
RUN pip install -r requirements.txt

# Pre-download model during build (important)
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy your code
COPY main.py .

# Run it
CMD ["python", "main.py"]