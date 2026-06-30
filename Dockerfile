FROM python:3.12-slim

WORKDIR /app

# Install system dependencies if required by torch/transformers
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install uv
RUN pip install uv

# Install dependencies
COPY pyproject.toml .
RUN uv pip install --system -e .

# Copy project files
COPY . .

# Environment setup
ENV PYTHONPATH=/app
ENV PORT=8080
EXPOSE 8080

# Default to running inference script as a demo. 
# In reality, this might be wrapped in FastAPI or run as a batch job.
CMD ["python", "src/inference.py"]
