FROM python:3.12-slim

WORKDIR /app

# Install deps first (layer caching)
COPY pyproject.toml .
RUN pip install --no-cache-dir .

# Copy application
COPY . .

EXPOSE 8000

CMD ["python", "main.py"]
