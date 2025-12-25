FROM python:3.10-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY client.py .

# Create data directory
RUN mkdir -p /app/data

CMD ["python", "client.py"]
