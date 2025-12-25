FROM python:3.10-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY server.py .

# Expose API and FL ports
EXPOSE 8000
EXPOSE 8080

# Run the server
CMD ["python", "server.py"]