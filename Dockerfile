FROM python:3.11-slim

WORKDIR /app

# Copy the requirements file and install dependencies
# We do this first so Docker caches the installation (makes rebuilding much faster!)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of your application code into the container
COPY . .

# Expose the port FastAPI runs on
EXPOSE 8000

# Command to run the server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]