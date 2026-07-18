FROM python:3.11-slim

WORKDIR /app

# Only install what the API needs at runtime (skip jupyter/matplotlib/etc. from the
# full requirements.txt to keep the image small)
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ src/
COPY api/ api/

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
