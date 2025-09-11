# ---------- Stage 1: Builder ----------
FROM python:3.10-slim as builder

WORKDIR /code

# Install only what's needed to build Python dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends cmake && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ---------- Stage 2: Final Image ----------
FROM python:3.10-slim

WORKDIR /code
ENV PORT=8000
ENV LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu

# Install runtime OS packages (only what's needed to *run* the app)
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgl1-mesa-glx poppler-utils tesseract-ocr && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# Copy only installed Python packages from builder
COPY --from=builder /usr/local/lib/python3.10/site-packages /usr/local/lib/python3.10/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy the application code
COPY . .

# Explicitly copy environment-specific YAMLs if needed (optional but safer)
COPY devops/HelmChart/values-dev.yaml ./devops/HelmChart/values-dev.yaml
COPY devops/HelmChart/values-qa.yaml ./devops/HelmChart/values-qa.yaml
COPY devops/HelmChart/values-prod.yaml ./devops/HelmChart/values-prod.yaml

EXPOSE 8000
CMD ["uvicorn", "score:app", "--host", "0.0.0.0", "--port", "8000"]

