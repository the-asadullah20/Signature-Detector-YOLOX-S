# Stage 1: Build and optimize python packages
FROM python:3.10-slim AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    binutils \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies to user directory
RUN pip install --default-timeout=1000 --no-cache-dir --user \
    fastapi \
    uvicorn \
    python-multipart \
    onnxruntime \
    "numpy<2.0.0" \
    pillow

# Deep clean to save space: remove cache, tests, dist-info, and __pycache__
RUN find /root/.local -name '*.pyc' -delete && \
    find /root/.local -name '__pycache__' -delete && \
    find /root/.local -name 'tests' -type d -exec rm -rf {} + && \
    find /root/.local -name 'test' -type d -exec rm -rf {} + && \
    find /root/.local -name '*.dist-info' -type d -exec rm -rf {} +

# Strip shared library symbols to reduce size of .so files (ONNX Runtime, NumPy, etc.)
RUN find /root/.local -name '*.so' -exec strip --strip-unneeded {} +

# Stage 2: Final lightweight stable Linux runner image
FROM python:3.10-slim

WORKDIR /app

# Copy the lightweight optimized python site-packages
COPY --from=builder /root/.local /root/.local

# Copy application files
COPY app /app/app
COPY best_ckpt_yolo_s.onnx /app/best_ckpt_yolo_s.onnx
COPY best_ckpt_yolo_s.onnx.data /app/best_ckpt_yolo_s.onnx.data

# Optimize the base image size: remove unused standard libraries
RUN rm -rf /usr/local/lib/python3.10/ensurepip \
           /usr/local/lib/python3.10/idlelib \
           /usr/local/lib/python3.10/tkinter \
           /usr/local/lib/python3.10/lib2to3 \
           /usr/local/lib/python3.10/pydoc_data \
           /usr/local/lib/python3.10/unittest \
           /usr/local/lib/python3.10/xml

# Setup environment paths
ENV PATH=/root/.local/bin:$PATH
ENV PYTHONPATH=/root/.local/lib/python3.10/site-packages

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
