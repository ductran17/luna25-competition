# # Lung Nodule Malignancy Prediction API Dockerfile
# FROM nvidia/cuda:11.8.0-devel-ubuntu20.04

# # Set environment variables
# ENV PYTHONUNBUFFERED=1 \
#     PYTHONDONTWRITEBYTECODE=1 \
#     DEBIAN_FRONTEND=noninteractive \
#     CUDA_HOME=/usr/local/cuda \
#     PATH=/usr/local/cuda/bin:$PATH \
#     LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# # Install system dependencies
# RUN apt-get update && apt-get install -y \
#     python3.8 \
#     python3-pip \
#     python3-dev \
#     python3-venv \
#     build-essential \
#     git \
#     wget \
#     curl \
#     libglib2.0-0 \
#     libsm6 \
#     libxext6 \
#     libxrender-dev \
#     libgomp1 \
#     libgl1-mesa-glx \
#     libglib2.0-0 \
#     libgtk-3-0 \
#     libavcodec-dev \
#     libavformat-dev \
#     libswscale-dev \
#     && rm -rf /var/lib/apt/lists/*

# # Create symbolic link for python
# RUN ln -s /usr/bin/python3.9 /usr/bin/python

# # Set working directory
# WORKDIR /app

# # Copy requirements first for better caching
# COPY requirements.txt /app/requirements.txt

# # Install Python dependencies
# RUN pip install --no-cache-dir --upgrade pip && \
#     pip install --no-cache-dir -r requirements.txt

# # Copy the application code
# COPY inference_api.py /app/
# COPY processor.py /app/
# COPY dataloader.py /app/
# COPY models/ /app/models/

# # Create directories for models and temp files
# RUN mkdir -p /app/results /app/temp

# # Copy model files (assumes model is pre-trained and available)
# # This should be replaced with actual model copying or downloading
# # COPY ../results/ensemble-multi_slice-early--e100-bs32-lr0.0001-20251117 /app/results/

# # Set permissions
# RUN chmod +x /app/inference_api.py

# # Health check
# HEALTHCHECK --interval=30s --timeout=30s --start-period=60s --retries=3 \
#     CMD curl -f http://localhost:8000/health || exit 1

# # Expose port
# EXPOSE 8000

# # Default command
# CMD ["python", "inference_api.py"]

FROM nvidia/cuda:11.8.0-devel-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN set -eux; \
    printf 'Acquire::Retries "5";\nAcquire::http::Timeout "120";\nAcquire::ForceIPv4 "true";\n' > /etc/apt/apt.conf.d/99-retry; \
    sed -i 's|http://archive.ubuntu.com/ubuntu|https://archive.ubuntu.com/ubuntu|g' /etc/apt/sources.list; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
      python3.9 python3.9-venv python3-pip \
      ca-certificates \
      libglib2.0-0 libgomp1; \
    rm -rf /var/lib/apt/lists/*; \
    ln -sf /usr/bin/python3.9 /usr/local/bin/python; \
    python -m pip install --upgrade pip

WORKDIR /app
COPY requirements.txt /app/requirements.txt

# Cài PyTorch CUDA 11.8 chuẩn theo docs
RUN python -m pip install --no-cache-dir \
    torch==2.0.0 torchvision==0.15.1 torchaudio==2.0.1 \
    --index-url https://download.pytorch.org/whl/cu118

# Cài phần còn lại
RUN python -m pip install --no-cache-dir -r /app/requirements.txt

COPY inference_api.py processor.py dataloader.py experiment_config.py /app/
COPY models/ /app/models/
COPY results/ /app/results/
COPY resources/ /app/resources/

EXPOSE 8000
CMD ["python", "inference_api.py"]