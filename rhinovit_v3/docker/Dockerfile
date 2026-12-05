
FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV TOKENIZERS_PARALLELISM=false
ENV DEBIAN_FRONTEND=noninteractive

WORKDIR /workspace

# 1. Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    git \
    ffmpeg \
    python3-venv \
    libglib2.0-0 \
    libgl1 \
    libsm6 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

# 2. Create Python virtual environment
RUN python -m venv --system-site-packages /opt/venv

# 3. Set virtual environment as default
ENV PATH="/opt/venv/bin:${PATH}"

# 4. Install Python dependencies
COPY requirements.txt /tmp/requirements.txt

RUN python -m pip install --no-cache-dir \
    -r /tmp/requirements.txt

# 5. Keep container running for PyCharm
CMD ["sleep", "infinity"]
