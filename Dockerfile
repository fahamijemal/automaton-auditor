FROM python:3.11-slim

# Install git (required for sandboxed repo cloning)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast dependency resolution
RUN pip install uv --no-cache-dir

WORKDIR /app

# Layer caching: install deps before copying source
COPY pyproject.toml ./
RUN uv pip install --system -e . --no-cache

# Copy source code
COPY . .

# Security: never run as root
RUN useradd --no-create-home --shell /bin/false auditor
USER auditor

ENTRYPOINT ["python", "main.py"]
CMD ["--help"]
