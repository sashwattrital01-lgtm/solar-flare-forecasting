FROM python:3.11-slim

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install uv
ENV COPYFILE_DISABLE=1
ENV UV_SYSTEM_INSTALL=1
RUN curl -LsSf https://astral.sh/uv/install.sh | sh

# Set work directory
WORKDIR /app

# Copy requirements and install
COPY pyproject.toml uv.lock ./
RUN uv venv --python 3.11 && \
    uv sync --locked --frozen

# Copy project code
COPY src ./src
COPY scripts ./scripts
COPY app.py .

# Create non-root user
RUN useradd --create-home --shell /bash app && \
    chown -R app:app /app
USER app

# Expose Streamlit port
EXPOSE 8501

# Launch Streamlit
CMD ["uv", "run", "streamlit", "run", "app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--browser.serverAddress='localhost'"]