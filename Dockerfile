FROM --platform=linux/amd64 python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc g++ make libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY scripts/ ./scripts/
COPY model_artifacts/ ./model_artifacts/
COPY run.sh ./
RUN sed -i 's/\r$//' run.sh && chmod +x run.sh

VOLUME ["/tcdata", "/work"]

CMD ["sh", "run.sh"]
