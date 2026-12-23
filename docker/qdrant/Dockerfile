FROM qdrant/qdrant:latest

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ARG SNAPSHOT_URL=https://github.com/yanaix10/RAG-HybridSearch/releases/download/v0.1.0-index/handbook_hybrid.snapshot.gz
RUN curl -fsSL "$SNAPSHOT_URL" -o /qdrant/handbook_hybrid.snapshot.gz

COPY docker/qdrant/entrypoint.sh /qdrant/custom-entrypoint.sh
RUN chmod +x /qdrant/custom-entrypoint.sh

EXPOSE 6333

ENTRYPOINT ["/qdrant/custom-entrypoint.sh"]
