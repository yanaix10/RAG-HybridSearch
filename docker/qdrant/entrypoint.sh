#!/usr/bin/env bash
set -euo pipefail

cd /qdrant

TARGET_PORT="${PORT:-6333}"
SNAPSHOT_GZ="/qdrant/handbook_hybrid.snapshot.gz"
SNAPSHOT_TMP="/tmp/handbook_hybrid.snapshot"
COLLECTION_NAME="${QDRANT_COLLECTION:-handbook_hybrid}"

if [ ! -d "/qdrant/storage/collections/${COLLECTION_NAME}" ] && [ -f "$SNAPSHOT_GZ" ]; then
  echo "[qdrant-boot] Restoring pre-built ${COLLECTION_NAME} snapshot..."
  gzip -dc "$SNAPSHOT_GZ" > "$SNAPSHOT_TMP"

  (
    unset QDRANT__SERVICE__API_KEY
    export QDRANT__SERVICE__HOST=127.0.0.1
    export QDRANT__SERVICE__HTTP_PORT=16333
    export QDRANT__SERVICE__GRPC_PORT=16334
    exec /qdrant/qdrant
  ) >/tmp/qdrant-boot.log 2>&1 &
  BOOT_PID=$!

  ready=0
  for _ in $(seq 1 60); do
    if curl -fsS http://127.0.0.1:16333/healthz >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 0.5
  done

  if [ "$ready" -ne 1 ]; then
    echo "[qdrant-boot] Bootstrap instance failed to become healthy:"
    cat /tmp/qdrant-boot.log || true
    kill -TERM "$BOOT_PID" 2>/dev/null || true
    exit 1
  fi

  curl -fsS -X POST "http://127.0.0.1:16333/collections/${COLLECTION_NAME}/snapshots/upload" \
    -F "snapshot=@${SNAPSHOT_TMP}" >/dev/null

  kill -TERM "$BOOT_PID" 2>/dev/null || true
  wait "$BOOT_PID" || true
  rm -f "$SNAPSHOT_TMP" /tmp/qdrant-boot.log
  echo "[qdrant-boot] Snapshot restore complete."
fi

export QDRANT__SERVICE__HOST="0.0.0.0"
export QDRANT__SERVICE__HTTP_PORT="$TARGET_PORT"

exec /qdrant/entrypoint.sh
