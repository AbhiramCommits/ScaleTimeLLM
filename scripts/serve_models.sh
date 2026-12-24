#!/usr/bin/env bash
# Serve both models on one GPU: 0.5B on port 8200, 1.5B on port 8201.
# Usage: serve_models.sh start | stop
set -euo pipefail
LOGS="${LOGS:-logs}"
mkdir -p "$LOGS"
if [[ "${1:-start}" == stop ]]; then
  for pid in "$LOGS"/vllm-*.pid; do
    [[ -f "$pid" ]] && kill -TERM -- "-$(cat "$pid")" 2>/dev/null || true
    rm -f "$pid"
  done
  exit 0
fi
# /reset_prefix_cache, used between cost measurements, is a development endpoint.
export VLLM_SERVER_DEV_MODE=1 VLLM_NO_USAGE_STATS=1
serve() { # model port memory-fraction
  setsid nohup vllm serve "$1" --host 127.0.0.1 --port "$2" --dtype float16 \
    --gpu-memory-utilization "$3" --max-model-len 4096 --enable-prompt-tokens-details \
    --generation-config vllm > "$LOGS/vllm-$2.log" 2>&1 < /dev/null &
  echo $! > "$LOGS/vllm-$2.pid"
  for _ in $(seq 300); do
    curl -sf "http://127.0.0.1:$2/health" > /dev/null && return
    sleep 1
  done
  tail -30 "$LOGS/vllm-$2.log"
  return 1
}
serve Qwen/Qwen2.5-0.5B-Instruct 8200 0.40
serve Qwen/Qwen2.5-1.5B-Instruct 8201 0.45
