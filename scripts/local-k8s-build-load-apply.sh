#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export DOCKER_BUILDKIT=1
CLUSTER_NAME="${CLUSTER_NAME:-kind}"

docker build -f kserve/Dockerfile -t f1-brain:local "$ROOT"
docker build -f worker/Dockerfile -t f1-worker:local "$ROOT"

if command -v kind >/dev/null 2>&1; then
  kind load docker-image f1-brain:local --name "$CLUSTER_NAME"
  kind load docker-image f1-worker:local --name "$CLUSTER_NAME"
else
  echo "kind not found; load f1-brain:local and f1-worker:local into your cluster runtime manually." >&2
fi

kubectl apply -k "$ROOT/k8s/local"

echo "Wait for InferenceService: kubectl get inferenceservice f1-brain -w"
echo "Then run workers (one URL per Job):"
echo "  $ROOT/scripts/create-worker-job.sh 'https://www.youtube.com/watch?v=...'"
