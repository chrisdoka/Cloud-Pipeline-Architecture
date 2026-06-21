#!/usr/bin/env bash
set -euo pipefail

# Create a uniquely named ConfigMap (VIDEO_URL) and a Batch Job that runs the worker once.
# Usage:
#   ./scripts/create-worker-job.sh 'https://www.youtube.com/watch?v=VIDEO_ID'
#   ./scripts/create-worker-job.sh 'https://...' my-custom-job-name
#
# Requires: kubectl, cluster already has PVC + InferenceService (e.g. kubectl apply -k k8s/local).

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TEMPLATE="$ROOT/k8s/local/worker-job.template.yaml"

if [[ $# -lt 1 ]] || [[ "${1:-}" == "-h" ]] || [[ "${1:-}" == "--help" ]]; then
  echo "Usage: $0 <VIDEO_URL> [JOB_NAME]" >&2
  echo "  VIDEO_URL: YouTube or direct video URL (quoted if it contains &)." >&2
  echo "  JOB_NAME: optional; must match [a-z0-9]([-a-z0-9]*[a-z0-9])? (max 63 chars)." >&2
  exit 1
fi

VIDEO_URL="$1"

if [[ -n "${2:-}" ]]; then
  JOB_NAME="$2"
else
  JOB_NAME="f1w-$(date +%s)-$(openssl rand -hex 2)"
fi

# RFC 1123 subdomain (Kubernetes names)
if ! [[ "$JOB_NAME" =~ ^[a-z0-9]([-a-z0-9]*[a-z0-9])?$ ]]; then
  echo "Invalid JOB_NAME: use lowercase letters, digits, hyphens; max 63 chars." >&2
  exit 1
fi

if [[ ${#JOB_NAME} -gt 63 ]]; then
  echo "JOB_NAME must be at most 63 characters." >&2
  exit 1
fi

CM_NAME="${JOB_NAME}-vid"
if [[ ${#CM_NAME} -gt 63 ]]; then
  echo "Derived ConfigMap name too long; use a shorter JOB_NAME." >&2
  exit 1
fi

if [[ ! -f "$TEMPLATE" ]]; then
  echo "Missing template: $TEMPLATE" >&2
  exit 1
fi

kubectl create configmap "$CM_NAME" \
  --from-literal=VIDEO_URL="$VIDEO_URL" \
  --dry-run=client -o yaml | kubectl apply -f -
kubectl label configmap "$CM_NAME" app=f1-worker-pipeline --overwrite

sed \
  -e "s/REPLACE_JOB_NAME/${JOB_NAME}/g" \
  -e "s/REPLACE_CM_NAME/${CM_NAME}/g" \
  "$TEMPLATE" | kubectl apply -f -

echo "Created ConfigMap $CM_NAME and Job $JOB_NAME"
echo "Watch: kubectl logs -f job/${JOB_NAME} -c worker"
