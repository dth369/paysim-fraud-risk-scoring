#!/usr/bin/env bash
# Deploy the scoring API and the monitoring dashboard to Google Cloud Run.
#
# Prerequisites (once):
#   1. Install the Google Cloud SDK and run:  gcloud auth login
#   2. Create a project with billing enabled; note its PROJECT_ID.
#   3. Train the model locally so models/ exists (python -m fraud.train).
#
# Usage:  bash deploy/cloudrun.sh <PROJECT_ID> [REGION]
set -euo pipefail

PROJECT_ID="${1:?usage: bash deploy/cloudrun.sh <PROJECT_ID> [REGION]}"
REGION="${2:-asia-southeast1}"
REPO="fraud"
REGISTRY="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}"
TAG="$(git rev-parse --short HEAD 2>/dev/null || date +%s)"

cd "$(dirname "$0")/.."
[ -f models/model.joblib ] || { echo "models/ is missing: run python -m fraud.train first" >&2; exit 1; }

echo "==> Project ${PROJECT_ID}, region ${REGION}, tag ${TAG}"
gcloud config set project "${PROJECT_ID}" >/dev/null
gcloud services enable run.googleapis.com artifactregistry.googleapis.com

if ! gcloud artifacts repositories describe "${REPO}" --location "${REGION}" >/dev/null 2>&1; then
  gcloud artifacts repositories create "${REPO}" --repository-format docker --location "${REGION}" \
    --description "Fraud detection images"
fi
gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet

echo "==> Build and push images"
docker build --platform linux/amd64 -t "${REGISTRY}/fraud-api:${TAG}" -f Dockerfile .
docker build --platform linux/amd64 -t "${REGISTRY}/fraud-dashboard:${TAG}" -f Dockerfile.dashboard .
docker push "${REGISTRY}/fraud-api:${TAG}"
docker push "${REGISTRY}/fraud-dashboard:${TAG}"

# One instance: destination history and the decision log live in memory / local
# SQLite, so they must not be split across replicas. It also caps cost.
echo "==> Deploy API"
gcloud run deploy fraud-api --image "${REGISTRY}/fraud-api:${TAG}" --region "${REGION}" \
  --port 8000 --memory 1Gi --cpu 1 --min-instances 0 --max-instances 1 --allow-unauthenticated
API_URL="$(gcloud run services describe fraud-api --region "${REGION}" --format 'value(status.url)')"

echo "==> Deploy dashboard"
gcloud run deploy fraud-dashboard --image "${REGISTRY}/fraud-dashboard:${TAG}" --region "${REGION}" \
  --port 8501 --memory 512Mi --cpu 1 --min-instances 0 --max-instances 1 --allow-unauthenticated \
  --set-env-vars "API_URL=${API_URL}"
DASHBOARD_URL="$(gcloud run services describe fraud-dashboard --region "${REGION}" --format 'value(status.url)')"

echo
echo "API:        ${API_URL}   (docs: ${API_URL}/docs)"
echo "Dashboard:  ${DASHBOARD_URL}"
curl -fs "${API_URL}/health" && echo
