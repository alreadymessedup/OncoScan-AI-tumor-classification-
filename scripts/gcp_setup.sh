#!/usr/bin/env bash
# One-time GCP setup. Usage: PROJECT=my-proj ./scripts/gcp_setup.sh
set -euo pipefail
PROJECT=${PROJECT:?set PROJECT}
REGION=${REGION:-asia-south1}
BUCKET=${BUCKET:-$PROJECT-oncoscan}

gcloud config set project "$PROJECT"
gcloud services enable container.googleapis.com artifactregistry.googleapis.com storage.googleapis.com
gcloud artifacts repositories create oncoscan --repository-format=docker --location="$REGION" || true
gcloud storage buckets create "gs://$BUCKET" --location="$REGION" || true
gcloud container clusters create-auto oncoscan-cluster --region="$REGION" || true

echo "Upload trained weights:"
echo "  gcloud storage cp models/*.pt gs://$BUCKET/oncoscan/v1/"
echo "Then set MODEL_GCS_URI in k8s/deployment.yaml and bind a service account"
echo "(Workload Identity) with roles/storage.objectViewer on the bucket."
