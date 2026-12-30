#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PATTERN='google|googleapis|gstatic|maps\.google|vis\.gl|react-google-maps|VITE_GOOGLE|GOOGLE_MAPS|GOOGLE_GEOCODING|gmaps|gm_authFailure|GeocodeService|geocode_service|MapPicker|MYSURU_LANDMARKS'

MATCHES="$(grep -rnEI "$PATTERN" \
  --exclude-dir=node_modules \
  --exclude-dir=.git \
  --exclude-dir=dist \
  --exclude-dir=.cache \
  --exclude-dir=__pycache__ \
  --exclude-dir=.venv \
  --exclude-dir=venv \
  --exclude-dir=.pytest_cache \
  --exclude-dir=.ruff_cache \
  --exclude='*.png' --exclude='*.jpg' --exclude='*.webp' --exclude='*.ico' --exclude='package-lock.json' \
  . || true)"

ALLOW_REGEX="$(grep -vE '^\s*(#|$)' .google-gate-allowlist | paste -sd'|' -)"

FILTERED="$(echo "$MATCHES" | sed 's|^\./||' | grep -vE "$ALLOW_REGEX" || true)"

if [[ -n "$FILTERED" ]]; then
  echo "ERROR: Unallowlisted Google/Maps references detected:"
  echo "$FILTERED"
  exit 1
fi

echo "OK: Zero unallowlisted Google or Google Maps references found."
