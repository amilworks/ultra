#!/usr/bin/env bash
set -euo pipefail

ULTRA_ENV="${ULTRA_ENV:-/etc/ultra/ultra-backend.env}"
ULTRA_RELEASE_ROOT="${ULTRA_RELEASE_ROOT:-/srv/ultra}"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --ultra-env)
      ULTRA_ENV="$2"
      shift 2
      ;;
    --root)
      ULTRA_RELEASE_ROOT="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

mkdir -p \
  "$ULTRA_RELEASE_ROOT/releases" \
  "$ULTRA_RELEASE_ROOT/models/yolo" \
  "$ULTRA_RELEASE_ROOT/shared/artifacts" \
  "$ULTRA_RELEASE_ROOT/shared/uploads" \
  "$ULTRA_RELEASE_ROOT/shared/sessions" \
  "$ULTRA_RELEASE_ROOT/shared/science" \
  "$(dirname "$ULTRA_ENV")"

echo "Created production layout under $ULTRA_RELEASE_ROOT"
echo "Place backend env at: $ULTRA_ENV"
echo "Next steps:"
echo "  1. Fill $ULTRA_ENV from deploy/env/ultra-backend.env.example"
echo "  2. Render the Caddy configuration with scripts/render_production_templates.py --ultra-env $ULTRA_ENV --output-dir <dir>"
echo "  3. Install deploy/systemd/*.service and deploy/systemd/*.target"
