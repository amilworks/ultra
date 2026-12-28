#!/usr/bin/env bash
# Prepare a server for its first scripts/deploy_ultra_control_stack.sh: folders and
# the NATS configuration. Run it as root, from a checkout or an unpacked release.
# Files that exist stay as they are.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ULTRA_ENV="${ULTRA_ENV:-/etc/ultra/ultra-backend.env}"
ULTRA_RELEASE_ROOT="${ULTRA_RELEASE_ROOT:-/srv/ultra}"
ULTRA_LOCAL_ROOT="${ULTRA_LOCAL_ROOT:-/srv/ultra-local}"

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
    --local-root)
      ULTRA_LOCAL_ROOT="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

SETTINGS_DIR="$(dirname "$ULTRA_ENV")"

mkdir -p \
  "$ULTRA_RELEASE_ROOT/releases" \
  "$ULTRA_RELEASE_ROOT/models/yolo" \
  "$ULTRA_RELEASE_ROOT/shared/artifacts" \
  "$ULTRA_RELEASE_ROOT/shared/uploads" \
  "$ULTRA_RELEASE_ROOT/shared/sessions" \
  "$ULTRA_RELEASE_ROOT/shared/science" \
  "$ULTRA_LOCAL_ROOT/deepagents/workspaces" \
  "$SETTINGS_DIR"

if [ ! -e "$SETTINGS_DIR/nats-server.conf" ]; then
  install -m 0644 "$ROOT/deploy/nats/nats-server.conf" "$SETTINGS_DIR/nats-server.conf"
fi

cat <<EOF
Created the production layout under $ULTRA_RELEASE_ROOT and $ULTRA_LOCAL_ROOT.

Next steps:
  1. Create the user ultra, which the units run as, in the group docker, and give it
     $ULTRA_RELEASE_ROOT/shared and $ULTRA_LOCAL_ROOT/deepagents.
  2. Fill the settings in $SETTINGS_DIR from the examples in deploy/env, mode 0600:
       control plane                ultra-backend.env, postgres-control.env, nats.env
       image services and workers   ultra-imgsvc.env, ultra-worker.env
  3. With the control plane, start PostgreSQL and NATS before the first deploy:
       install -m 0644 deploy/systemd/ultra-postgres.service deploy/systemd/ultra-nats.service /etc/systemd/system/
       systemctl daemon-reload
       systemctl enable --now ultra-postgres ultra-nats
  4. Unpack a release into $ULTRA_RELEASE_ROOT/releases/<git-sha> and run in it:
       DEPLOY_ROLE=all|edge|compute scripts/deploy_ultra_control_stack.sh <git-sha>
  5. Render the Caddy configuration:
       scripts/render_production_templates.py --ultra-env $ULTRA_ENV --output-dir <dir>
EOF
