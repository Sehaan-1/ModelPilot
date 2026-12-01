#!/bin/bash

echo MODELPILOT_SERVER_HOST="${MODELPILOT_SERVER_HOST:-0.0.0.0}"
echo MODELPILOT_SERVER_PORT="${MODELPILOT_SERVER_PORT:-8008}"
echo MODELPILOT_DATA_DIR="${MODELPILOT_DATA_DIR:-/var/lib/modelpilot}"

exec python3 -m modelpilot.backend.main \
    --host "${MODELPILOT_SERVER_HOST:-0.0.0.0}" \
    --port "${MODELPILOT_SERVER_PORT:-8008}" \
    --data-dir "${MODELPILOT_DATA_DIR:-/var/lib/modelpilot}"
