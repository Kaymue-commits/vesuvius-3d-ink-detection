#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PYRUN=/disk/ssd1/scrollprize-bot-root/venv/bin/python
env -u HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES=1 "$PYRUN" "$HERE/infer_track2_final.py" --verify-checksums "$HERE/checksums.sha256" >/dev/null
exec env -u HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES=1 "$PYRUN" "$HERE/infer_track2_final.py" --config "$HERE/config.json" "$@"
