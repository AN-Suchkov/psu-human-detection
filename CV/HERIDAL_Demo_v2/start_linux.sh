#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ ! -x .demo-env/bin/python ]]; then echo "Run bash setup_linux.sh once first"; exit 1; fi
.demo-env/bin/python src/demo_desktop.py "$@"
