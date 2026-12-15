#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
python3 -m venv .demo-env
index=cpu
if [[ "${1:-cpu}" == "cuda" ]]; then index=cu128; fi
.demo-env/bin/python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url "https://download.pytorch.org/whl/$index"
.demo-env/bin/python -m pip install -r requirements-demo.txt
.demo-env/bin/python -c "import tkinter; import torch; print('CUDA available:',torch.cuda.is_available())"
echo "Ready. Use: bash start_linux.sh"
