#!/usr/bin/env bash
set -euo pipefail
cd /home/lyceum/memory-experiment
sudo -n apt-get update -qq
sudo -n apt-get install -y -qq python3-dev ninja-build
if [ ! -x /home/lyceum/.local/bin/uv ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
UV=/home/lyceum/.local/bin/uv
"$UV" venv --python /usr/bin/python3 /home/lyceum/memory-venv
"$UV" pip install --python /home/lyceum/memory-venv/bin/python vllm==0.33.0 huggingface_hub flashinfer-cubin
export PATH="/home/lyceum/memory-venv/bin:$PATH"
/home/lyceum/memory-venv/bin/python -m pip freeze > output/memory_ordinary_comparison/environment.txt 2>/dev/null || \
  "$UV" pip freeze --python /home/lyceum/memory-venv/bin/python > output/memory_ordinary_comparison/environment.txt
/home/lyceum/memory-venv/bin/python -u - <<'PY'
import json
from pathlib import Path
from huggingface_hub import snapshot_download
revision = '8f33b98937c6031bb49e713dee3e8e185aafd26f'
path = snapshot_download('Qwen/Qwen3.6-27B', revision=revision,
                         ignore_patterns=['*.gguf', '*.bin', '*.pt', '*.pth', 'onnx/*'])
out = Path('output/memory_ordinary_comparison')
(out / 'model_snapshot.json').write_text(json.dumps({
    'repo_id': 'Qwen/Qwen3.6-27B', 'revision': revision, 'path': path,
    'historical_revision_verified': False,
    'note': 'Pinned current official BF16 snapshot; historical thesis snapshot revision unavailable locally.'
}, indent=2) + '\n')
(out / 'model_path.txt').write_text(path + '\n')
print('Model ready:', path, flush=True)
PY
MODEL_PATH="$(cat output/memory_ordinary_comparison/model_path.txt)"
/home/lyceum/memory-venv/bin/python -u experiments/memory_ordinary_comparison/generate.py --model "$MODEL_PATH"
