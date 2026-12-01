#!/usr/bin/env bash
# requirements.txt is generated from uv.lock (the source of truth): same pinned versions, without dev tools.
# uv does not write the PyTorch CPU index into the export, so it is added here: on Linux, pip then installs
# torch==X+cpu (no CUDA) exactly like `uv sync` does.
set -euo pipefail
cd "$(dirname "$0")/.."
uv export --format requirements-txt --no-dev --no-hashes --no-emit-project -o requirements.txt
{
  echo "# torch on Linux comes from the CPU-only PyTorch index (see [tool.uv.sources] in pyproject.toml)."
  echo "--extra-index-url https://download.pytorch.org/whl/cpu"
  cat requirements.txt
} > requirements.txt.tmp && mv requirements.txt.tmp requirements.txt
echo "requirements.txt: $(grep -cE '^[a-z]' requirements.txt) pacotes"
