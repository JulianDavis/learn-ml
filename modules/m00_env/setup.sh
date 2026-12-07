#!/usr/bin/env bash
# One-time environment setup inside WSL (Debian 12). Safe to re-run.
#   bash modules/m00_env/setup.sh
set -euo pipefail
repo="$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)"
export PATH="$HOME/.local/bin:$PATH"

# 1. System packages. These need root, so this script only checks for them.
missing=()
for tool in arm-none-eabi-gcc clang gcc pipx; do
  command -v "$tool" >/dev/null || missing+=("$tool")
done
if [ "${#missing[@]}" -gt 0 ]; then
  echo "Missing: ${missing[*]}" >&2
  echo "Install with:" >&2
  echo "  sudo apt-get install -y gcc gcc-arm-none-eabi libnewlib-arm-none-eabi clang llvm pipx" >&2
  exit 1
fi

# 2. uv, the Python environment manager, from PyPI.
if ! command -v uv >/dev/null; then
  pipx install uv
fi
uv --version

# 3. Python environment (in ~/.venvs/asm-lab; includes PyTorch with CUDA).
cd "$repo"
./lab python -c "
import torch, unicorn, capstone
print('python env ok')
print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print('gpu:', p.name, '|', round(p.total_memory / 2**30, 1), 'GiB')
print('unicorn', unicorn.__version__, '| capstone', capstone.__version__)
"
