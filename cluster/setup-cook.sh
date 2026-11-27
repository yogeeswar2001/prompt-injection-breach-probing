#!/bin/bash
# Run from the project root on the Cook login node.
set -e
. /etc/profile
module purge
module load llm-r580/2026.09
venv_dir="${SEGPROBE_VENV:-$HOME/venvs/segprobe}"
python -m venv "$venv_dir"
source "$venv_dir/bin/activate"
# Cook's base environment is a separate package tree; a venv needs its .pth file.
python - <<'PY'
from pathlib import Path
import sysconfig
base = Path("/nfs/opt/modules/software/llm-r580/2026.09/lib/python3.13/site-packages")
if not (base / "torch").is_dir():
    raise SystemExit(f"Cook module package tree missing: {base}")
(Path(sysconfig.get_path("purelib")) / "llm-r580.pth").write_text(str(base) + "\n")
PY
# Keep the CUDA build supplied by the module when resolving the other packages.
constraints=$(mktemp)
trap 'rm -f "$constraints"' EXIT
python -c 'import torch; print("torch==" + torch.__version__)' > "$constraints"
python -m pip install -c "$constraints" -r requirements.txt
python -m prompt_injection_probe prefetch "$@"
