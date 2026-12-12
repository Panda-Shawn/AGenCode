# source this file: Isaac Gym Python + HORA bundle; set IH_PY to your Isaac Gym (preview 4) python first.
T=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export IH_W=$T
export IH_B=$T/hora_bundle
export PYTHONPATH=$IH_B:$IH_W:$T/../policy${PYTHONPATH:+:$PYTHONPATH}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$T/.torch_ext}
export PYTHONDONTWRITEBYTECODE=1
