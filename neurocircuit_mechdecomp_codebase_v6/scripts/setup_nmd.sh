#!/usr/bin/env bash
# Set up a fresh NMD environment without changing system Python.
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
    cat <<'HELP'
Usage: bash scripts/setup_nmd.sh [--full | --precleaned | --model-only] [options]
  --full             Install model, RAPIDTIDE, rsHRF; build the HCP atlas (default).
  --precleaned       Install model, nibabel, rsHRF and HCP atlas; skip RAPIDTIDE/Qt.
  --model-only       Install model and tests; no preprocessing packages or atlas download.
  --python PATH      Python interpreter for a new venv (default: python3.11, then python3).
  --venv PATH        Venv location (default: .venv in the codebase directory).
  --use-current-env  Explicitly install in the currently selected Python environment.
  --skip-atlas       Do not download/build the HCP-space atlas.
  --public-data      Also install Open-fMIND download and BIDS extraction dependencies.
  --torch-backend auto|cpu|default
                     auto: CPU wheel on new Linux x86_64 envs, PyPI default elsewhere.
                     cpu: CPU PyTorch wheel on Linux x86_64.
                     default: use the regular package index.
                     Existing compatible PyTorch installations are retained.
  --help             Show this help.
HELP
}

profile=full
skip_atlas=0
public_data=0
current_env=0
venv=.venv
venv_set=0
python_path=""
torch_backend=auto
while [[ $# -gt 0 ]]; do
    case "$1" in
        --full) profile=full ;;
        --precleaned) profile=precleaned ;;
        --model-only) profile=model-only ;;
        --skip-atlas) skip_atlas=1 ;;
        --public-data) public_data=1 ;;
        --use-current-env) current_env=1 ;;
        --python|--venv|--torch-backend)
            arg="$1"
            if [[ $# -lt 2 || "$2" == --* ]]; then
                echo "Missing value for $arg" >&2; exit 2
            fi
            case "$arg" in
                --python) python_path="$2" ;;
                --venv) venv="$2"; venv_set=1 ;;
                --torch-backend) torch_backend="$2" ;;
            esac
            shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done
case "$torch_backend" in auto|cpu|default) ;; *) echo "Invalid --torch-backend" >&2; exit 2 ;; esac
if [[ "$current_env" == 1 && "$venv_set" == 1 ]]; then
    echo "--venv and --use-current-env cannot be combined." >&2; exit 2
fi
if [[ "$profile" == model-only ]]; then skip_atlas=1; fi

check_python() {
    "$1" -c 'import sys; ok = (3, 10) <= sys.version_info[:2] <= (3, 12); sys.exit(0 if ok else "NMD setup currently supports Python 3.10–3.12; Python 3.11 is recommended.")'
}
if [[ "$current_env" == 1 ]]; then
    if [[ -z "$python_path" ]]; then python_path="$(command -v python || command -v python3)"; fi
    check_python "$python_path"
    echo "Installing into explicitly selected environment: $python_path"
else
    if [[ ! -x "$venv/bin/python" ]]; then
        if [[ -n "$python_path" ]]; then
            :
        elif command -v python3.11 >/dev/null 2>&1; then python_path=python3.11
        else python_path=python3
        fi
        check_python "$python_path"
        "$python_path" -m venv "$venv"
    fi
    venv="$(cd "$venv" && pwd)"
    # Activate only within this script; print the command for the caller later.
    source "$venv/bin/activate"
    python_path="$venv/bin/python"
    check_python "$python_path"
fi
echo "NMD profile: $profile"
"$python_path" --version

if [[ "$torch_backend" == auto ]]; then
    if [[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 && "$current_env" == 0 ]]; then
        torch_backend=cpu
    else
        torch_backend=default
    fi
fi
if [[ "$torch_backend" == cpu ]]; then
    if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
        echo "--torch-backend cpu is available for Linux x86_64; choose default here." >&2
        exit 2
    fi
    # Never replace an installed working CUDA or CPU torch unnecessarily.
    if ! "$python_path" -c 'from importlib.metadata import version; version("torch")' >/dev/null 2>&1; then
        "$python_path" -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1'
    fi
fi
req=requirements.txt
case "$profile" in
    full) req=requirements-hemodynamics.txt ;;
    precleaned) req=requirements-precleaned.txt ;;
esac
"$python_path" -m pip install -r "$req"
if [[ "$public_data" == 1 ]]; then
    "$python_path" -m pip install -r requirements-public.txt
    "$python_path" -c 'import numpy, pyarrow, pandas, nibabel, requests, huggingface_hub; print("Public-data dependencies import successfully")'
fi
"$python_path" -m pip install --no-deps -e .
"$python_path" -m pip check

# Use the selected interpreter's executable directory for external CLI tools.
export PATH="$(dirname "$("$python_path" -c 'import sys; print(sys.executable)')"):$PATH"
export MPLBACKEND=Agg
export QT_QPA_PLATFORM=offscreen
"$python_path" -m neurocircuit.scripts.check_environment --profile "$profile"
if [[ "$skip_atlas" == 0 ]]; then
    # Existing builder uses python from PATH; explicitly point it at this env.
    bash scripts/build_cbgtc_v1_hcp.sh
    "$python_path" -m neurocircuit.scripts.check_environment --atlas-only
fi
"$python_path" -m pytest -q tests
echo "NMD setup complete (profile: $profile)."
if [[ "$current_env" == 0 ]]; then printf 'Activate with: source %q\n' "$venv/bin/activate"; fi
if [[ "$skip_atlas" == 1 ]]; then echo "HCP atlas build skipped."; fi
