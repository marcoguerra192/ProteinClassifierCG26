#!/usr/bin/env bash
# This script installs the required dependencies into a local venv virtual environment.
# Use it with:
# ./install.sh
set -euo pipefail

PYTHON=${PYTHON:-python3}
VENV_DIR="venv"


TORCH_VARIANT="cpu"
for arg in "$@"; do
    case "$arg" in
        --gpu) TORCH_VARIANT="gpu" ;;
        -h|--help) echo "Usage: ./install.sh [--gpu]"; exit 0 ;;
        *) echo "Unknown option: $arg"; exit 1 ;;
    esac
done

echo "Checking Python "
if ! command -v "$PYTHON" &>/dev/null; then
    echo "ERROR: python3 not found. Install Python 3.10 or newer and re-run."
    exit 1
fi
PY_VER=$("$PYTHON" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
echo "    found Python $PY_VER"

# Check that venv is installed
if ! "$PYTHON" -c "import venv" &>/dev/null; then
    echo "ERROR: the 'venv' module is missing."
    echo "  On Ubuntu run:  sudo apt-get install -y python3-venv python3-pip"
    exit 1
fi

echo "Creating virtual environment in ./$VENV_DIR "
"$PYTHON" -m venv "$VENV_DIR"

source "$VENV_DIR/bin/activate"

echo "Upgrading pip"
python -m pip install --upgrade pip setuptools wheel

if [ "$TORCH_VARIANT" = "gpu" ]; then
    echo "Installing PyTorch with CUDA 12.1 support"
    python -m pip install torch --index-url https://download.pytorch.org/whl/cu121
else
    echo "Installing PyTorch (CPU build; use --gpu for CUDA)"
    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
fi


echo "Installing remaining dependencies"
python -m pip install -r requirements.txt

echo ""
echo "Done. Activate the environment with:"
echo "source $VENV_DIR/bin/activate"
echo "then reproduce the main result with:"
echo "python reproduce_table1.py"
