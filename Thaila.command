#!/bin/zsh
# Launch a fresh five-customer shift on this Mac, or pass --seed 42.
set -eu
cd "${0:A:h}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
if [[ ! -x .venv/bin/mjpython || ! -d .cache/walk-runtime/onnxruntime ]] || ! command -v node >/dev/null; then
  echo "Run the setup in results/kirana/service/README.md first. Node, MuJoCo and ONNX Runtime are required."
  exit 1
fi
export DYLD_LIBRARY_PATH="$(.venv/bin/python -c 'import sysconfig;print(sysconfig.get_config_var("LIBDIR"))')"
export PYTHONPATH=.cache/walk-runtime
echo "Nukkad Kirana • Thaila    |    0 overview    1-5 follow a G1    Space pause"
exec .venv/bin/mjpython -m worlds.kirana.service --live --spaced "$@"
