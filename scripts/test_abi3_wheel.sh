#!/usr/bin/env bash
# Install one abi3 wheel into a fresh virtual environment per CPython version and run
# tests/parity against it.
#
# Usage: scripts/test_abi3_wheel.sh <directory with the wheel>
# Environment: ABI3_PYTHONS (default "3.13 3.14"), the CPython versions.
#
# The tests run in a copy of the committed tree from which python/spectrafit_core is
# removed. python/ has to be on the path, because tests/parity imports `oracles`; with
# the source package left in it, the tests would import that and not the wheel.
# The dependencies are the versions of uv.lock, with every extra.
set -euo pipefail

dist=$(realpath "${1:?usage: test_abi3_wheel.sh <directory with the wheel>}")
shopt -s nullglob
wheels=("$dist"/spectrafit_core-*-cp313-abi3-*"$(uname -m)".whl)
shopt -u nullglob
((${#wheels[@]} == 1)) || {
  echo "ERROR: expected one cp313-abi3 wheel for $(uname -m) in $dist, found ${#wheels[@]}" >&2
  exit 1
}

cd "$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
tree=$work/tree
mkdir "$tree"
git archive HEAD | tar -x -C "$tree"
rm -rf "$tree/python/spectrafit_core"
uv export --frozen --no-hashes --no-emit-project --all-extras --group dev >"$work/requirements.txt"

failed=0
for version in ${ABI3_PYTHONS:-3.13 3.14}; do
  venv=$work/venv-$version
  # +gil: uv may else pick an installed free-threaded build, which takes no abi3 wheel.
  # uv downloads no missing CPython for a request with +gil, so install it by its version.
  uv python find --system "$version+gil" >/dev/null 2>&1 || uv python install --quiet "$version"
  uv venv --quiet --python "$version+gil" "$venv"
  VIRTUAL_ENV=$venv uv pip install --quiet --requirement "$work/requirements.txt"
  VIRTUAL_ENV=$venv uv pip install --quiet --no-deps "${wheels[0]}"
  (
    cd "$tree"
    export PYTHONPATH=$tree/python
    "$venv/bin/python" -c '
import sys, spectrafit_core
print(sys.version.split()[0], "imports", spectrafit_core.__file__)
sys.exit("site-packages" not in spectrafit_core.__file__)
'
    "$venv/bin/python" -m pytest tests/parity -q -p no:cacheprovider
  ) || failed=1
done
exit "$failed"
