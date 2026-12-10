#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode="${1:-run}"
if [[ "$mode" == "--reproduce" || "$mode" == "--development-only" ]]; then
  dest="${2:?请给出独立的空目录路径}"
  mkdir -p "$dest"
  if [[ -n "$(ls -A "$dest")" ]]; then
    echo "目标目录已有文件，请指定空目录。" >&2
    exit 2
  fi
  cp -R src tests run_all.sh runtime.sh requirements.txt PROJECT_SPEC.md README.md .gitignore "$dest/"
  if [[ -f BLOCKERS.md ]]; then cp BLOCKERS.md "$dest/"; fi
  if [[ -f reports/reproduction_check.json ]]; then
    mkdir -p "$dest/reports"
    cp reports/reproduction_check.json "$dest/reports/reference_reproduction_check.json"
    sed 's|(reports/reproduction_check.json)|(reports/reference_reproduction_check.json)|g' README.md > "$dest/README.md"
  fi
  # Reuse the current interpreter only if the caller did not select a new one.
  if [[ -z "${PYTHON:-}" && -x .venv/bin/python && -z "${PYTHON_BASE:-}" ]]; then export PYTHON="$PWD/.venv/bin/python"; fi
  cd "$dest"
elif [[ "$mode" != "run" ]]; then
  echo "用法：./run_all.sh [--reproduce 空目录 | --development-only 空目录]" >&2
  exit 2
fi
mkdir -p configs data/{raw,processed} features/candidates figures models results report reports/logs
if [[ -z "${PYTHON:-}" && ! -x .venv/bin/python ]]; then
  "${PYTHON_BASE:-python3.12}" -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt 2>&1 | tee reports/logs/install.log
fi
source runtime.sh
"$PYTHON" --version > reports/logs/python-version.txt
"$PYTHON" -m pip freeze > reports/logs/pip-freeze.txt
if [[ ! -f results/test_receipt.json ]]; then
  for item in "p0 data_audit" "p1 baseline" "p2 efe_search" "p3 train_mdt"; do
    read -r tag module <<< "$item"
    "$PYTHON" -u -m "src.$module" 2>&1 | tee "reports/logs/$tag.log"
  done
  if [[ "$mode" == "--development-only" ]]; then exit 0; fi
fi
"$PYTHON" -u -m src.evaluate 2>&1 | tee reports/logs/p4.log
"$PYTHON" -u -m src.plots 2>&1 | tee reports/logs/plots.log
"$PYTHON" -m pytest -q 2>&1 | tee reports/logs/tests.log
"$PYTHON" -m src.report 2>&1 | tee reports/logs/p5.log

