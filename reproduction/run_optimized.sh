#!/usr/bin/env bash
# Resolve the project from this launcher, independent of the caller's cwd.
set -euo pipefail

HVAC_PROJECT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
HVAC_PYTHON="${HVAC_PROJECT_DIR}/.venv/bin/python"

if [[ ! -x "${HVAC_PYTHON}" ]]; then
    printf 'Project Python is unavailable: %s\n' "${HVAC_PYTHON}" >&2
    printf 'Create or repair the virtual environment in this Competition directory first.\n' >&2
    exit 1
fi

cd -- "${HVAC_PROJECT_DIR}"
if [[ $# -eq 0 ]]; then
    set -- --help
fi
exec "${HVAC_PYTHON}" "${HVAC_PROJECT_DIR}/train_optimized.py" "$@"
