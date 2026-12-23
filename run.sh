#!/bin/sh
# Starts the function generator in its own virtual environment (.venv next to this file),
# creating it on first use and updating it when requirements.txt changes.
# Options are passed on, e.g.  ./run.sh --sim
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python

if ! "$PY" -c "" 2>/dev/null; then
    if ! python3 -c "import sys; sys.exit(sys.version_info < (3, 10))"; then
        echo "Python 3.10 or newer is required." >&2
        exit 1
    fi
    echo "Creating virtual environment in .venv ..."
    if ! python3 -m venv --clear .venv; then
        echo "Could not create it. On Debian or Ubuntu: sudo apt install python3-venv" >&2
        exit 1
    fi
fi

# The copy is written only after a successful install, so an interrupted one is retried.
if ! cmp -s requirements.txt .venv/installed-requirements.txt; then
    echo "Installing packages (needs internet, may take a few minutes) ..."
    "$PY" -m pip install --disable-pip-version-check -r requirements.txt
    cp requirements.txt .venv/installed-requirements.txt
fi

exec "$PY" -m pyfungen "$@"
