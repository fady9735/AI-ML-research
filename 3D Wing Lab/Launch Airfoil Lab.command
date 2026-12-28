#!/bin/sh
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
    echo "First install the project using the README's setup instructions."
    read -r answer
    exit 1
fi
exec .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
