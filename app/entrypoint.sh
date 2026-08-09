#!/bin/bash
set -e

.venv/bin/streamlit run src/ui/general.py --server.port 8501 --server.address 0.0.0.0 &
.venv/bin/streamlit run src/ui/admin.py --server.port 8502 --server.address 0.0.0.0 &

wait -n
