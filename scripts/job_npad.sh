#!/bin/bash
set -euo pipefail

# O diretório de trabalho é definido pelo sbatch na submissão.
exec python3 ./npad_suite.py "$@"
