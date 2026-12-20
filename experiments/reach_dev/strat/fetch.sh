#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
s="${1:?session}"; cli="$HOME/bienkieu_env/bin/colab"
"$cli" ssh -s "$s" -- bash -c 'cd /content/pac18; mkdir -p strat_cells; tar -czf /content/strat_cells.tgz strat_cells -C /content strat.log; tail -4 /content/strat.log; ls strat_cells | wc -l' </dev/null
"$cli" download -s "$s" /content/strat_cells.tgz strat_cells.tgz </dev/null
tar -xzf strat_cells.tgz
