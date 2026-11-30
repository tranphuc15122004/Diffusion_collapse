#!/usr/bin/env bash
set -euo pipefail

WORKDIR="/home/tuantb/diffusion_collapse"
echo "=== MASTER PHASE A T4 PIPELINE START: $(date -Is) ==="
bash "${WORKDIR}/scripts/run_wave_a1_t4.sh"
echo "=== WAVE A1 FINISHED: $(date -Is) -> STARTING WAVE A2.1 (FM-3 FULL POPQA 200q) ==="
bash "${WORKDIR}/scripts/run_wave_a2_fm3.sh" nf4
echo "=== MASTER PHASE A T4 PIPELINE COMPLETE: $(date -Is) ==="
