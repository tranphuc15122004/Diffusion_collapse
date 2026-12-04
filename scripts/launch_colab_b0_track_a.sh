#!/usr/bin/env bash
# Automated Colab A100 (G4 fallback) launcher for Phase B0 Track A (Dream + Qwen + E3 + E2 + E5/E8 + PPL + E6-T3).
# Enforces hard 40 CU cap (balance floor >= 132.0 CU), pins transformers==4.57.6, never logs HF_TOKEN,
# downloads results cleanly, and always runs `colab stop` on EXIT.

set -euo pipefail

ROOT="/home/tuantb/diffusion_collapse"
COLAB="/home/tuantb/miniconda3/bin/colab"
SESSION="b0_track_a"
START_BALANCE_FLOOR="132.0"
SCRATCH="/home/tuantb/.gemini/antigravity-cli/brain/938df2bd-c6ea-439c-b07c-013eacbd7cbd/scratch"
mkdir -p "$SCRATCH" "$ROOT/results/phase_b0"

cleanup() {
  echo "=== [COLAB CLEANUP] Stopping session $SESSION ==="
  "$COLAB" stop -s "$SESSION" </dev/null || true
  sleep 2
  "$COLAB" usage </dev/null || true
  "$COLAB" sessions </dev/null || true
}
trap cleanup EXIT

check_cu_cap() {
  local bal
  bal=$("$COLAB" usage </dev/null | awk '/Current balance:/ {print $3}')
  echo "[CU CHECK] Current balance: ${bal} CU (hard floor: ${START_BALANCE_FLOOR} CU)"
  python3 -c "import sys; sys.exit(0 if float('${bal}') >= float('${START_BALANCE_FLOOR}') else 1)"
}

echo "=== [1/6] Packing lightweight repo + WS-5 chunk-0 prefixes ==="
cd "$ROOT"
tar -czf "$SCRATCH/dc_b0_bundle.tar.gz" \
  configs data src scripts requirements.txt \
  results/phase_a5_ws5/ws5_s2_dream/ws5_val_dream_c00_thalf \
  results/phase_a5_ws5/ws5_s2_dream/ws5_val_dream_c11_thalf \
  results/phase_a5_ws5/ws5_s2_dream/ws5_val_qwen_ar_t10 \
  results/phase_a5_ws5/ws5_s2_dream/*/predictions.jsonl \
  results/phase_a5_ws5/ws5_s2_llada/*/predictions.jsonl
ls -lh "$SCRATCH/dc_b0_bundle.tar.gz"

echo "=== [2/6] Provisioning Colab GPU (A100 primary, G4 instant fallback) ==="
check_cu_cap
if COLAB_CLI_REQUEST_TIMEOUT=60 COLAB_CLI_ASSIGN_RETRIES=2 "$COLAB" new -s "$SESSION" --gpu A100 </dev/null; then
  echo "[COLAB] Provisioned A100 successfully."
else
  echo "[COLAB] A100 unavailable (503); falling back to G4 (RTX PRO 6000 95GB)..."
  COLAB_CLI_REQUEST_TIMEOUT=60 COLAB_CLI_ASSIGN_RETRIES=2 "$COLAB" new -s "$SESSION" --gpu G4 </dev/null
fi
"$COLAB" usage </dev/null

echo "=== [3/6] Uploading repo bundle & bootstrapping pinned transformers==4.57.6 ==="
"$COLAB" upload -s "$SESSION" "$SCRATCH/dc_b0_bundle.tar.gz" /content/dc_b0_bundle.tar.gz </dev/null

cat << 'EOF' > "$SCRATCH/colab_bootstrap.py"
import os, subprocess, sys, tarfile, torch
os.makedirs("/content/diffusion_collapse", exist_ok=True)
with tarfile.open("/content/dc_b0_bundle.tar.gz", "r:gz") as tf:
    tf.extractall("/content/diffusion_collapse")
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "transformers==4.57.6", "huggingface_hub==0.36.2", "accelerate==1.13.0", "einops==0.8.2"
])
import transformers
print("GPU:", torch.cuda.get_device_name(0), "| VRAM GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
print("Pinned transformers:", transformers.__version__)
EOF
"$COLAB" exec -s "$SESSION" -f "$SCRATCH/colab_bootstrap.py" --timeout 300 </dev/null

HF_TOK_VAL="$(cat ~/.cache/huggingface/token | tr -d '\r\n')"

run_remote_stage() {
  local stg="$1"
  check_cu_cap
  cat << EOF > "$SCRATCH/colab_run_${stg}.py"
import os, subprocess, sys
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
subprocess.check_call([
    sys.executable, "-u", "/content/diffusion_collapse/scripts/run_phase_b0_colab.py",
    "--stage", "${stg}",
])
EOF
  echo "=== [COLAB STAGE: ${stg}] ==="
  "$COLAB" exec -s "$SESSION" -f "$SCRATCH/colab_run_${stg}.py" --timeout 0 --env "HF_TOKEN=${HF_TOK_VAL}" </dev/null
}

echo "=== [4/6] Running Track A S2 (E3 + E1-Dream + E4 Base) ==="
run_remote_stage "s2_dream"

echo "=== [5/6] Running Track A S3 (E2-Dream + E5/E8 K=32) & PPL + E6-T3 Judge ==="
run_remote_stage "s3_dream"
run_remote_stage "ppl_and_e6t3"

echo "=== [6/6] Packaging & downloading Colab results ==="
cat << 'EOF' > "$SCRATCH/colab_pack_out.py"
import os, tarfile
out_tar = "/content/colab_b0_results.tar.gz"
with tarfile.open(out_tar, "w:gz") as tf:
    tf.add("/content/diffusion_collapse/results/phase_b0", arcname="phase_b0")
print("Packed:", out_tar, "size MB:", round(os.path.getsize(out_tar) / 1e6, 2))
EOF
"$COLAB" exec -s "$SESSION" -f "$SCRATCH/colab_pack_out.py" --timeout 180 </dev/null
"$COLAB" download -s "$SESSION" /content/colab_b0_results.tar.gz "$SCRATCH/colab_b0_results.tar.gz" </dev/null
tar -xzf "$SCRATCH/colab_b0_results.tar.gz" -C "$ROOT/results/"
echo "=== [COLAB TRACK A COMPLETE & EXTRACTED TO $ROOT/results/phase_b0] ==="
