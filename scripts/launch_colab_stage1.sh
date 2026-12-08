#!/usr/bin/env bash
# Persistent Colab A100 auto-retry launcher for Phase B Stage 1:
#   - Card 1: Matched-Temperature Control (AR T=0.6 & dLLM T=1.0 on val_unseen + K=32 + short_suite)
#   - Card 2: Order-Only Control + Block Diffusion (Dream, LLaDA, SDAR-8B-Chat-b32, LLaDA2.0-mini on CovQA K=32)
#
# Features:
#   - Reuses an already-live session if present; otherwise auto-retries A100 until allocated.
#   - Runs remote steps detached on the Colab VM so transient Jupyter websocket drops never kill or hang GPU jobs.
#   - Downloads results incrementally after EVERY stage, and stops the session cleanly on normal exit.

set -euo pipefail

ROOT="/home/tuantb/diffusion_collapse"
COLAB="/home/tuantb/miniconda3/bin/colab"
SESSION="${COLAB_SESSION:-stage1_a100}"
RETRY_SLEEP="${RETRY_SLEEP:-20}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-0}"  # 0 = retry indefinitely until allocated
STAGES="${STAGES:-smoke card1_ar_t06 card1_dllm_t10 card2_full_canvas card2_block_diff}"
SCRATCH="/home/tuantb/.gemini/antigravity-cli/brain/c8cde136-5af1-4427-87c2-a311ff2f714a/scratch"
mkdir -p "$SCRATCH" "$ROOT/results"

PROVISIONED=0

cleanup() {
  if [ "$PROVISIONED" -eq 1 ]; then
    echo "=== [COLAB CLEANUP] Stopping session $SESSION ==="
    "$COLAB" stop -s "$SESSION" </dev/null || true
    sleep 2
    "$COLAB" usage </dev/null || true
    "$COLAB" sessions </dev/null || true
  fi
}
trap cleanup EXIT

exec_file_retry() {
  local py_file="$1"
  local timeout_sec="${2:-90}"
  local env_args=("${@:3}")
  local attempt=0
  while [ "$attempt" -lt 8 ]; do
    attempt=$((attempt + 1))
    if timeout --kill-after=10 "$timeout_sec" "$COLAB" exec -s "$SESSION" -f "$py_file" --timeout "$timeout_sec" "${env_args[@]}" </dev/null; then
      return 0
    fi
    echo "[EXEC RETRY] colab exec failed/timed out on $py_file (attempt $attempt/8); sleeping 10s..." >&2
    sleep 10
  done
  return 1
}

upload_retry() {
  local local_path="$1"
  local remote_path="$2"
  local attempt=0
  while [ "$attempt" -lt 6 ]; do
    attempt=$((attempt + 1))
    if timeout --kill-after=10 180 "$COLAB" upload -s "$SESSION" "$local_path" "$remote_path" </dev/null; then
      return 0
    fi
    echo "[UPLOAD RETRY] colab upload failed ($local_path -> $remote_path, attempt $attempt/6); sleeping 10s..." >&2
    sleep 10
  done
  return 1
}

download_retry() {
  local remote_path="$1"
  local local_path="$2"
  local attempt=0
  while [ "$attempt" -lt 6 ]; do
    attempt=$((attempt + 1))
    if timeout --kill-after=10 180 "$COLAB" download -s "$SESSION" "$remote_path" "$local_path" </dev/null; then
      return 0
    fi
    echo "[DOWNLOAD RETRY] colab download failed ($remote_path -> $local_path, attempt $attempt/6); sleeping 10s..." >&2
    sleep 10
  done
  return 1
}

run_detached_remote() {
  local tag="$1"
  local target_py="$2"
  local env_flag="${3:-}"
  local launch_py="$SCRATCH/launch_${tag}.py"
  local poll_py="$SCRATCH/poll_${tag}.py"
  local log_remote="/content/dc_${tag}.log"
  local rc_remote="/content/dc_${tag}.rc"
  local env_args=()
  if [ -n "$env_flag" ]; then
    env_args=(--env "$env_flag")
  fi

  # Upload the target script to /content/
  upload_retry "$target_py" "/content/dc_task_${tag}.py"

  cat << EOF > "$launch_py"
import os, subprocess, sys
for p in ("$log_remote", "$rc_remote"):
    if os.path.exists(p):
        os.remove(p)
wrapper = (
    "import subprocess, sys\n"
    "with open('$log_remote', 'w') as lf:\n"
    "    rc = subprocess.call([sys.executable, '-u', '/content/dc_task_${tag}.py'], stdout=lf, stderr=subprocess.STDOUT)\n"
    "with open('$rc_remote', 'w') as rf:\n"
    "    rf.write(str(rc))\n"
)
subprocess.Popen([sys.executable, "-c", wrapper], start_new_session=True)
print("[REMOTE LAUNCHED] ${tag} -> $log_remote", flush=True)
EOF
  exec_file_retry "$launch_py" 60 "${env_args[@]}"

  cat << EOF > "$poll_py"
import os
log_p, rc_p = "$log_remote", "$rc_remote"
off_p = "/content/dc_${tag}.off"
off = int(open(off_p).read().strip()) if os.path.exists(off_p) else 0
if os.path.exists(log_p):
    with open(log_p, "r", errors="replace") as f:
        f.seek(off)
        chunk = f.read()
        new_off = f.tell()
    if chunk:
        print(chunk, end="", flush=True)
    with open(off_p, "w") as f:
        f.write(str(new_off))
if os.path.exists(rc_p):
    print(f"\n[REMOTE DONE] ${tag} rc={open(rc_p).read().strip()}", flush=True)
EOF

  while true; do
    local out
    if out="$(exec_file_retry "$poll_py" 60)"; then
      if [ -n "$out" ]; then
        printf "%s\n" "$out"
      fi
      if printf "%s\n" "$out" | grep -q "^\[REMOTE DONE\] ${tag} rc="; then
        local rc
        rc="$(printf "%s\n" "$out" | sed -n "s/^\[REMOTE DONE\] ${tag} rc=\([0-9]*\).*/\1/p" | tail -n 1)"
        if [ "$rc" != "0" ]; then
          echo "[ERROR] Remote task ${tag} exited with rc=${rc}" >&2
          return 1
        fi
        return 0
      fi
    fi
    sleep 20
  done
}

pack_bundle() {
  echo "=== [1/5] Packing lightweight repo + any prior Stage 1 checkpoints ==="
  cd "$ROOT"
  local extras=()
  if [ "${PACK_STAGE1_RESULTS:-1}" = "1" ]; then
    [ -d "results/phase_b_matched_temp" ] && extras+=("results/phase_b_matched_temp")
    [ -d "results/phase_b_order_control" ] && extras+=("results/phase_b_order_control")
  fi
  tar -czf "$SCRATCH/dc_stage1_bundle.tar.gz" \
    configs data src scripts requirements.txt "${extras[@]}"
  ls -lh "$SCRATCH/dc_stage1_bundle.tar.gz"
}

provision_a100_loop() {
  echo "=== [2/5] Checking/Provisioning Colab A100 (session=$SESSION) ==="
  if "$COLAB" sessions </dev/null | grep -q "^\[$SESSION\]"; then
    PROVISIONED=1
    echo "[COLAB] Reusing already-active session '$SESSION'!"
    "$COLAB" usage </dev/null || true
    return 0
  fi

  local attempt=0
  while true; do
    attempt=$((attempt + 1))
    local ts
    ts="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    echo "[$ts] [Attempt #${attempt}] Requesting Colab --gpu A100 --high-mem ..."
    if COLAB_CLI_REQUEST_TIMEOUT=60 COLAB_CLI_ASSIGN_RETRIES=1 "$COLAB" new -s "$SESSION" --gpu A100 --high-mem </dev/null; then
      PROVISIONED=1
      echo "[$ts] [COLAB] Provisioned A100 (--high-mem) on attempt #${attempt}!"
      break
    fi

    echo "[$ts] [Attempt #${attempt}] --high-mem unavailable; trying standard --gpu A100 ..."
    if COLAB_CLI_REQUEST_TIMEOUT=60 COLAB_CLI_ASSIGN_RETRIES=1 "$COLAB" new -s "$SESSION" --gpu A100 </dev/null; then
      PROVISIONED=1
      echo "[$ts] [COLAB] Provisioned A100 on attempt #${attempt}!"
      break
    fi

    if [ "$MAX_ATTEMPTS" -gt 0 ] && [ "$attempt" -ge "$MAX_ATTEMPTS" ]; then
      echo "[$ts] [ERROR] Reached MAX_ATTEMPTS=${MAX_ATTEMPTS} without getting an A100."
      exit 1
    fi

    echo "[$ts] [RETRY] A100 busy; sleeping ${RETRY_SLEEP}s before attempt #$((attempt + 1)) ..."
    sleep "$RETRY_SLEEP"
  done
  "$COLAB" usage </dev/null || true
}

bootstrap_vm() {
  echo "=== [3/5] Uploading bundle & bootstrapping pinned deps + prebuilt flash_attn ==="
  upload_retry "$SCRATCH/dc_stage1_bundle.tar.gz" /content/dc_stage1_bundle.tar.gz

  cat << 'EOF' > "$SCRATCH/colab_stage1_bootstrap.py"
import json
import os
import subprocess
import sys
import tarfile
import urllib.request

os.makedirs("/content/diffusion_collapse", exist_ok=True)
with tarfile.open("/content/dc_stage1_bundle.tar.gz", "r:gz") as tf:
    tf.extractall("/content/diffusion_collapse", filter="data")

# Install uv and create an isolated Python 3.12 + torch 2.6.0 venv so prebuilt flash_attn wheels
# and pinned transformers (4.57.6 / 4.52.4) work without conflicting with Colab's Python 3.13 / torch 2.14.
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "uv"])
venv_dir = "/content/dc_venv"
venv_py = f"{venv_dir}/bin/python"
if not os.path.exists(venv_py):
    subprocess.check_call(["uv", "venv", venv_dir, "--python", "3.12"])

subprocess.check_call([
    "uv", "pip", "install", "--python", venv_py, "-q",
    "--index-url", "https://download.pytorch.org/whl/cu124",
    "torch==2.6.0",
])
subprocess.check_call([
    "uv", "pip", "install", "--python", venv_py, "-q",
    "transformers==4.57.6", "huggingface_hub==0.36.2", "accelerate==1.13.0",
    "einops==0.8.2", "pyyaml==6.0.3", "scipy==1.16.3", "scikit-learn==1.8.0",
    "numpy==2.3.4", "sentencepiece>=0.2.0", "protobuf>=5.29.0", "safetensors>=0.4.5",
])

abi_flag = subprocess.check_output(
    [venv_py, "-c", "import torch; print('TRUE' if torch.compiled_with_cxx11_abi() else 'FALSE')"],
    text=True,
).strip()
other_abi = "FALSE" if abi_flag == "TRUE" else "TRUE"
wheel_candidates = [
    f"https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1%2Bcu12torch2.6cxx11abi{abi_flag}-cp312-cp312-linux_x86_64.whl",
    f"https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1%2Bcu12torch2.6cxx11abi{other_abi}-cp312-cp312-linux_x86_64.whl",
    f"https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/flash_attn-2.8.3.post2%2Bcu12torch2.6cxx11abi{other_abi}-cp312-cp312-linux_x86_64.whl",
]
installed_fa = False
for wheel_url in wheel_candidates:
    print(f"[BOOTSTRAP] Trying prebuilt flash_attn: {wheel_url}", flush=True)
    subprocess.check_call(["uv", "pip", "install", "--python", venv_py, "-q", "--no-deps", "--force-reinstall", wheel_url])
    chk = subprocess.run(
        [venv_py, "-c", "import flash_attn; from flash_attn.ops.triton.layer_norm import rms_norm_fn; print('FA_OK')"],
        capture_output=True, text=True,
    )
    if chk.returncode == 0 and "FA_OK" in chk.stdout:
        installed_fa = True
        print(f"[BOOTSTRAP] flash_attn verified OK: {wheel_url}", flush=True)
        break
    print(f"[BOOTSTRAP] flash_attn check failed for {wheel_url}: {chk.stderr.strip()}", flush=True)
if not installed_fa:
    raise RuntimeError("All prebuilt flash_attn wheel candidates failed ABI/import check.")

# Install pip inside venv too so pin_transformers() can switch between 4.57.6 and 4.52.4 cleanly.
subprocess.check_call(["uv", "pip", "install", "--python", venv_py, "-q", "pip"])

info = subprocess.check_output([
    venv_py, "-c",
    "import torch, transformers; from flash_attn.ops.triton.layer_norm import rms_norm_fn; "
    "print(f'GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB | "
    "torch: {torch.__version__} | transformers: {transformers.__version__} | flash_attn: OK')"
], text=True).strip()
print(f"[BOOTSTRAP] {info}", flush=True)
EOF

  run_detached_remote "bootstrap" "$SCRATCH/colab_stage1_bootstrap.py"
}

download_stage_results() {
  local stg="$1"
  cat << EOF > "$SCRATCH/colab_pack_${stg}.py"
import os, tarfile
out_tar = "/content/stage1_${stg}_results.tar.gz"
base = "/content/diffusion_collapse/results"
with tarfile.open(out_tar, "w:gz") as tf:
    for sub in ("phase_b_matched_temp", "phase_b_order_control", "phase_b_stage1_logs", "phase_b_stage1_diagnostics", "phase_b_order_control_t10", "phase_b_block_open_val"):
        p = os.path.join(base, sub)
        if os.path.exists(p):
            tf.add(p, arcname=sub)
print("Packed:", out_tar, "size MB:", round(os.path.getsize(out_tar) / 1e6, 2), flush=True)
EOF
  exec_file_retry "$SCRATCH/colab_pack_${stg}.py" 180
  download_retry "/content/stage1_${stg}_results.tar.gz" "$SCRATCH/stage1_${stg}_results.tar.gz"
  tar -xzf "$SCRATCH/stage1_${stg}_results.tar.gz" -C "$ROOT/results/"
  echo "=== [SYNCED] Extracted stage '${stg}' results into $ROOT/results/ ==="
}

run_remote_stage() {
  local stg="$1"
  local hf_tok
  hf_tok="$(cat ~/.cache/huggingface/token | tr -d '\r\n')"
  cat << EOF > "$SCRATCH/colab_run_${stg}.py"
import os, subprocess, sys
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
subprocess.check_call([
    "/content/dc_venv/bin/python", "-u", "/content/diffusion_collapse/scripts/run_phase_b_stage1_colab.py",
    "--stage", "${stg}",
])
EOF
  echo "=== [4/5] Running remote stage: ${stg} ==="
  local rc=0
  run_detached_remote "stage_${stg}" "$SCRATCH/colab_run_${stg}.py" "HF_TOKEN=${hf_tok}" || rc=$?
  if [ "$stg" != "smoke" ]; then
    download_stage_results "$stg" || true
  fi
  if [ "$rc" -ne 0 ]; then
    return "$rc"
  fi
}

pack_bundle
provision_a100_loop
bootstrap_vm

for stg in $STAGES; do
  run_remote_stage "$stg"
done

echo "=== [5/5] ALL STAGE 1 STAGES COMPLETED & SYNCED TO $ROOT/results/ ==="
