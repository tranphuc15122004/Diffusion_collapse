#!/usr/bin/env bash
# Persistent Colab A100 auto-retry launcher for Wave 2 (Phase B2: Decoupled Commitment & Transfer).

set -euo pipefail

ROOT="/home/tuantb/diffusion_collapse"
COLAB="/home/tuantb/miniconda3/bin/colab"
SESSION="${COLAB_SESSION:-phase_b2_a100}"
RETRY_SLEEP="${RETRY_SLEEP:-20}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-0}"
STAGES="${STAGES:-b2_a_factorial}"
SCRATCH="/home/tuantb/.gemini/antigravity-cli/brain/e37a5fcf-9cbc-48f8-9cae-57ba29a23dfc/scratch"
mkdir -p "$SCRATCH" "$ROOT/results/phase_b2"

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
  echo "=== [1/5] Packing repo + existing Phase B2 outputs ==="
  cd "$ROOT"
  local extras=()
  [ -d "results/phase_b2" ] && extras+=("results/phase_b2")
  tar -czf "$SCRATCH/dc_phase_b2_bundle.tar.gz" \
    configs data/frozen data/short_answer_suite.jsonl src scripts requirements.txt "${extras[@]}"
  ls -lh "$SCRATCH/dc_phase_b2_bundle.tar.gz"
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
  local need_fa="0"
  if [[ "$STAGES" == *"b2_b_transfer"* ]] || [[ "$STAGES" == *"all"* ]]; then
    need_fa="1"
  fi
  echo "=== [3/5] Uploading bundle & bootstrapping pinned deps (need_flash_attn=${need_fa}) ==="
  upload_retry "$SCRATCH/dc_phase_b2_bundle.tar.gz" /content/dc_phase_b2_bundle.tar.gz

  cat << EOF > "$SCRATCH/colab_phase_b2_bootstrap.py"
import os
import subprocess
import sys
import tarfile

os.makedirs("/content/diffusion_collapse", exist_ok=True)
with tarfile.open("/content/dc_phase_b2_bundle.tar.gz", "r:gz") as tf:
    tf.extractall("/content/diffusion_collapse", filter="data")

venv_dir = "/content/dc_venv"
venv_py = f"{venv_dir}/bin/python"
if not os.path.exists(venv_py):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "uv"])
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
        "numpy==2.3.4", "sentencepiece>=0.2.0", "protobuf>=5.29.0", "safetensors>=0.4.5", "pip",
    ])

if "${need_fa}" == "1":
    chk = subprocess.run([venv_py, "-c", "import flash_attn"], capture_output=True)
    if chk.returncode != 0:
        abi_flag = subprocess.check_output(
            [venv_py, "-c", "import torch; print('TRUE' if torch.compiled_with_cxx11_abi() else 'FALSE')"],
            text=True,
        ).strip()
        other_abi = "FALSE" if abi_flag == "TRUE" else "TRUE"
        for wheel_url in [
            f"https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1%2Bcu12torch2.6cxx11abi{abi_flag}-cp312-cp312-linux_x86_64.whl",
            f"https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1%2Bcu12torch2.6cxx11abi{other_abi}-cp312-cp312-linux_x86_64.whl",
        ]:
            try:
                subprocess.check_call(["uv", "pip", "install", "--python", venv_py, "-q", "--no-deps", "--force-reinstall", wheel_url])
                if subprocess.run([venv_py, "-c", "import flash_attn; from flash_attn.ops.triton.layer_norm import rms_norm_fn"], capture_output=True).returncode == 0:
                    print(f"[BOOTSTRAP] flash_attn verified: {wheel_url}", flush=True)
                    break
            except Exception as exc:
                print(f"[BOOTSTRAP] wheel skipped ({exc})", flush=True)

info = subprocess.check_output([
    venv_py, "-c",
    "import torch, transformers; "
    "print(f'GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB | "
    "torch: {torch.__version__} | transformers: {transformers.__version__}')"
], text=True).strip()
print(f"[BOOTSTRAP] {info}", flush=True)
EOF

  run_detached_remote "b2_bootstrap" "$SCRATCH/colab_phase_b2_bootstrap.py"
}

download_stage_results() {
  local stg="$1"
  cat << EOF > "$SCRATCH/colab_b2_pack_${stg}.py"
import os, tarfile
out_tar = "/content/phase_b2_${stg}_results.tar.gz"
base = "/content/diffusion_collapse/results"
with tarfile.open(out_tar, "w:gz") as tf:
    p = os.path.join(base, "phase_b2")
    if os.path.exists(p):
        tf.add(p, arcname="phase_b2")
print("Packed:", out_tar, "size MB:", round(os.path.getsize(out_tar) / 1e6, 2), flush=True)
EOF
  exec_file_retry "$SCRATCH/colab_b2_pack_${stg}.py" 180
  download_retry "/content/phase_b2_${stg}_results.tar.gz" "$SCRATCH/phase_b2_${stg}_results.tar.gz"
  tar -xzf "$SCRATCH/phase_b2_${stg}_results.tar.gz" -C "$ROOT/results/"
  echo "=== [SYNCED] Extracted Phase B2 '${stg}' results into $ROOT/results/ ==="
}

run_remote_stage() {
  local stg="$1"
  local hf_tok=""
  if [ -f "$HOME/.cache/huggingface/token" ]; then
    hf_tok="$(cat "$HOME/.cache/huggingface/token" | tr -d '\r\n')"
  fi
  cat << EOF > "$SCRATCH/colab_b2_run_${stg}.py"
import os, subprocess
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
subprocess.check_call([
    "/content/dc_venv/bin/python", "-u", "/content/diffusion_collapse/scripts/run_phase_b2_colab.py",
    "--stage", "${stg}",
])
EOF
  echo "=== [4/5] Running remote Phase B2 stage: ${stg} ==="
  local rc=0
  if [ -n "$hf_tok" ]; then
    run_detached_remote "b2_${stg}" "$SCRATCH/colab_b2_run_${stg}.py" "HF_TOKEN=${hf_tok}" || rc=$?
  else
    run_detached_remote "b2_${stg}" "$SCRATCH/colab_b2_run_${stg}.py" || rc=$?
  fi
  download_stage_results "$stg" || true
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

echo "=== [5/5] ALL PHASE B2 STAGES COMPLETED & SYNCED TO $ROOT/results/phase_b2/ ==="
