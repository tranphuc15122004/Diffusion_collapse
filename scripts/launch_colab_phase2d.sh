#!/usr/bin/env bash
# Single-session Colab A100 auto-retry launcher for Stage II-D (TLC/EGI baselines + Block Diffusion transfer).
# Requests Standard A100 (40GB, 9.59 CU/hr) FIRST to preserve >=101 CU for Phase C.

set -euo pipefail

ROOT="/home/tuantb/diffusion_collapse"
COLAB="/home/tuantb/miniconda3/bin/colab"
SESSION="${COLAB_SESSION:-stage2_phase2d_a100}"
RETRY_SLEEP="${RETRY_SLEEP:-15}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-0}"
STAGES="${STAGES:-dream_block llada_block llada2_block sdar_block}"
POLL_SEC="${POLL_SEC:-45}"
SCRATCH="/home/tuantb/.gemini/antigravity-cli/brain/6ca83d75-582a-487d-88bb-fd25a67bf603/scratch"
mkdir -p "$SCRATCH" "$ROOT/results/stage2_phase2d"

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
for p in ("$log_remote", "$rc_remote", "/content/dc_${tag}.off"):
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
    sleep "$POLL_SEC"
  done
}

pack_bundle() {
  echo "=== [1/5] Packing repo + existing Stage II-D outputs ==="
  cd "$ROOT"
  local extras=()
  [ -d "results/stage2_phase2d" ] && extras+=("results/stage2_phase2d")
  tar -czf "$SCRATCH/dc_phase2d_bundle.tar.gz" \
    configs data/frozen data/short_answer_suite.jsonl src scripts requirements.txt "${extras[@]}"
  ls -lh "$SCRATCH/dc_phase2d_bundle.tar.gz"
}

provision_a100_loop() {
  echo "=== [2/5] Checking/Provisioning Colab Standard A100 FIRST (session=$SESSION) ==="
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
    echo "[$ts] [Attempt #${attempt}] Requesting Standard Colab --gpu A100 (9.59 CU/hr) ..."
    if COLAB_CLI_REQUEST_TIMEOUT=60 COLAB_CLI_ASSIGN_RETRIES=1 "$COLAB" new -s "$SESSION" --gpu A100 </dev/null; then
      PROVISIONED=1
      echo "[$ts] [COLAB] Provisioned Standard A100 on attempt #${attempt}!"
      break
    fi

    echo "[$ts] [Attempt #${attempt}] Standard A100 busy; waiting ${RETRY_SLEEP}s before fallback/retry ..."
    if [ $((attempt % 3)) -eq 0 ]; then
      echo "[$ts] [Attempt #${attempt}] Trying fallback --gpu A100 --high-mem ..."
      if COLAB_CLI_REQUEST_TIMEOUT=60 COLAB_CLI_ASSIGN_RETRIES=1 "$COLAB" new -s "$SESSION" --gpu A100 --high-mem </dev/null; then
        PROVISIONED=1
        echo "[$ts] [COLAB] Provisioned A100 (--high-mem fallback) on attempt #${attempt}!"
        break
      fi
    fi

    if [ "$MAX_ATTEMPTS" -gt 0 ] && [ "$attempt" -ge "$MAX_ATTEMPTS" ]; then
      echo "[$ts] [ERROR] Reached MAX_ATTEMPTS=${MAX_ATTEMPTS} without getting an A100."
      exit 1
    fi

    sleep "$RETRY_SLEEP"
  done
  "$COLAB" usage </dev/null || true
}

bootstrap_vm() {
  echo "=== [3/5] Uploading bundle & bootstrapping pinned deps ==="
  upload_retry "$SCRATCH/dc_phase2d_bundle.tar.gz" /content/dc_phase2d_bundle.tar.gz

  cat << EOF > "$SCRATCH/colab_p2d_bootstrap.py"
import os
import subprocess
import sys
import tarfile

os.makedirs("/content/diffusion_collapse", exist_ok=True)
with tarfile.open("/content/dc_phase2d_bundle.tar.gz", "r:gz") as tf:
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

chk_fa = subprocess.run(
    [venv_py, "-c", "import flash_attn; from flash_attn.ops.triton.layer_norm import rms_norm_fn; print('FA_OK')"],
    capture_output=True, text=True,
)
if chk_fa.returncode != 0 or "FA_OK" not in chk_fa.stdout:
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

info = subprocess.check_output([
    venv_py, "-c",
    "import torch, transformers; from flash_attn.ops.triton.layer_norm import rms_norm_fn; "
    "print(f'GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB | "
    "torch: {torch.__version__} | transformers: {transformers.__version__} | flash_attn: OK')"
], text=True).strip()
print(f"[BOOTSTRAP] {info}", flush=True)
EOF

  run_detached_remote "p2d_bootstrap" "$SCRATCH/colab_p2d_bootstrap.py"
}

download_stage_results() {
  local stg="$1"
  cat << EOF > "$SCRATCH/colab_p2d_pack_${stg}.py"
import os, tarfile
out_tar = "/content/phase2d_${stg}_results.tar.gz"
base = "/content/diffusion_collapse/results"
with tarfile.open(out_tar, "w:gz") as tf:
    p = os.path.join(base, "stage2_phase2d")
    if os.path.exists(p):
        tf.add(p, arcname="stage2_phase2d")
print("Packed:", out_tar, "size MB:", round(os.path.getsize(out_tar) / 1e6, 2), flush=True)
EOF
  exec_file_retry "$SCRATCH/colab_p2d_pack_${stg}.py" 180
  download_retry "/content/phase2d_${stg}_results.tar.gz" "$SCRATCH/phase2d_${stg}_results.tar.gz"
  tar -xzf "$SCRATCH/phase2d_${stg}_results.tar.gz" -C "$ROOT/results/"
  echo "=== [SYNCED] Extracted Stage II-D '${stg}' results into $ROOT/results/ ==="
}

run_remote_stage() {
  local stg="$1"
  local hf_tok=""
  if [ -f "$HOME/.cache/huggingface/token" ]; then
    hf_tok="$(cat "$HOME/.cache/huggingface/token" | tr -d '\r\n')"
  fi
  cat << EOF > "$SCRATCH/colab_p2d_run_${stg}.py"
import os, subprocess
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
subprocess.check_call([
    "/content/dc_venv/bin/python", "-u", "/content/diffusion_collapse/scripts/run_phase2d_colab.py",
    "--stage", "${stg}",
])
EOF
  echo "=== [4/5] Running remote Stage II-D stage: ${stg} ==="
  local rc=0
  if [ -n "$hf_tok" ]; then
    run_detached_remote "p2d_${stg}" "$SCRATCH/colab_p2d_run_${stg}.py" "HF_TOKEN=${hf_tok}" || rc=$?
  else
    run_detached_remote "p2d_${stg}" "$SCRATCH/colab_p2d_run_${stg}.py" || rc=$?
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

echo "=== [5/5] ALL STAGE II-D STAGES COMPLETED & SYNCED TO $ROOT/results/stage2_phase2d/ ==="
