"""copies Dream and BGE-M3 into the server's memory disk (nothing on the full disk is touched); usage: python get_models.py dream|bge"""
import sys, time
from huggingface_hub import snapshot_download as get
t = time.time(); C = '/dev/shm/dc_night_hf'
if sys.argv[1] == 'dream':
    p = get('Dream-org/Dream-v0-Instruct-7B', revision='05334cb9faaf763692dcf9d8737c642be2b2a6ae', cache_dir=C, max_workers=8)
else:
    p = get('BAAI/bge-m3', cache_dir=C, allow_patterns=['config.json', 'model.safetensors', 'pytorch_model.bin', 'tokenizer*', 'sentencepiece*', 'special_tokens*'], max_workers=4)
print('GOT', sys.argv[1], p, round(time.time() - t), 's', flush=True)
