# Set up HuggingFace cache BEFORE any HF imports
import sys

if "--config" in sys.argv:
    _config_idx = sys.argv.index("--config")
    if _config_idx + 1 < len(sys.argv):
        from common.config.hf_cache import setup_hf_cache_from_config

        setup_hf_cache_from_config(sys.argv[_config_idx + 1])

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import evaluate as hf_evaluate
import numpy as np
import torch
import torch.distributed as dist
from accelerate import Accelerator
from torch.utils.data import DataLoader
from torch.utils.data import DistributedSampler
from tqdm import tqdm
from transformers import AutoModel
from transformers import AutoTokenizer
from trl import TrlParser

from common.config.diffu_grpo_config import DiffuGRPOConfig
from common.generation.generation import generate_unified
from data.loaders.gsm8k import GSM8KDataset
from data.loaders.humaneval import HumanEvalDataset
from data.loaders.math500 import MATH500Dataset
from data.loaders.mbpp import MBPPDataset
from data.sanitize import sanitize_humaneval
from data.sanitize import sanitize_mbpp

os.environ["HF_ALLOW_CODE_EVAL"] = "1"

DATASET_MAP = {
    "gsm8k": GSM8KDataset,
    "math": MATH500Dataset,
    "humaneval": HumanEvalDataset,
    "mbpp": MBPPDataset,
}

# Mask-token id per model family (used to identify still-masked positions).
MASK_TOKENS_MAP = {"LLaDA": 126336, "Dream": 151666}

# Few-shot settings following the Fast-dLLM convention.
FEW_SHOT_DEFAULTS = {
    "gsm8k": 0,
    "math": 0,
    "humaneval": 0,
    "mbpp": 1,
}

_CPU_GATHER_GROUP = None


def gather_object_cpu(obj: list) -> list:
    """Flat all-gather of a Python list across ranks via a gloo (CPU) subgroup.

    Drop-in replacement for ``accelerate.utils.gather_object``: returns the
    concatenation of every rank's list in rank order. The pickled payload is
    routed over gloo/CPU instead of NCCL/GPU, which avoids GPU OOM when the
    per-rank payload is large (e.g. MBPP, where the 3-shot prompts plus full
    test split push the NCCL collective buffer past free VRAM).
    """
    global _CPU_GATHER_GROUP
    if not (dist.is_available() and dist.is_initialized()):
        return list(obj)
    world_size = dist.get_world_size()
    if world_size <= 1:
        return list(obj)
    if _CPU_GATHER_GROUP is None:
        _CPU_GATHER_GROUP = dist.new_group(backend="gloo")
    output: list = [None] * world_size
    dist.all_gather_object(output, obj, group=_CPU_GATHER_GROUP)
    return [x for y in output for x in y]


def init_seed(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def evaluate(
    model,
    tokenizer,
    dataloader,
    dataset_name,
    accelerator=None,
    gen_length=128,
    temperature=0.0,
    steps=64,
    block_length=32,
    remasking="low_confidence",
    thres=0.7,
    mask_id=126336,
    model_type=None,
    temperature_pos=1.0,
):
    model.eval()
    total_processed = torch.tensor(0, device=model.device)
    wall_times = []
    all_generations = []
    device = model.device

    is_code_dataset = dataset_name in ["humaneval", "mbpp"]

    with torch.no_grad():
        for batch in tqdm(
            dataloader,
            disable=(not accelerator.is_main_process if accelerator else False),
        ):
            start_time = time.time()
            input_ids = batch["input_ids"].to(device)
            attn_masks = batch["attention_mask"].bool().to(device)
            prompts = batch["prompts"]

            if is_code_dataset:
                if dataset_name == "humaneval":
                    raw_prompts = batch["raw_prompts"]
                    task_ids = batch["task_ids"]
                    test_cases = batch["test_cases"]
                    entry_points = batch["entry_points"]
                elif dataset_name == "mbpp":
                    raw_prompts = batch["texts"]
                    task_ids = batch["task_ids"]
                    test_cases = batch["test_cases"]
                    entry_points = [None] * len(task_ids)
            else:
                gt_answers = batch["answers"]
                questions = batch["questions"]

            if remasking in ("fast_dllm", "TCT"):
                result = generate_unified(
                    model=model,
                    prompt=input_ids,
                    remasking=remasking,
                    thres=thres,
                    gen_length=gen_length,
                    block_length=block_length,
                    temperature=temperature,
                    mask_id=mask_id,
                    model_type=model_type,
                    attention_mask=attn_masks,
                    temperature_pos=temperature_pos,
                )
            elif remasking == "AR":
                result = generate_unified(
                    model=model,
                    prompt=input_ids,
                    remasking=remasking,
                    gen_length=gen_length,
                    temperature=temperature,
                    mask_id=mask_id,
                    model_type=model_type,
                    attention_mask=attn_masks,
                )
            else:  # low_confidence, random, TLC
                result = generate_unified(
                    model=model,
                    prompt=input_ids,
                    remasking=remasking,
                    steps=steps,
                    gen_length=gen_length,
                    block_length=block_length,
                    temperature=temperature,
                    mask_id=mask_id,
                    model_type=model_type,
                    attention_mask=attn_masks,
                    temperature_pos=temperature_pos,
                )
            out, steps_taken = result.sequences, result.steps_taken
            steps_taken = steps_taken.tolist()

            raw_token_ids = out[:, -gen_length:]
            if model_type == "Dream":
                # Dream's _convert_id_to_token returns None for any ID not in its BPE
                # decoder dict (mask token and potentially other special tokens), which
                # crashes batch_decode. Replace all such IDs with pad_token_id.
                unique_ids = raw_token_ids.unique().tolist()
                none_ids = [
                    uid
                    for uid, tok in zip(
                        unique_ids, tokenizer.convert_ids_to_tokens(unique_ids)
                    )
                    if tok is None
                ]
                for none_id in none_ids:
                    raw_token_ids = raw_token_ids.masked_fill(
                        raw_token_ids == none_id, tokenizer.pad_token_id
                    )
            generated_texts = tokenizer.batch_decode(
                raw_token_ids, skip_special_tokens=True
            )

            batch_wall_time = time.time() - start_time
            wall_time_per_sample = batch_wall_time / len(generated_texts)

            if is_code_dataset:
                sanitized_completions = []
                for j, gen_text in enumerate(generated_texts):
                    if dataset_name == "humaneval":
                        try:
                            full_completion = raw_prompts[j] + gen_text
                            sanitized = sanitize_humaneval(
                                full_completion, entry_points[j]
                            )
                            sanitized_completions.append(sanitized)
                        except Exception as e:
                            print(
                                f"Warning: Failed to sanitize HumanEval completion for {task_ids[j]}: {e}"
                            )
                            # for HumanEval, fall back to just doing prompt + generation
                            sanitized_completions.append(raw_prompts[j] + gen_text)
                    elif dataset_name == "mbpp":
                        try:
                            sanitized = sanitize_mbpp(gen_text)
                            sanitized_completions.append(sanitized)
                        except Exception as e:
                            print(
                                f"Warning: Failed to sanitize MBPP completion for {task_ids[j]}: {e}"
                            )
                            # for MBPP, fall back to just doing the generation
                            sanitized_completions.append(gen_text)

                example_result = [
                    {
                        "task_id": task_ids[j],
                        "prompt": raw_prompts[j],
                        "prompt_input": prompts[j],
                        "generation_raw": generated_texts[j],
                        "generation_sanitized": sanitized_completions[j],
                        "raw_token_ids": raw_token_ids[j].tolist(),
                        "test_cases": test_cases[j],
                        "entry_point": entry_points[j],
                        "steps": steps_taken[j].item()
                        if hasattr(steps_taken[j], "item")
                        else steps_taken[j],
                        "wall_time": wall_time_per_sample,
                    }
                    for j in range(len(task_ids))
                ]

            else:
                # Non-code datasets (GSM8K, MATH)
                example_result = [
                    {
                        "question": questions[j],
                        "prompt_input": prompts[j],
                        "generations": generated_texts[j],
                        "raw_token_ids": raw_token_ids[j].tolist(),
                        "ground_truth": gt_answers[j].item()
                        if hasattr(gt_answers[j], "item")
                        else gt_answers[j],
                        "steps": steps_taken[j].item()
                        if hasattr(steps_taken[j], "item")
                        else steps_taken[j],
                        "wall_time": wall_time_per_sample,
                    }
                    for j in range(len(gt_answers))
                ]
            all_generations.extend(example_result)
            total_processed += len(generated_texts)
            wall_times.append(batch_wall_time)

            # Print one random example per batch on the main process.
            if accelerator and accelerator.is_main_process:
                idx = random.randint(0, len(prompts) - 1)
                if is_code_dataset:
                    if dataset_name == "humaneval":
                        print(f"Task ID: {task_ids[idx]}")
                        print("-" * 50)
                        print("Generation (sanitized):")
                        print(sanitized_completions[idx])
                        print("-" * 50)
                    elif dataset_name == "mbpp":
                        print(f"Task: {raw_prompts[idx]}")
                        print("-" * 50)
                        print("Generation (sanitized):")
                        print(sanitized_completions[idx])
                        print("-" * 50)
                else:
                    print(f"Question: {questions[idx]}")
                    print("-" * 50)
                    print("Generation:")
                    print(generated_texts[idx])
                    print("-" * 50)
                    print(f"Ground truth: {gt_answers[idx]}")

    avg_wall_time = sum(wall_times) / len(wall_times)
    metrics = {
        "wall_time": avg_wall_time,
        "generations": all_generations,
        "total_processed": total_processed.item(),
    }
    return metrics


def evaluate_code(generations, dataset_name, k_values=None):
    """Evaluate code generations using HuggingFace's code_eval metric.

    :param generations: List of generation dicts from evaluate()
    :param dataset_name: Name of the dataset ("humaneval" or "mbpp")
    :param k_values: List of k for Pass@k. Defaults to [1].
    :return: Dictionary with pass@k results
    """
    try:
        print(f"\n=== Running code evaluation for {dataset_name} ===")
        code_eval = hf_evaluate.load("code_eval")

        # Group records by task_id to support 1 or many candidates per task.
        # Preserves insertion order so per-record attribution stays stable.
        by_task: dict[object, list[str]] = {}
        refs_by_task: dict[object, object] = {}
        rec_indices_by_task: dict[object, list[int]] = {}
        for rec_idx, gen in enumerate(generations):
            tid = gen["task_id"]
            by_task.setdefault(tid, []).append(gen["generation_sanitized"])
            rec_indices_by_task.setdefault(tid, []).append(rec_idx)
            refs_by_task[tid] = gen["test_cases"]

        task_ids_sorted = list(by_task.keys())
        predictions = [by_task[tid] for tid in task_ids_sorted]
        references = [refs_by_task[tid] for tid in task_ids_sorted]

        n_per_task = min(len(p) for p in predictions)
        if k_values is None:
            k_values = [1]
        k_eff = [k for k in k_values if k <= n_per_task] or [1]

        print(
            f"Evaluating {sum(len(p) for p in predictions)} samples across "
            f"{len(predictions)} tasks (min {n_per_task} cand/task); k={k_eff}"
        )

        pass_at_k, results = code_eval.compute(
            references=references,
            predictions=predictions,
            k=k_eff,
            num_workers=16,
        )

        print("Code evaluation results:")
        for k_name, k_val in pass_at_k.items():
            print(f"  {k_name}: {k_val:.4f}")

        # Per-record attribution: code_eval returns task index (0..N-1).
        for task_int_idx, task_results in results.items():
            tid = task_ids_sorted[task_int_idx]
            rec_indices = rec_indices_by_task[tid]
            for completion_id, result_dict in task_results:
                rec_idx = rec_indices[completion_id]
                generations[rec_idx]["passed"] = bool(result_dict["passed"])
                if n_per_task == 1:
                    # Legacy field, only meaningful in the 1-cand-per-task case
                    generations[rec_idx]["pass@1"] = (
                        1.0 if result_dict["passed"] else 0.0
                    )

        return pass_at_k

    except Exception as e:
        print(f"Error during code evaluation: {e}")
        import traceback

        traceback.print_exc()
        return None


def get_local_path_and_save_results(
    results: dict,
    args: argparse.Namespace,
    model_name: str,
) -> Path | None:
    file_path = None
    if not args.dont_save:
        filename_parts = [
            args.dataset,
            model_name,
            args.gen_length,
            args.diffusion_steps,
            args.block_length,
            args.remasking,
            0,  # for legacy reasons we include the rank of the process
            "generations",
        ]
        file_path = Path(args.output_dir) / (
            "_".join(map(str, filename_parts)) + ".json"
        )
        os.makedirs(args.output_dir, exist_ok=True)
        with open(file_path, "w") as f:
            json.dump(results, f, indent=2, sort_keys=False)
        print(f"Saved results locally to {file_path}")
    return file_path


class CustomDistributedSampler(DistributedSampler):
    """
    From torch docs:
    drop_last (bool, optional): if ``True``, then the sampler will drop the
            tail of the data to make it evenly divisible across the number of
            replicas. If ``False``, the sampler will add extra indices to make
            the data evenly divisible across the replicas

    We want drop_last = False, but don't want to have extra padding indices. Hence using a custom sampler.
    """

    def __init__(
        self,
        dataset,
        num_replicas=None,
        rank=None,
        shuffle=True,
        seed=0,
        drop_last=False,
    ) -> None:
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = dist.get_rank()
        if rank >= num_replicas or rank < 0:
            raise ValueError(
                f"Invalid rank {rank}, rank should be in the interval [0, {num_replicas - 1}]"
            )

        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.drop_last = drop_last

        if self.drop_last and len(self.dataset) % self.num_replicas != 0:
            self.num_samples = math.ceil(
                (len(self.dataset) - self.num_replicas) / self.num_replicas
            )
            self.total_size = self.num_samples * self.num_replicas
        else:
            # If we don't drop the last batch, we need to calculate the number of samples per rank.
            self.total_size = len(self.dataset)
            self.num_samples = len(self.dataset) // self.num_replicas + int(
                rank < (self.total_size % self.num_replicas)
            )

        self.shuffle = shuffle
        self.seed = seed


if __name__ == "__main__":
    # This script saves only model generations. Metrics are computed afterwards
    # by eval/aggregate_results.py (and HumanEval/MBPP pass@1 inline below).

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=str, required=True, help="Path to experiment config file"
    )
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument(
        "--few_shot",
        type=int,
        default=-1,
        help="Number of few-shot examples (-1 = dataset-specific default)",
    )
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["gsm8k", "math", "humaneval", "mbpp"],
        default="gsm8k",
    )
    parser.add_argument("--suffix", type=str, default="")
    parser.add_argument("--gen_length", type=int, default=None)
    parser.add_argument("--block_length", type=int, default=None)
    parser.add_argument(
        "--diffusion_steps",
        type=int,
        default=0,
        help="Number of denoising steps for low_confidence/random (and optionally TLC)",
    )
    parser.add_argument("--add_reasoning", action="store_true")
    parser.add_argument("--dont_save", action="store_true")
    parser.add_argument("--output_dir", type=str, default="results/")
    parser.add_argument(
        "--remasking",
        type=str,
        required=True,
        choices=["AR", "low_confidence", "random", "TLC", "fast_dllm", "TCT"],
        help="Sampling strategy (see common/generation/generation.py)",
    )
    parser.add_argument(
        "--thres",
        type=float,
        default=0.7,
        help="Confidence threshold for fast_dllm/TCT",
    )
    parser.add_argument("--n_test", type=int, default=None)
    parser.add_argument(
        "--seeds",
        type=str,
        default="42",
        help="Comma-separated seeds. The model is loaded once and each seed is "
        "evaluated in turn (one result dir per seed), which is how pass@k is run.",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Label used in the per-seed output dir name "
        "(checkpoint-<run_name>_seed_<seed>_...). Defaults to the output_dir basename.",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--temperature_pos",
        type=float,
        default=1.0,
        help="Position-sampling temperature for TLC and TCT",
    )
    args = parser.parse_args()

    seeds = [int(s) for s in str(args.seeds).split(",") if s != ""]
    run_name = args.run_name or os.path.basename(os.path.normpath(args.output_dir))

    # Load defaults from the experiment config (unless overridden on the CLI).
    trl_parser = TrlParser((DiffuGRPOConfig,))
    (grpo_config,) = trl_parser.parse_args_and_config(
        args=["--config", args.config], fail_with_unknown_args=False
    )
    args.grpo_config = grpo_config
    if args.block_length is None:
        args.block_length = grpo_config.block_length
    if args.gen_length is None:
        args.gen_length = grpo_config.max_completion_length
    if args.model_path is None:
        args.model_path = grpo_config.model_path

    if args.remasking in ("fast_dllm", "TCT"):
        assert args.thres is not None, "thres must be provided for fast_dllm/TCT"
    if args.remasking in ("low_confidence", "random"):
        assert args.diffusion_steps > 0, (
            "diffusion_steps must be > 0 for low_confidence/random"
        )

    # NOTE: the accelerator must be set up after parsing the config.
    accelerator = Accelerator()

    # Set few_shot to the dataset-specific default if -1 was passed.
    if args.few_shot == -1:
        args.few_shot = FEW_SHOT_DEFAULTS[args.dataset]
        if accelerator.is_main_process:
            print(
                f"Using dataset-specific few-shot setting for {args.dataset}: {args.few_shot}"
            )

    # Compute model name for the output filename.
    model_name = args.model_path.rstrip("/").split("/")[-1]
    if args.few_shot > 0:
        model_name = model_name + f"_fs{args.few_shot}"
    if len(args.suffix) > 0:
        model_name = model_name + f"_{args.suffix}"

    # Load the base model + tokenizer ONCE; they are reused for every seed (the
    # weights don't depend on the seed, only the per-step sampling RNG does).
    # LLaDA / Dream load their own modeling code from the HF hub via trust_remote_code.
    model = AutoModel.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    if "LLaDA" in args.model_path:
        mask_id = MASK_TOKENS_MAP["LLaDA"]
        _model_type = "LLaDA"
    elif "Dream" in args.model_path:
        mask_id = MASK_TOKENS_MAP["Dream"]
        _model_type = "Dream"
    else:
        raise ValueError(
            f"Model path {args.model_path} not supported (expected LLaDA or Dream)"
        )

    # Build the dataset ONCE. Seed the (optional) subsampling deterministically so
    # every seed evaluates the same examples — required for a well-defined pass@k.
    num_evals = {
        "gsm8k": 300,
        "math": -1,
        "humaneval": -1,
        "mbpp": -1,
    }
    init_seed(seeds[0])
    dataset_kwargs = {
        "tokenizer": tokenizer,
        "subsample": num_evals[args.dataset],
        "num_examples": args.few_shot,
    }
    if args.dataset in ["gsm8k", "math"]:
        dataset_kwargs["add_reasoning"] = True
    dataset = DATASET_MAP[args.dataset](**dataset_kwargs)

    # take only first args.n_test examples
    collate_fn = dataset.collate_fn
    if args.n_test is not None and len(dataset) > args.n_test:
        dataset = torch.utils.data.Subset(dataset, range(args.n_test))

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=CustomDistributedSampler(dataset, shuffle=False),
        collate_fn=collate_fn,
    )

    # For inference we only need the model on the right device — no DDP wrapping,
    # which would wastefully allocate gradient communication buffers (~model-size extra VRAM).
    # Data parallelism is handled manually via CustomDistributedSampler.
    device = accelerator.device
    model = model.to(device)

    run_parent = args.output_dir

    for seed in seeds:
        # Re-seed immediately before each pass so a seed's result is independent of
        # the seeds run before it (identical to a fresh per-seed process).
        init_seed(seed)
        if accelerator.is_main_process:
            print(f"\n===== seed {seed} | {args.remasking} | {args.dataset} =====")

        results = evaluate(
            model,
            tokenizer,
            dataloader,
            dataset_name=args.dataset,
            accelerator=accelerator,
            gen_length=args.gen_length,
            temperature=args.temperature,
            block_length=args.block_length,
            steps=args.diffusion_steps,
            remasking=args.remasking,
            thres=args.thres,
            mask_id=mask_id,
            model_type=_model_type,
            temperature_pos=args.temperature_pos,
        )

        if accelerator.num_processes > 1:
            # Gather via a gloo/CPU subgroup; NCCL all_gather_object would allocate
            # a GPU buffer the size of the pickled payload and OOM on large datasets.
            # All ranks must reach this collective every iteration.
            all_gpu_generations = gather_object_cpu(results["generations"])
            if accelerator.is_main_process:
                results["generations"] = all_gpu_generations

        if not accelerator.is_main_process:
            continue

        if args.dataset in {"humaneval", "mbpp"}:
            results["code_eval_results"] = evaluate_code(
                results["generations"], args.dataset
            )
        # embed metrics for backwards compatibility
        results["metrics"] = {
            k: results.pop(k) for k in ("wall_time", "total_processed")
        }
        results.update(
            {
                "model_path": args.model_path,
                "gen_length": args.gen_length,
                "diffusion_steps": args.diffusion_steps,
                "block_length": args.block_length,
                "remasking": args.remasking,
                "thres": args.thres,
                "n_test": args.n_test,
                "seed": seed,
            }
        )

        # Per-seed output dir, named so aggregate_results.py can parse it
        # (checkpoint-<run_name>_seed_<seed>_temp_policy_<t>_temp_dllm_<t>).
        t = args.temperature
        args.output_dir = os.path.join(
            run_parent,
            f"checkpoint-{run_name}_seed_{seed}_temp_policy_{t}_temp_dllm_{t}",
        )
        get_local_path_and_save_results(results, args, model_name)

        actual = len(results["generations"])
        expected = len(dataset) if hasattr(dataset, "__len__") else None
        if hasattr(dataset, "dataset"):  # Subset wrapper
            expected = len(dataset.dataset) if args.n_test is None else args.n_test
        elif args.n_test is not None:
            expected = args.n_test
        elif args.dataset in num_evals and num_evals[args.dataset] != -1:
            expected = num_evals[args.dataset]
        print(
            f"seed {seed}: saved {actual}"
            + (f"/{expected}" if expected else "")
            + f" examples ({args.dataset}, bs={args.batch_size}, procs={accelerator.num_processes})"
        )

    accelerator.end_training()
    accelerator.free_memory()
