# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass
from dataclasses import field
from typing import Optional

import torch
from trl.trainer.grpo_config import GRPOConfig


@dataclass
class DiffuGRPOConfig(GRPOConfig):
    r"""
    Configuration class for the [`GRPOTrainer`].

    Only the parameters specific to GRPO training are listed here. For details on other parameters, refer to the
    [`~transformers.TrainingArguments`] documentation.

    Using [`~transformers.HfArgumentParser`] we can turn this class into
    [argparse](https://docs.python.org/3/library/argparse#module-argparse) arguments that can be specified on the
    command line.

    Parameters:
        > Parameters that control the data preprocessing

        max_prompt_length (`int` or `None`, *optional*, defaults to `256`):
            Maximum length of the prompt. If the prompt is longer than this value, it will be truncated left.
        num_generations (`int` or `None`, *optional*, defaults to `8`):
            Number of generations per prompt to sample. The global batch size (num_processes * per_device_batch_size)
            must be divisible by this value.
        max_completion_length (`int` or `None`, *optional*, defaults to `256`):
            Maximum length of the generated completion.

        > Parameters that control generation

        # Diffusion-specific generation parameters are defined below (block_length, remasking, etc.)
        # Standard HuggingFace generation parameters (temperature, top_p, top_k, etc.) are not used
        # for diffusion generation.

        > Parameters that control the training

        learning_rate (`float`, *optional*, defaults to `1e-6`):
            Initial learning rate for [`AdamW`] optimizer. The default value replaces that of
            [`~transformers.TrainingArguments`].
        beta (`float`, *optional*, defaults to `0.04`):
            KL coefficient. If `0.0`, the reference model is not loaded, reducing memory usage and improving training
            speed, but may be numerically unstable for long training runs.
        num_iterations (`int`, *optional*, defaults to `1`):
            Number of iterations per batch (denoted as μ in the algorithm).
        epsilon (`float`, *optional*, defaults to `0.2`):
            Epsilon value for clipping.
        reward_weights (`list[float]` or `None`, *optional*, defaults to `None`):
            Weights for each reward function. Must match the number of reward functions. If `None`, all rewards are
            weighted equally with weight `1.0`.

        > Parameters that control the logging

        log_completions (`bool`, *optional*, defaults to `False`):
            Whether to log a sample of (prompt, completion) pairs every `logging_steps` steps. If `rich` is
            installed, it prints the sample. If `wandb` logging is enabled, it logs it to `wandb`.
    """

    def __post_init__(self):
        super().__post_init__()
        if self.loglikelihood_dtype is not None:
            assert isinstance(self.loglikelihood_dtype, str)
            if self.loglikelihood_dtype.lower() in {"none", "null"}:
                # should be handled by super already but let's manually catch it just in case it slipped by
                self.loglikelihood_dtype = None
            else:
                try:
                    self.loglikelihood_dtype = getattr(torch, self.loglikelihood_dtype)
                    if not self.loglikelihood_dtype.is_floating_point:
                        raise AttributeError()
                except AttributeError:
                    raise TypeError(
                        f"loglikelihood_dtype = {self.loglikelihood_dtype} is not a valid floating-point torch dtype"
                    )

    # Parameters that control the data preprocessing
    max_prompt_length: Optional[int] = field(
        default=256,
        metadata={
            "help": "Maximum length of the prompt. If the prompt is longer than this value, it will be truncated left."
        },
    )
    model_path: Optional[str] = field(
        default="",
        metadata={"help": "Path to the base diffusion model."},
    )
    hf_cache_dir: Optional[str] = field(
        default=None,
        metadata={
            "help": "Directory for HuggingFace cache (models, datasets, hub). "
            "If set, overrides HF_HOME, HF_HUB_CACHE, and HF_DATASETS_CACHE environment variables."
        },
    )

    # Diffusion-specific parameters

    generation_batch_size: Optional[int] = field(
        default=None,
        metadata={
            "help": "Batch size for generation. If `None`, defaults to effective training batch size."
        },
    )

    block_length: Optional[int] = field(
        default=64,
        metadata={"help": "diffusion block length"},
    )
    temperature: float = field(
        default=0.0,
        metadata={
            "help": "Temperature for Gumbel noise during generation. 0.0 means no noise."
        },
    )
    remasking: Optional["str"] = field(
        default="low_confidence",
    )
    dataset: Optional[str] = field(
        default="gsm8k",
    )
    reward_functions: Optional[list[str]] = field(
        default=None,
        metadata={
            "help": "List of reward function names to use. If None, uses dataset-specific defaults. "
            "See reward_func.py module for available functions."
        },
    )

    policy_type: str = field(
        default="dit_confidence",
        metadata={
            "help": "Type of policy to use. Options: ['dcolt', 'dit_confidence', 'semantic_dit', 'lightweight']."
        },
    )

    # Policy architecture parameters (shared by all policy types)
    policy_num_heads: int = field(
        default=1,
        metadata={"help": "Number of attention heads for policy transformer blocks."},
    )
    policy_hidden_dim: Optional[int] = field(
        default=None,
        metadata={
            "help": "Hidden dimension for policy transformer blocks. If None, uses model's hidden size."
        },
    )
    policy_feedforward_dim: Optional[int] = field(
        default=None,
        metadata={
            "help": "Feedforward dimension for policy transformer blocks. If None, uses 4 * hidden_dim."
        },
    )
    policy_dropout: float = field(
        default=0.0,
        metadata={"help": "Dropout rate for policy transformer blocks."},
    )
    policy_time_embed_dim: int = field(
        default=256, metadata={"help": "Time embedding dimension for policy adaLN."}
    )
    policy_num_blocks: int = field(
        default=1,
        metadata={"help": "Number of transformer blocks for policy architectures."},
    )

    policy_smart_init: float | None = field(
        default=None,
        metadata={
            "help": "Target mean for smart initialization of DCOLTLitePolicy. "
            "Sets ada ln to identity and output_proj bias to this value, centering initial logits "
            "at the specified target. For recursive-logit sampling, use 0.0 to match stop_logit "
            "for balanced sampling, or negative values to bias toward stopping earlier. "
            "If None, uses default PyTorch initialization."
        },
    )

    confidences_top_p: int = field(
        default=1,
        metadata={
            "help": "The number of top confidences to use as input to DCOLTLite. Not used for any other policy type."
        },
    )

    policy_disable_time: bool = field(
        default=False,
        metadata={"help": "Disable time conditioning in policy (no timestep input)."},
    )

    policy_disable_rope: bool = field(
        default=False,
        metadata={"help": "Disable RoPE in lightweight policy (no positional info)."},
    )

    policy_confidence_bins: int | None = field(
        default=None,
        metadata={
            "help": "If set, quantize confidences into this many bins and use nn.Embedding. "
            "Only applies to dit_confidence policy."
        },
    )

    alpha_compute_reward: float = field(
        default=0.0,
        metadata={"help": "Weight of the compute term in the reward function."},
    )

    alpha_correctness_reward: float = field(
        default=1.0,
        metadata={"help": "Weight of the correctness reward function."},
    )

    sampling_mode: str = field(
        default="bernoulli",
        metadata={
            "help": "Type of sampling strategy to use. Options: ['bernoulli', 'bernoulli-argmax', 'recursive-logit']."
        },
    )

    # TODO: We might also have to support *learning* this, if using a fixed utility doesn't work.
    recursive_logit_stop_logit: float = field(
        default=0.0,
        metadata={
            "help": "The stop logit (utility) for recursive logit sampling. Used if `sampling_mode == 'recursive-logit'`."
        },
    )

    policy_full_context: bool = field(
        default=True,
        metadata={
            "help": "Whether to pass full sequence context to policy instead of just current block. "
            "When True, policy sees entire sequence but can only affect current block."
        },
    )

    timestep_batch_size: Optional[int] = field(
        default=None,
        metadata={
            "help": "The batch size to use for the inner-loop policy call and log-likelihood calculations. "
            "If None, the full batch of timesteps will be processed in parallel."
        },
    )

    loglikelihood_dtype: Optional[str] = field(
        default=None,
        metadata={
            "help": "If not None, loglikelihood computations and results will be in this dtype "
            "(which should be a torch floating point type such as 'float32')."
            " If None, input dtypes will be preserved (eg. bfloat16 for low-precision training)."
        },
    )

    save_best_checkpoint: bool = field(
        default=True,
        metadata={"help": "Whether to save the best checkpoint."},
    )

    wwfdd_thresholds: Optional[list[float]] = field(
        default=None,
        metadata={"help": "Thresholds to use for wwfdd rollouts."},
    )
