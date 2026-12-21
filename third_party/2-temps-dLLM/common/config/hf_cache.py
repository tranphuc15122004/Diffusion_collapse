"""Utility to set HuggingFace cache directory from config.

This must be called BEFORE any HuggingFace imports to take effect.
"""

import os


def setup_hf_cache_from_config(config_path: str) -> str | None:
    """Parse config YAML and set HuggingFace cache environment variables.

    :param config_path: Path to the YAML config file
    :return: The cache directory if set, None otherwise
    """
    import yaml

    with open(config_path) as f:
        config = yaml.safe_load(f)

    hf_cache_dir = config.get("hf_cache_dir")
    if hf_cache_dir:
        set_hf_cache_dir(hf_cache_dir)
    return hf_cache_dir


def set_hf_cache_dir(cache_dir: str) -> None:
    """Set HuggingFace cache environment variables.

    :param cache_dir: Directory to use for HuggingFace cache
    """
    os.environ["HF_HOME"] = cache_dir
    os.environ["HF_HUB_CACHE"] = os.path.join(cache_dir, "hub")
    os.environ["HF_DATASETS_CACHE"] = os.path.join(cache_dir, "datasets")
