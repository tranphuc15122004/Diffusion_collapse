"""Adapters for unmodified official upstream baselines and paper-faithful EGI."""

from src.official_baselines.adapters import (
    OFFICIAL_BASELINE_ALGS,
    generate_official_baseline_batch,
    get_official_baseline_provenance,
    load_third_party_manifest,
)
from src.official_baselines.egi_paper import generate_egi_paper_batch
from src.official_baselines.proxies import ForwardCounterProxy, official_runtime_guards

__all__ = [
    "ForwardCounterProxy",
    "OFFICIAL_BASELINE_ALGS",
    "generate_egi_paper_batch",
    "generate_official_baseline_batch",
    "get_official_baseline_provenance",
    "load_third_party_manifest",
    "official_runtime_guards",
]
