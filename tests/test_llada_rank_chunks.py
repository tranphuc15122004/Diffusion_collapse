"""Deterministic sort chunking must leave all statistics and draws intact."""
import pytest
import torch

from src.llada_sampler import sample_candidates_and_rank_stats


@pytest.mark.parametrize("chunk", [1, 2, 3])
@pytest.mark.parametrize("rank_top_p", [False, True])
def test_chunked_top_p_uses_same_random_draws(chunk, rank_top_p):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(8, 4, 2048, device=device, generator=torch.Generator(device=device).manual_seed(101))
    x[0, 0] = 0
    x[:, :, -1] = -torch.inf
    def run(n):
        torch.manual_seed(404)
        data = sample_candidates_and_rank_stats(x, temperature=.6, top_p=.95,
            rank_temperature=.6, rank_apply_top_p=rank_top_p, rank_chunk_size=n)
        return data, torch.rand(10, device=device)
    expected, after = run(None)
    actual, after_chunked = run(chunk)
    assert actual.keys() == expected.keys()
    for key in expected:
        assert torch.equal(expected[key], actual[key]), key
    assert torch.equal(after, after_chunked)
