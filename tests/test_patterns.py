"""CPU tests for the block-pattern ablation (issue #2): every pattern keeps the N-diagonal budget, starts as the
identity, merges exactly, only touches its own positions, and rebuilds the same positions every time.

Run from the repo root:  python -m pytest -q tests
"""

import os
import sys

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from diablo.block_linear import (BLOCK_PATTERNS, BlockLinear, block_positions, pattern_summary,
                                 replace_blocklinear_with_linear, replace_linear_with_blocklinear)
from diablo.adapters import BlockAdapter

SHAPES = [(64, 64, 8), (64, 16, 8), (96, 160, 8), (50, 30, 7), (1536, 256, 64)]
DIVISIBLE = [(64, 64, 8), (64, 16, 8), (96, 160, 8), (1536, 256, 64)]   # in and out divisible by 2N


class Layer(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.q_proj = nn.Linear(d_in, d_out, bias=False)
        self.up_proj = nn.Linear(d_in, d_out, bias=True)


def _model(d_in, d_out, n, pattern, layers=2, seed=0):
    torch.manual_seed(seed)
    ls = nn.ModuleList([Layer(d_in, d_out) for _ in range(layers)])
    ref = [[l.q_proj, l.up_proj] for l in ls]
    replace_linear_with_blocklinear(list(ls), num_blocks=n, target_modules=["q_proj", "up_proj"], pattern=pattern)
    return ls, ref


@pytest.mark.parametrize("pattern", BLOCK_PATTERNS)
@pytest.mark.parametrize("d_in,d_out,n", SHAPES)
def test_zero_init_is_identity(pattern, d_in, d_out, n):
    torch.manual_seed(0)
    lin = nn.Linear(d_in, d_out)
    x = torch.randn(2, 5, d_in)
    ref = lin(x)
    h = nn.Module()
    h.q_proj = lin
    replace_linear_with_blocklinear(h, num_blocks=n, target_modules=["q_proj"], pattern=pattern)
    assert isinstance(h.q_proj, BlockLinear) and h.q_proj.pattern == pattern
    assert torch.allclose(h.q_proj(x), ref, atol=1e-6)


@pytest.mark.parametrize("pattern", BLOCK_PATTERNS)
@pytest.mark.parametrize("d_in,d_out,n", SHAPES)
def test_merge_matches_adapter_forward(pattern, d_in, d_out, n):
    ls, _ = _model(d_in, d_out, n, pattern)
    for l in ls:
        for m in (l.q_proj, l.up_proj):
            m.block_A.data.normal_()
    ls.eval()
    x = torch.randn(3, 4, d_in)
    y3 = [l.up_proj(x) for l in ls]
    y2 = [l.q_proj(x[0]) for l in ls]           # 2-D input path
    replace_blocklinear_with_linear(ls)
    assert all(isinstance(l.q_proj, nn.Linear) for l in ls)
    for l, a, b in zip(ls, y3, y2):
        assert torch.allclose(l.up_proj(x), a, atol=1e-4, rtol=1e-4)
        assert torch.allclose(l.q_proj(x[0]), b, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("pattern", BLOCK_PATTERNS)
@pytest.mark.parametrize("d_in,d_out,n", DIVISIBLE)
def test_budget_equals_diagonal(pattern, d_in, d_out, n):
    m = BlockLinear(d_in, d_out, num_blocks=n, pattern=pattern, key="0.q_proj")
    assert m.block_A.numel() == d_in * d_out // n


@pytest.mark.parametrize("pattern", BLOCK_PATTERNS)
def test_update_only_at_pattern_positions(pattern):
    d_in, d_out, n = 48, 96, 6
    m = BlockLinear(d_in, d_out, num_blocks=n, pattern=pattern, key="3.v_proj")
    m.block_A.data.uniform_(0.5, 1.0)           # all entries non-zero
    delta = m.delta_weight().T                  # (in, out)
    G, b1, b2 = m.num_blocks, m.block_size_in, m.block_size_out
    mask = torch.zeros(G, G, dtype=torch.bool)
    mask[m.in_idx, m.out_idx] = True
    mask = mask.repeat_interleave(b1, 0).repeat_interleave(b2, 1)
    assert delta[~mask].abs().max() == 0
    assert delta[mask].abs().min() > 0


@pytest.mark.parametrize("pattern", BLOCK_PATTERNS)
def test_positions_unique_deterministic_and_per_module(pattern):
    for G in (7, 64, 128):
        i, o = block_positions(pattern, G, 0, "5.self_attn.q_proj")
        assert len(set(zip(i.tolist(), o.tolist()))) == len(i)          # no block placed twice
        i2, o2 = block_positions(pattern, G, 0, "5.self_attn.q_proj")
        assert torch.equal(i, i2) and torch.equal(o, o2)
    if pattern in ("permuted", "random", "rows", "cols"):
        a = block_positions(pattern, 64, 0, "5.self_attn.q_proj")
        b = block_positions(pattern, 64, 0, "6.self_attn.q_proj")
        c = block_positions(pattern, 64, 1, "5.self_attn.q_proj")
        assert not (torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))
        assert not (torch.equal(a[0], c[0]) and torch.equal(a[1], c[1]))


def test_pattern_coverage():
    cov = {}
    for p in BLOCK_PATTERNS:
        ls, _ = _model(64, 64, 8, p, layers=4)
        cov[p] = pattern_summary(ls)
        assert cov[p]["pattern_modules"] == 8
    for p in ("diagonal", "permuted", "banded"):
        assert cov[p]["pattern_coverage_in"] == cov[p]["pattern_coverage_out"] == 1.0
    assert cov["rows"]["pattern_coverage_in"] == 1.0 and cov["rows"]["pattern_coverage_out"] == 1 / 8
    assert cov["cols"]["pattern_coverage_out"] == 1.0 and cov["cols"]["pattern_coverage_in"] == 1 / 8
    assert cov["random"]["pattern_coverage_in"] < 1.0
    assert len({c["pattern_checksum"] for c in cov.values()}) == len(BLOCK_PATTERNS)
    # rebuilding gives the same checksum (what eval/merge rely on)
    assert pattern_summary(_model(64, 64, 8, "random", layers=4, seed=1)[0]) == cov["random"]


def test_generic_path_equals_einsum_on_diagonal():
    """The gather/einsum/index_add path reproduces the original diagonal einsum exactly."""
    torch.manual_seed(0)
    for d_in, d_out, n in SHAPES:
        m = BlockLinear(d_in, d_out, num_blocks=n)
        m.block_A.data.normal_()
        x = torch.randn(2, 3, d_in)
        assert torch.allclose(m.block_forward(x), m._pattern_forward(x), atol=1e-5)
        assert torch.allclose(m.block_forward(x[0]), m._pattern_forward(x[0]), atol=1e-5)


def test_old_diagonal_checkpoint_loads():
    """A64-era state dicts (block_A only, positions not saved) load into pattern=diagonal unchanged."""
    m = BlockLinear(96, 160, num_blocks=8)
    sd = {"block_A": torch.randn(8, 12, 20), "linear.weight": torch.randn(160, 96)}
    m.load_state_dict(sd, strict=True)
    assert "in_idx" not in m.state_dict() and "out_idx" not in m.state_dict()


@pytest.mark.parametrize("pattern", BLOCK_PATTERNS)
def test_block_adapter_equals_block_linear(pattern):
    torch.manual_seed(0)
    base = nn.Linear(96, 160, bias=False)
    bl = BlockLinear(96, 160, num_blocks=8, pattern=pattern, key="k")
    bl.linear.weight.data = base.weight.data.clone()
    ba = BlockAdapter(base, num_blocks=8, pattern=pattern, key="k")
    A = torch.randn_like(bl.block_A)
    bl.block_A.data, ba.block_A.data = A.clone(), A.clone()
    bl.eval(), ba.eval()
    x = torch.randn(2, 3, 96)
    assert torch.allclose(bl(x), ba(x), atol=1e-6)


@pytest.mark.parametrize("pattern", BLOCK_PATTERNS)
def test_gradcheck(pattern):
    """Gradients w.r.t. the input and the blocks are correct (padding case: 13 -> 19 with N=3)."""
    m = BlockLinear(13, 19, num_blocks=3, pattern=pattern, key="g").double()
    A = torch.randn_like(m.block_A, requires_grad=True)
    del m.block_A                                     # let the test pass block_A in as a plain tensor
    x = torch.randn(2, 2, 13, dtype=torch.double, requires_grad=True)

    def fwd(x, A):
        m.block_A = A
        return m.block_forward(x)

    assert torch.autograd.gradcheck(fwd, (x, A))


def test_llama32_3b_budget_all_patterns():
    """Every pattern has the A64 trainable count on Llama3.2-3B q k v up down (28,901,376)."""
    hidden, inter, kv, layers = 3072, 8192, 1024, 28
    shapes = [(hidden, hidden), (hidden, kv), (hidden, kv), (hidden, inter), (inter, hidden)]
    for p in BLOCK_PATTERNS:
        with torch.device("meta"):
            per_layer = sum(BlockLinear(i, o, num_blocks=64, pattern=p, key="x").block_A.numel() for i, o in shapes)
        assert per_layer * layers == 28_901_376, p
