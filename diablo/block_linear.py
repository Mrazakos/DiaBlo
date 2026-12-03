"""
DiaBlo: Diagonal Block Linear module for parameter-efficient fine-tuning.

Replaces standard nn.Linear layers with block-diagonal adapters,
enabling efficient fine-tuning with significantly fewer trainable parameters.

Block-pattern ablation (issue #1): besides the paper's diagonal, the trainable blocks can be placed in other patterns
with the same number of trainable entries. A pattern is a list of K block positions (in_chunk, out_chunk) on a
G x G grid of chunks; block k maps input chunk in_idx[k] to output chunk out_idx[k]. Positions are not saved in the
checkpoint: they are rebuilt deterministically from (pattern, pattern_seed, module key) at train, eval and merge time.
"""

import math
import zlib

import torch
import torch.nn as nn
import torch.nn.functional as F

# diagonal: the paper's DiaBlo (block k: chunk k -> chunk k), kept on its original einsum path.
# permuted: chunk k -> chunk pi(k), pi a random permutation per module (same coverage, no alignment).
# random:   N blocks at random distinct cells of the N x N grid (partial coverage).
# banded:   2N x 2N grid, blocks (k, k) and (k, k+1 mod 2N): 4N blocks of 1/4 the size = the same budget.
# rows:     one random output chunk receives a block from every input chunk (full rows of 1/N of the outputs).
# cols:     one random input chunk feeds a block into every output chunk (full columns of 1/N of the inputs).
BLOCK_PATTERNS = ("diagonal", "permuted", "random", "banded", "rows", "cols")


def _generator(pattern: str, pattern_seed: int, key: str) -> torch.Generator:
    g = torch.Generator(device="cpu")
    g.manual_seed(zlib.crc32(f"{pattern}:{pattern_seed}:{key}".encode()))
    return g


def block_positions(pattern: str, grid: int, pattern_seed: int = 0, key: str = ""):
    """(in_idx, out_idx) LongTensors of length K for a pattern on a grid x grid chunk grid."""
    G = grid
    ar = torch.arange(G, device="cpu")
    if pattern == "diagonal":
        return ar.clone(), ar.clone()
    g = _generator(pattern, pattern_seed, key)
    if pattern == "permuted":
        return ar.clone(), torch.randperm(G, generator=g, device="cpu")
    if pattern == "random":
        cells = torch.randperm(G * G, generator=g, device="cpu")[:G].sort().values
        return cells // G, cells % G
    if pattern == "banded":
        return torch.cat([ar, ar]), torch.cat([ar, (ar + 1) % G])
    if pattern == "rows":
        r = int(torch.randint(G, (1,), generator=g, device="cpu"))
        return ar.clone(), torch.full((G,), r, dtype=torch.long, device="cpu")
    if pattern == "cols":
        c = int(torch.randint(G, (1,), generator=g, device="cpu"))
        return torch.full((G,), c, dtype=torch.long, device="cpu"), ar.clone()
    raise ValueError(f"Unknown block pattern {pattern!r}; choose from {BLOCK_PATTERNS}")


class _BlockMixin:
    """Block geometry, positions and forward shared by BlockLinear and the quantized BlockAdapter."""

    def _init_blocks(self, in_features, out_features, num_blocks, pattern="diagonal", pattern_seed=0, key=""):
        if pattern not in BLOCK_PATTERNS:
            raise ValueError(f"Unknown block pattern {pattern!r}; choose from {BLOCK_PATTERNS}")
        self.in_features = in_features
        self.out_features = out_features
        self.pattern = pattern
        # banded uses a grid twice as fine, so its 4N blocks have the budget of N diagonal blocks.
        grid_n = 2 * num_blocks if pattern == "banded" else num_blocks
        self.block_size_in = math.ceil(in_features / grid_n)
        self.block_size_out = math.ceil(out_features / grid_n)
        N1 = math.ceil(in_features / self.block_size_in)
        N2 = math.ceil(out_features / self.block_size_out)
        self.num_blocks = max(N1, N2)  # grid size G (= number of blocks for the diagonal)
        self.in_diff = self.block_size_in * self.num_blocks - in_features
        in_idx, out_idx = block_positions(pattern, self.num_blocks, pattern_seed, key)
        self.n_blocks = len(in_idx)  # K, the number of trainable blocks
        self.register_buffer("in_idx", in_idx, persistent=False)
        self.register_buffer("out_idx", out_idx, persistent=False)

    def block_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the block-pattern forward pass (the original einsum for the diagonal)."""
        if getattr(self, "pattern", "diagonal") != "diagonal":
            return self._pattern_forward(x)
        if x.ndim == 2:
            if self.in_diff > 0:
                y = torch.zeros(x.shape[0], x.shape[1] + self.in_diff, device=x.device, dtype=x.dtype)
                y[:, : x.shape[1]] = x
                x = y
            x = x.view(x.size(0), self.num_blocks, self.block_size_in)
            outshape = (x.size(0), self.out_features)
            s1 = "bij,ijk->bik"
        elif x.ndim == 3:
            if self.in_diff > 0:
                y = torch.zeros(x.shape[0], x.shape[1], x.shape[2] + self.in_diff, device=x.device, dtype=x.dtype)
                y[:, :, : x.shape[2]] = x
                x = y
            x = x.view(x.size(0), x.size(1), self.num_blocks, self.block_size_in)
            outshape = (x.size(0), x.size(1), self.out_features)
            s1 = "blij,ijk->blik"
        else:
            raise ValueError(f"Input tensor must have 2 or 3 dimensions, got {x.ndim}.")

        result = torch.einsum(s1, x, self.block_A)
        result = result.flatten(start_dim=-2)[..., : self.out_features].reshape(outshape)
        return result

    def _pattern_forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        if self.in_diff > 0:
            x = F.pad(x, (0, self.in_diff))
        x = x.reshape(*lead, self.num_blocks, self.block_size_in)
        out = _BlockPatternFn.apply(x, self.block_A, self.in_idx, self.out_idx)
        return out.flatten(start_dim=-2)[..., : self.out_features]


    def delta_weight(self) -> torch.Tensor:
        """The dense (out_features, in_features) update this adapter adds to the frozen weight."""
        G, d1, d2 = self.num_blocks, self.block_size_in, self.block_size_out
        A = self.block_A.data
        cells = torch.zeros(G * G, d1, d2, device=A.device, dtype=A.dtype)
        cells.index_add_(0, (self.in_idx * G + self.out_idx).to(A.device), A)
        D = cells.view(G, G, d1, d2).permute(0, 2, 1, 3).reshape(G * d1, G * d2)
        return D[: self.in_features, : self.out_features].T


class _BlockPatternFn(torch.autograd.Function):
    """out[..., out_idx[k], :] += x[..., in_idx[k], :] @ A[k], for every block k.

    Plain autograd would keep the gathered input x[..., in_idx, :] for the backward pass: one extra input-sized
    tensor per module, two for banded (K = 2G), which ran out of memory on the 11 GB 2080 Ti (issue #2). Here only x
    itself is kept, as on the diagonal path, and the gather is redone in the backward pass. Under fp16 autocast the
    matmuls run in the autocast dtype, as torch.einsum would.
    """

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, x, A, in_idx, out_idx):
        dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") and x.is_cuda else x.dtype
        Ac = A.to(dt)
        yb = torch.einsum("...kb,kbc->...kc", x.index_select(-2, in_idx).to(dt), Ac)        # (..., K, b_out)
        G = x.shape[-2]
        out = yb.new_zeros(*x.shape[:-2], G, A.shape[-1]).index_add_(-2, out_idx, yb)
        ctx.save_for_backward(x, A, in_idx, out_idx)
        ctx.dt = dt
        return out

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, g):
        x, A, in_idx, out_idx = ctx.saved_tensors
        dt = ctx.dt
        gk = g.to(dt).index_select(-2, out_idx)                                             # (..., K, b_out)
        grad_x = grad_A = None
        if ctx.needs_input_grad[0]:
            gxs = torch.einsum("...kc,kbc->...kb", gk, A.to(dt))
            grad_x = torch.zeros(x.shape, device=x.device, dtype=gxs.dtype).index_add_(-2, in_idx, gxs).to(x.dtype)
        if ctx.needs_input_grad[1]:
            xs = x.index_select(-2, in_idx).to(dt)
            K = xs.shape[-2]
            grad_A = torch.einsum("nkb,nkc->kbc", xs.reshape(-1, K, xs.shape[-1]),
                                  gk.reshape(-1, K, gk.shape[-1])).to(A.dtype)
        return grad_x, grad_A, None, None


class BlockLinear(_BlockMixin, nn.Module):
    """Block-pattern linear adapter for parameter-efficient fine-tuning.

    Adds a block-diagonal (or other block-pattern) update to a frozen linear layer.

    Args:
        in_features: Input dimension.
        out_features: Output dimension.
        num_blocks: Number of diagonal blocks (sets the budget: in*out/num_blocks trainable entries).
        bias: Whether the original linear layer has bias.
        drop_out: Dropout rate applied to input before adapter.
        pattern: Block placement, one of BLOCK_PATTERNS ("diagonal" = the paper's DiaBlo).
        pattern_seed, key: Seed and module key that fix the positions of random patterns.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_blocks: int,
        bias: bool = False,
        drop_out: float = 0.0,
        pattern: str = "diagonal",
        pattern_seed: int = 0,
        key: str = "",
    ):
        super().__init__()

        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self._init_blocks(in_features, out_features, num_blocks, pattern, pattern_seed, key)

        self.register_parameter(
            "block_A",
            nn.Parameter(torch.zeros(self.n_blocks, self.block_size_in, self.block_size_out)),
        )

        self.dropout = nn.Dropout(drop_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.linear(x)
        x = self.dropout(x)
        result = result + self.block_forward(x)
        return result


def replace_linear_with_blocklinear(
    model,
    num_blocks: int = 64,
    drop_out: float = 0.0,
    target_modules: list = None,
    pattern: str = "diagonal",
    pattern_seed: int = 0,
    prefix: str = "",
    layer_offset: int = 0,
):
    """Recursively replace nn.Linear layers with BlockLinear.

    Args:
        model: PyTorch model, module, or list of modules (a list is treated as decoder layers
            layer_offset, layer_offset + 1, ...; that index is part of each module's pattern key).
        num_blocks: Number of diagonal blocks.
        drop_out: Dropout rate.
        target_modules: List of module names to replace (e.g. ["q_proj", "v_proj"]).
            If None, replaces all Linear layers.
        pattern, pattern_seed: Block placement (see BLOCK_PATTERNS).
    """
    if isinstance(model, (list, nn.ModuleList)):
        for i, m in enumerate(model):
            replace_linear_with_blocklinear(m, num_blocks, drop_out, target_modules, pattern, pattern_seed,
                                            prefix=f"{prefix}{layer_offset + i}")
        return

    for name, module in model.named_children():
        key = f"{prefix}.{name}" if prefix else name
        if isinstance(module, nn.Linear) and (target_modules is None or name in target_modules):
            # Build the wrapper on the meta device and reuse the frozen layer itself. Upstream allocated
            # and randomly initialised a fresh fp32 nn.Linear per projection and then copied the weights
            # in, which costs minutes and GBs of RAM on a 7B model. The result is identical: same frozen
            # weight/bias, zero-initialised block_A in the layer's dtype and device.
            with torch.device("meta"):
                new_layer = BlockLinear(
                    in_features=module.in_features,
                    out_features=module.out_features,
                    num_blocks=num_blocks,
                    bias=module.bias is not None,
                    drop_out=drop_out,
                    pattern=pattern,
                    pattern_seed=pattern_seed,
                    key=key,
                )
            dev = module.weight.device
            new_layer.linear = module
            new_layer.block_A = nn.Parameter(torch.zeros(new_layer.block_A.shape, device=dev,
                                                         dtype=module.weight.dtype))
            # The positions are built on the CPU (explicit device), never on meta; move them to the layer.
            new_layer.in_idx = new_layer.in_idx.to(dev)
            new_layer.out_idx = new_layer.out_idx.to(dev)
            setattr(model, name, new_layer)
        else:
            replace_linear_with_blocklinear(
                module,
                num_blocks=num_blocks,
                drop_out=drop_out,
                target_modules=target_modules,
                pattern=pattern,
                pattern_seed=pattern_seed,
                prefix=key,
            )


def replace_blocklinear_with_linear(model):
    """Merge BlockLinear adapters back into standard nn.Linear layers."""
    for name, module in model.named_children():
        if isinstance(module, BlockLinear):
            w = module.linear.weight
            module.linear.weight.data = w.data + module.delta_weight().to(device=w.device, dtype=w.dtype)
            setattr(model, name, module.linear)
        else:
            replace_blocklinear_with_linear(module)


def pattern_summary(model) -> dict:
    """Checksum of every adapter's block positions plus coverage stats, for run_config.json.

    Coverage = fraction of input / output chunks that at least one block touches, averaged over modules.
    The checksum lets eval and merge confirm they rebuilt the positions the run was trained with.
    """
    crc, n, cov_in, cov_out = 0, 0, 0.0, 0.0
    for name, m in model.named_modules():
        if isinstance(m, _BlockMixin):
            crc = zlib.crc32(name.encode(), crc)
            crc = zlib.crc32(m.in_idx.cpu().numpy().tobytes(), crc)
            crc = zlib.crc32(m.out_idx.cpu().numpy().tobytes(), crc)
            n += 1
            cov_in += m.in_idx.unique().numel() / m.num_blocks
            cov_out += m.out_idx.unique().numel() / m.num_blocks
    if n == 0:
        return {}
    return {"pattern_checksum": f"{crc:08x}", "pattern_modules": n,
            "pattern_coverage_in": round(cov_in / n, 4), "pattern_coverage_out": round(cov_out / n, 4)}
