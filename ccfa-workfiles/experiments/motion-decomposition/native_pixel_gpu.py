"""Full-resolution affine pixel distances with FP64 accumulation on CUDA."""
import torch
import triton
import triton.language as tl


@triton.jit
def _distances(m, result, sx, sy, chunks: tl.constexpr, block: tl.constexpr):
    bid = tl.program_id(0)
    frame = bid // chunks
    base = m + frame * 12
    i = (bid % chunks) * block + tl.arange(0, block)
    x = (i % 640 + 1).to(tl.float64) * tl.load(sx)
    y = (i // 640 + 1).to(tl.float64) * tl.load(sy)
    squared = tl.full((block,), 0., tl.float64)
    for j in tl.static_range(3):
        v = tl.load(base + 4*j)*x + tl.load(base + 4*j+1)*y + tl.load(base + 4*j+3)
        squared += v*v
    tl.store(result+bid, tl.sum(tl.sqrt(squared), 0))


def native_pixels(difference):
    from scoring import AXIS_X, AXIS_Y
    m = torch.as_tensor(difference[:, :3, :4].copy(), device='cuda', dtype=torch.float64)
    scale = torch.tensor([AXIS_X, AXIS_Y], device='cuda', dtype=torch.float64)
    block = 1024
    chunks = 480*640 // block
    sums = m.new_empty(len(m), chunks)
    _distances[(sums.numel(),)](m, sums, scale, scale[1:], chunks, block)
    return (sums.sum(1)/(480*640)).cpu().numpy()
