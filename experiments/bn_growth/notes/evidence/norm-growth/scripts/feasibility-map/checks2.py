import torch, torch.nn.functional as F
import gromo
from gromo.modules.growing_normalisation import GrowingGroupNorm, GrowingBatchNorm2d
print("gromo file:", gromo.__file__)
torch.manual_seed(0); dt = torch.float64; B = 64
xg = torch.randn(B, 8, 4, 4, dtype=dt); ext = torch.randn(B, 4, 4, 4, dtype=dt)
gn = GrowingGroupNorm(2, 8).double(); gn.grow(4, new_num_groups=3)
for s in [1e-3, 1e-1, 1.0]:
    print(f"GN new whole group, s={s:g} vs s=10: max|diff|=",
          (gn(torch.cat([xg, s*ext], 1))[:, 8:] - gn(torch.cat([xg, 10*ext], 1))[:, 8:]).abs().max().item())
bn = GrowingBatchNorm2d(4, track_running_stats=False).double(); bn.grow(4)
for s in [1e-3, 1e-1, 1.0]:
    print(f"BN(batch stats) new channels, s={s:g} vs s=10: max|diff|=",
          (bn(torch.cat([xg[:, :4], s*ext], 1))[:, 4:] - bn(torch.cat([xg[:, :4], 10*ext], 1))[:, 4:]).abs().max().item())
# BN with running stats, eval: grow() defaults mean 0 var 1 -> x/sqrt(1+eps) vs pass-through
bn3 = GrowingBatchNorm2d(4).double().eval(); bn3.grow(4)
y = bn3(torch.cat([xg[:, :4], ext], 1))[:, 4:]
print("BN(running stats, eval) new channels vs identity pass-through: max rel diff =", ((y - ext).abs() / ext.abs().clamp_min(1e-12)).max().item())
