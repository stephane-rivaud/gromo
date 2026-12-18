import torch
print(torch.__version__)
g1 = torch.Generator(); g1.manual_seed(10_000)
g2 = torch.Generator(); g2.manual_seed(30_000)
sel = torch.randperm(50000, generator=g1)[:2048]
order = torch.randperm(50000, generator=g2)
mask = torch.isin(order, sel)
held = order[~mask][:2048]
print(int(mask.sum()), held.numel(), torch.isin(held, sel).any().item(), len(set(held.tolist()) & set(sel.tolist())))
# brute check
s = set(sel.tolist())
ref = torch.tensor([i for i in order.tolist() if i not in s][:2048])
print(torch.equal(ref, held))
