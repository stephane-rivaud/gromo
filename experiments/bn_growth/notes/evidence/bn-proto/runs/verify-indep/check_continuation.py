"""Continuation: one epoch of SGD (batch 8, lr 0.05) after install, grown minus ungrown.

Usage: python check_continuation.py <gromo src>
Grown and ungrown copies start from the same prepared model (the ungrown copy simply
drops the candidate) and see the same batches. Reported over the 12 steps: the
per-step training-loss difference (step 1, mean, max |.|).
"""
import sys
sys.argv = [sys.argv[0], sys.argv[1], "/dev/null", "float64", "none"]
exec(open("/private/tmp/claude-1188235592/s/874500987710/scratchpad/bn-proto/verify-indep/check_containers.py").read().replace('if __name__ == "__main__":\n    main()', ""))
from gromo.utils.utils import line_search

def continue_epoch(model, batches):
    x = torch.cat([b[0] for b in batches]); y = torch.cat([b[1] for b in batches])
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    model.train(); losses = []
    for i in range(0, x.shape[0], 8):
        opt.zero_grad(); l = CE(model(x[i:i+8]), y[i:i+8]); l.backward(); opt.step(); losses.append(l.item())
    return losses

for model_name in ("resnet", "vgg"):
    for bn_name in ("default", "nostats"):
        vlib.set_variant("baseline" if vlib.IS_PATCHED else None)
        m0, batches = prepare(model_name, bn_name)
        def cost(s):
            m0.set_scaling_factor(float(s)); return loss_over(m0, batches, "eval", extended=True)[0]
        s_star = float(line_search(cost)[0])
        ungrown, _ = prepare(model_name, bn_name)
        ungrown.currently_updated_layer.delete_update()
        base_losses = continue_epoch(ungrown, batches)
        for variant in VARIANTS:
            for s in (1.0, s_star):
                vlib.set_variant(None if variant == "base" else variant)
                m, batches = prepare(model_name, bn_name)
                m.set_scaling_factor(s); m.apply_change()
                d = [a - b for a, b in zip(continue_epoch(m, batches), base_losses)]
                print(f"{model_name:6s} {bn_name:8s} {variant:8s} s={s:9.3f} grown-ungrown step1 {d[0]:+.2e} mean {sum(d)/len(d):+.2e} max|.| {max(abs(t) for t in d):.2e}")
