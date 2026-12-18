"""Line search on the eval-mode scored loss (gromo.utils.utils.line_search), then install at s*.

Usage: python check_linesearch.py <gromo src>
"""
import sys
sys.argv = [sys.argv[0], sys.argv[1], "/dev/null", "float64", "none"]
exec(open("/private/tmp/claude-1188235592/s/874500987710/scratchpad/bn-proto/verify-indep/check_containers.py").read().replace('if __name__ == "__main__":\n    main()', ""))
from gromo.utils.utils import line_search

for model_name in ("resnet", "vgg"):
    for bn_name in ("default", "nostats"):
        for variant in VARIANTS:
            vlib.set_variant(None if variant == "base" else variant)
            model, batches = prepare(model_name, bn_name)
            pre_e = loss_over(model, batches, "eval")[0]
            pre_t = loss_over(model, batches, "train")[0]
            def cost(s):
                model.set_scaling_factor(float(s))
                return loss_over(model, batches, "eval", extended=True)[0]
            s_star, f_star = line_search(cost)
            model.set_scaling_factor(float(s_star))
            sc_t = loss_over(model, batches, "train", extended=True)[0]
            model.apply_change()
            ins_e = loss_over(model, batches, "eval")[0]
            ins_t = loss_over(model, batches, "train")[0]
            print(f"{model_name:6s} {bn_name:8s} {variant:8s} s*={float(s_star):10.4f} pre eval {pre_e:.6f} train {pre_t:.6f} | scored eval {f_star:.6f} installed eval {ins_e:.6f} | scored train {sc_t:.6f} installed train {ins_t:.6f}")
