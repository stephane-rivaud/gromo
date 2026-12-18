"""Run b6_compare.k6 locally (imports only) plus extra name/config probes."""
import sys
from pathlib import Path
sys.path.insert(0, "/private/tmp/claude-1188235592/s/874500987710/scratchpad/bn-cifar/gromo/experiments/bn_growth/checks")
import b6_compare
b6_compare.OLD = Path("/private/tmp/claude-1188235592/s/874500987710/scratchpad/bn-cifar/r4/b6code/checks/cifar_growth_dd706ff.py")
b6_compare.k6()
new = b6_compare.module(b6_compare.HARNESS, "new2")
old = b6_compare.module(b6_compare.OLD, "old2")
print("old len", len(old.followup_configurations()), "new len", len(new.followup_configurations()))
for i in range(159, 175):
    a = new.parse_arguments(["--followup-index", str(i)])
    print(i, new.run_name(a), a.select_by, a.held_out_search, a.stop_after_epoch, a.growth_every, a.epochs, a.last_growth_epoch)
for i in (159, 171, 172, 173, 174):
    a = new.parse_arguments(["--device", "cpu", "--smoke", "--followup-index", str(i), "--eval-batch-size", "100"])
    print("smoke", i, new.run_name(a), a.epochs, a.growth_every, a.last_growth_epoch, a.stop_after_epoch, a.scoring_batches, a.scoring_batch_size)
for i in (72, 93):
    a = new.parse_arguments(["--followup-index", str(i)])
    print("probe", i, new.run_name(a), a.force_layers)
