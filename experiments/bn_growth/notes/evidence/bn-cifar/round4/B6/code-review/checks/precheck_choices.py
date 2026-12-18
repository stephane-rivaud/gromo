"""Event-0 by-drop choices on the stage-A probes, and the probes' chosen-layer gaps."""
import json, sys
sys.path.insert(0, "/private/tmp/claude-1188235592/s/874500987710/scratchpad/bn-cifar/gromo/experiments/bn_growth")
import cifar_growth as harness
stage_a = "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/round4/stageA/"
for name in ["resnet18_adam_V3_eval_seed0_forced_lsall_stop8", "resnet18_adam_baseline_eval_seed0_lsall_stop2"]:
    run = json.load(open(stage_a + name + ".json"))
    search = run["growth"][0]["line_search_all"]
    for mode in ("drop-train", "drop-eval"):
        chosen, sel = harness.choose_by_drop(search, mode)
        print(name, mode, "chosen", chosen, "probe grew", run["growth"][0]["layer_index"],
              "probe gaps", search["chosen_installed_minus_search_eval"], search["chosen_installed_minus_search_train"])
