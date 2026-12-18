"""Simulate precheck 172 vs probe 72 with only the chosen-layer gap changed."""
import copy, json, sys
sys.path.insert(0, "gromo/experiments/bn_growth/checks")
import b6_precheck_compare as pc
probe = json.load(open("cluster/977c112c-20261217T231656Z/results/resnet18_adam_baseline_eval_seed0_lsall_stop2.json"))
run = copy.deepcopy(probe)
g = run["growth"][0]
g["layer_index"] = 6
# a layer-6 first-install eval gap seen on the GPU (SGD seed 2 probe)
g["line_search_all"]["chosen_installed_minus_search_eval"] = 5.960464477539063e-08
keys = ("line_search_all", "first_order_improvements", "free_choice_index",
        "parameter_update_decreases", "new_neuron_improvements")
p = probe["growth"][0]
print("as committed:", pc.diffs({k: p[k] for k in keys}, {k: g[k] for k in keys}, "/growth[0]"))
ignore = frozenset({"chosen_installed_minus_search_eval", "chosen_installed_minus_search_train"})
print("with ignore:", pc.diffs({k: p[k] for k in keys}, {k: g[k] for k in keys}, "/growth[0]", ignore))
