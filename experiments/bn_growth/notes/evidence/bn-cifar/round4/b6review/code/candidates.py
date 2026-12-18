"""Candidates with zero added neurons or zero best amplitude; curve[0] vs loss_before; ties."""
import glob, json, os, collections
root = "/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/round4"
zero_added = collections.Counter(); zero_amp = collections.Counter(); zero_added_pos_amp = []
c0_mismatch = []; ties_eval = []; ties_train = []; neg_train_all = []; total = 0
for path in sorted(glob.glob(f"{root}/stage[AB]/*.json")):
    d = json.load(open(path)); run = os.path.basename(path)[:-5]
    for e, g in enumerate(d["growth"]):
        s = g.get("line_search_all")
        if s is None: continue
        total += 1
        n = len(s["added_neurons"])
        for i in range(n):
            if s["added_neurons"][i] == 0:
                zero_added[run] += 1
                if s["best_amplitude"][i] > 0:
                    zero_added_pos_amp.append((run, e, i, s["best_amplitude"][i], s["loss_before_eval"] - s["loss_best_eval"][i]))
            if s["best_amplitude"][i] == 0:
                zero_amp[(run, e)] += 1
            if s["curves"][i][0] != s["loss_before_eval"]:
                c0_mismatch.append((run, e, i, s["curves"][i][0] - s["loss_before_eval"]))
        ok = [i for i in range(n) if s["best_amplitude"][i] > 0]
        de = {i: s["loss_before_eval"] - s["loss_best_eval"][i] for i in ok}
        dt = {i: (None if s["loss_best_train_installed"][i] is None else s["loss_before_train"] - s["loss_best_train_installed"][i]) for i in ok}
        if ok:
            m = max(de.values()); w = [i for i in ok if de[i] == m]
            if len(w) > 1: ties_eval.append((run, e, w))
            m = max(dt.values()); w = [i for i in ok if dt[i] == m]
            if len(w) > 1: ties_train.append((run, e, w))
            if all(v < 0 for v in dt.values()): neg_train_all.append((run, e))
print("events", total)
print("candidates with 0 added:", sum(zero_added.values()), dict(list(zero_added.items())[:5]))
print("  of which best amplitude > 0:", len(zero_added_pos_amp), zero_added_pos_amp[:5])
print("candidates with best amplitude 0:", sum(zero_amp.values()), "events with any:", len(zero_amp), list(zero_amp.items())[:5])
print("curve[0] != loss_before_eval:", len(c0_mismatch), c0_mismatch[:5])
print("eval-drop ties at max:", len(ties_eval), ties_eval[:6])
print("train-drop ties at max:", len(ties_train), ties_train[:6])
print("events where every positive-amplitude candidate has negative train drop:", len(neg_train_all), neg_train_all[:6])
