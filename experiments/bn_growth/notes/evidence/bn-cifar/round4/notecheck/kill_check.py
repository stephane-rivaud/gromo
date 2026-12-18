"""Re-derive regrowth death timing relative to the block's next growth.

For each run: for each regrowth (growth into a layer already grown), find the
dead_fraction_new at each epoch record from install to the block's next growth
(the epoch record just before it), and right after the next growth.
"""
import json
import sys
from pathlib import Path

ROOT = Path("/Users/strivaud/Projects/research/gromo.worktrees/fix-strategy-opus/docs/plans/evidence/bn-cifar/round4")


def channel_record(records: list, event_index: int):
    """Return the channel record for an event index, or None."""
    for record in records:
        if record.get("event") == event_index:
            return record
    return None


def analyse(path: Path, verbose: bool = True):
    run = json.loads(path.read_text())
    growths = run["growth"]
    epochs = {e["epoch"]: e for e in run["epochs"]}
    seen_layers = set()
    results = []
    for k, growth in enumerate(growths):
        layer = growth["layer_index"]
        is_regrowth = layer in seen_layers
        seen_layers.add(layer)
        if not is_regrowth:
            continue
        install_epoch = growth["epoch"]
        next_same = None
        for j in range(k + 1, len(growths)):
            if growths[j]["layer_index"] == layer:
                next_same = j
                break
        end_epoch = growths[next_same]["epoch"] if next_same is not None else max(epochs)
        series = []
        for ep in range(install_epoch + 1, end_epoch + 1):
            if ep not in epochs:
                continue
            rec = channel_record(epochs[ep]["channels"], k)
            if rec is None:
                continue
            series.append((ep, rec["dead_fraction_new"]))
        dead_before = any(df >= 0.5 for _, df in series)
        first_dead_epoch = next((ep for ep, df in series if df >= 0.5), None)
        after_next = None
        jump = None
        s_next = None
        if next_same is not None:
            after = channel_record(growths[next_same]["channels_after_growth"], k)
            pre = channel_record(epochs[end_epoch]["channels"], k) if end_epoch in epochs else None
            s_next = growths[next_same]["amplitude"]
            if after is not None:
                after_next = after["dead_fraction_new"]
                if pre is not None and pre["fan_out_new"] > 0:
                    jump = after["fan_out_new"] / pre["fan_out_new"]
        final = channel_record(run["epochs"][-1]["channels"], k)
        results.append(
            dict(event=k, layer=layer, s=growth["amplitude"], install_epoch=install_epoch,
                 next_event=next_same, s_next=s_next, jump=jump, series=series,
                 dead_before_next=dead_before, first_dead_epoch=first_dead_epoch,
                 dead_after_next=after_next,
                 dead_final=(final["dead_fraction_new"] if final else None))
        )
    if verbose:
        print(path.name)
        for r in results:
            ser = " ".join(f"{ep}:{df:.2f}" for ep, df in r["series"])
            print(f"  ev{r['event']:2d} L{r['layer']} s*={r['s']:<5} next={r['next_event']} s*next={r['s_next']} "
                  f"jump={r['jump'] if r['jump'] is None else round(r['jump'],3)} dead_before_next={r['dead_before_next']} "
                  f"first_dead_ep={r['first_dead_epoch']} final={r['dead_final']}")
            print(f"      {ser}")
    return results


if __name__ == "__main__":
    for name in sys.argv[1:]:
        analyse(ROOT / name)
