import sys, math, collections
sys.path.insert(0, "/private/tmp/claude-1188235592/s/874500987710/scratchpad/bn-cifar/gromo/experiments/bn_growth")
import cifar_growth as cg

configs = cg.followup_configurations()
print("count", len(configs))
names = []
for index in range(len(configs)):
    a = cg.parse_arguments(["--followup-index", str(index)])
    names.append(cg.run_name(a))
dups = [n for n, c in collections.Counter(names).items() if c > 1]
print("duplicate names:", dups)
for index in range(153, len(configs)):
    a = cg.parse_arguments(["--followup-index", str(index)])
    print(index, names[index], a.select_by, a.held_out_search, a.line_search_all, a.optimizer, a.variant, a.seed, a.stop_after_epoch, a.force_from_run, a.force_layers, a.scoring, a.adam_lr, a.epochs)
# leak tests
for extra in (["--select-by", "drop-train"], ["--held-out-search", "--line-search-all"]):
    for index in (0, 1, 72, 93, 153):
        a = cg.parse_arguments(["--followup-index", str(index)] + extra)
        assert a.select_by == "score" and not a.held_out_search, (index, extra)
print("no leak of --select-by/--held-out-search into earlier indices")
# cmd-line leak into B6 indices
a = cg.parse_arguments(["--followup-index", "159", "--force-layers", "0,0"])
print("159 + --force-layers:", a.force_layers, a.select_by)
a = cg.parse_arguments(["--followup-index", "159", "--force-source-dir", "/x"])
print("159 + --force-source-dir ok", a.force_source_dir)
a = cg.parse_arguments(["--followup-index", "159", "--smoke"])
print("159 smoke", a.epochs, a.stop_after_epoch, a.held_out_search)
a = cg.parse_arguments(["--followup-index", "171", "--smoke"])
print("171 smoke", a.epochs, a.stop_after_epoch, a.held_out_search, cg.run_name(a))
for argv in (["--select-by", "drop-train"], ["--select-by", "drop-train", "--line-search-all", "--variant", "V2"],
             ["--held-out-search"], ["--select-by", "drop-eval", "--line-search-all", "--force-layers", "0"]):
    try:
        cg.parse_arguments(argv)
        print("accepted", argv)
    except SystemExit:
        print("rejected", argv)
a = cg.parse_arguments(["--select-by", "drop-eval", "--line-search-all", "--variant", "V2"])
print("V2 drop-eval accepted", a.held_out_search, cg.run_name(a))
