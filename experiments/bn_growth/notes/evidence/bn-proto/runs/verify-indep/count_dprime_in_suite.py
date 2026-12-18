"""Run the patched unittest suite (default variant) while counting D' installs.

Counts GrowingBatchNorm.grow calls that receive identity-init parameters
(new_weights given) and identity_init_applies() results, per test module.
Usage: python count_dprime_in_suite.py  (cwd = impl-copy, PYTHONPATH = impl-copy/src)
"""
import collections, inspect, os, sys, unittest, warnings
import gromo
from gromo.modules import growing_normalisation as gn
print("gromo.__file__ =", gromo.__file__, "GROMO_BN_GROWTH =", os.environ.get("GROMO_BN_GROWTH"))
counts = collections.Counter()

def caller_test():
    for f in inspect.stack():
        fn = f.filename
        if "/tests/" in fn:
            return os.path.basename(fn)
    return "?"

orig_grow = gn.GrowingBatchNorm.grow
def grow(self, additional_features, new_weights=None, new_biases=None, new_running_mean=None, new_running_var=None):
    key = "grow_identity_init" if new_weights is not None else "grow_default"
    counts[(caller_test(), key)] += 1
    return orig_grow(self, additional_features, new_weights, new_biases, new_running_mean, new_running_var)
gn.GrowingBatchNorm.grow = grow
orig_applies = gn.GrowingBatchNorm.identity_init_applies
def applies(self, *a, **k):
    r = orig_applies(self, *a, **k)
    counts[(caller_test(), f"identity_init_applies={r}")] += 1
    return r
gn.GrowingBatchNorm.identity_init_applies = applies
suite = unittest.defaultTestLoader.discover("tests", top_level_dir=".")
res = unittest.TextTestRunner(verbosity=0, stream=open(os.devnull, "w")).run(suite)
print("ran", res.testsRun, "failures", len(res.failures), "errors", len(res.errors))
for (t, k), v in sorted(counts.items()):
    print(f"  {t:40s} {k:30s} {v}")
