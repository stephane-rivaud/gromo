"""Run gromo's unittest suite and count which GrowingBatchNorm growth paths it exercises.

Wraps GrowingBatchNorm.grow (identity-init kwargs or default) and
GrowingBatchNorm.extended_forward (with/without extension_scale), per test module.
Run from the snapshot root with PYTHONPATH=<snapshot>/src.
"""
import collections
import inspect
import sys
import unittest

import gromo
from gromo.modules.growing_normalisation import GrowingBatchNorm, bn_growth_variant

print("gromo.__file__ =", gromo.__file__, "variant =", bn_growth_variant())
counts = collections.defaultdict(collections.Counter)


def caller_test_module():
    for frame in inspect.stack():
        name = frame.frame.f_globals.get("__name__", "")
        if name.startswith("tests."):
            return name
    return "?"


original_grow = GrowingBatchNorm.grow
original_extended_forward = GrowingBatchNorm.extended_forward


def grow(self, additional_features, *args, **kwargs):
    counts[caller_test_module()]["grow_identity" if kwargs.get("new_running_var") is not None or kwargs.get("new_weights") is not None else "grow_default"] += 1
    return original_grow(self, additional_features, *args, **kwargs)


def extended_forward(self, x, x_ext, *args, **kwargs):
    if x_ext is not None:
        counts[caller_test_module()]["ext_fwd_with_scale" if kwargs.get("extension_scale") is not None else "ext_fwd_prescaled"] += 1
    return original_extended_forward(self, x, x_ext, *args, **kwargs)


GrowingBatchNorm.grow = grow
GrowingBatchNorm.extended_forward = extended_forward
suite = unittest.defaultTestLoader.discover("tests", top_level_dir=".")
result = unittest.TextTestRunner(verbosity=0, stream=open("/dev/null", "w")).run(suite)
print(f"ran {result.testsRun}, failures {len(result.failures)}, errors {len(result.errors)}")
for module, counter in sorted(counts.items()):
    print(f"{module:45s} {dict(counter)}")
