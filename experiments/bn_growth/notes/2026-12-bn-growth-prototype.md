# BatchNorm growth prototype: results

2026-12-13. A prototype of the BatchNorm part of `2026-12-norm-growth.md`, built in a scratch copy of gromo 118be45b. Nothing was changed in the shared checkout.

> **Update 2026-12-14.** The CIFAR-scale comparison below ("The decisive next experiment") has been run: see `2026-12-bn-growth-cifar.md`. Stale moments (defect 1) were fixed first, in commit 7319c17a. V3 never beat the baseline on final accuracy. It lost 4.35 pt with pre-activation ResNet-18 and Adam, and tied or lost slightly elsewhere. By this note's own criterion, its exactness gains do not justify it. Honest scoring and identity init were not tested separately.
>
> **Update 2026-12-17.** Follow-up runs, reported in `2026-12-bn-growth-cifar.md`, separate the two parts. Identity init (V2) causes all of the loss. Honest scoring (V1) alone changes the chosen amplitude but not accuracy measurably. Identity-init channels added to an already-grown block enter with a small BatchNorm gain and mostly die (133 of 151; nearly all in stage 0 and under eval scoring), and the grown block keeps looking like the best place to grow.
>
> **Update 2026-12-17, round 3.** 34 more runs, also in `2026-12-bn-growth-cifar.md`, locate the harm in the small BatchNorm gain itself. With Adam, identity init with every new channel's gain raised to at least 1, the scale moved to the fan-out so the install stays exact, matches the baseline. Under SGD, identity init causes no stage-0 lock-in, and its free-run cost is within noise. On Adam V3's stage-0-heavy sequence it still costs about 1.8 pt with SGD or with Adam that keeps its optimiser state, and 2.8 pt with the default reset.

**How this was made.** Five agents ran:
- one built a reproduction harness and baseline numbers;
- one implemented three variants behind a switch;
- an independent verifier wrote its own checks;
- a reviewer ran the test suite and reviewed the code;
- a critic checked completeness.

Everything ran in float64 on CPU, with seeds 0 and 1, on small ResNet and VGG models (96 random inputs, hidden width 2) and a 5-feature linear block.

Evidence is in `evidence/bn-proto/`:
- `bn-growth.patch`: about 460 lines of source in 3 files, plus a 508-line test file;
- `bn_growth_harness.py`;
- `test_bn_growth_variants.py`;
- `runs/` (logs and JSON);
- `wf_result.json` (the full reports).

## The variants

- **V1, honest scoring.** `GrowingBatchNorm.extended_forward` normalises the extension per channel, as the grown norm will. It uses batch statistics in train mode or without running statistics, and the new channels' running statistics in eval mode. No buffer is updated.
- **V2, identity init.** The new incoming rows install at unit scale. The new channels get:
  - gain s·√(σ² + ε);
  - bias s·μ;
  - running mean μ;
  - running variance σ².

  Here μ and σ² are the moments of the unit-scale new pre-activation, computed from TINY's statistic S, which includes the bias column. At install, the norm then reproduces s·z, and the amplitude sits after the norm. With ReLU after the norm, gromo's s² convention holds.
- **V3, both.** Scoring normalises the unit-scale extension with the same reference parameters.

## Results

**The baseline problem, reproduced exactly.**
- With `track_running_stats=False`, the ResNet scores 0.8049588495 and installs 0.8046988614 at s = 1. The gap is 46 times the scored gain; all 19 evidence values match.
- In train mode with running statistics, the gap is 25 to 240 times the gain.
- In these toys the new pre-activation's std (0.002–0.014) is below √ε (0.0032). The installed norm therefore *amplifies* the new channels, up to 1/√ε ≈ 316×, rather than shrinking them.

| | Scored vs installed (max gap, s ≤ 2) | Amplitude after a train-mode forward (1 = intact) |
|---|---|---|
| Baseline | 2e-3 in train mode or without running statistics; 2.24 in the block | 59–316× |
| V1 | ≤ 7e-15 in every mode | 59–316× (install unchanged) |
| V2 | exact in eval mode with running statistics; ≤ 2e-5 in train mode | about 1 on the statistics data |
| V3 | ≤ 4e-15 in every mode | about 1 on the statistics data |

**Amplitude survival is only about 1 on the statistics data:**
- 0.85–0.87 on a held-out batch (linear block);
- 0.52–0.72 for ResNet with running statistics in train mode, because the statistics pass runs in eval mode and train-mode upstream norms change the distribution;
- SGD keeps it after one step. Adam at lr 1e-3 erases it at small s, because the new gain is tiny. The baseline is erased as well.

**Other results:**
- Continuing training from s = 1, the perturbation from growth shrinks 9–107× under V2/V3, depending on the setup.
- Continuing from the line-searched s*, the claimed benefit did not replicate in the independent setup.
- The line search keeps the baseline's s* under V2/V3 and changes it under V1.
- Models without BatchNorm are bit-identical to the base, and the switch set to `baseline` reproduces 118be45b's outputs bit for bit.

**Tests:**
- 926 pass on the base.
- Under V3, one expected failure: `TestGrowingBatchNorm2d.test_extended_forward`, which pins the pass-through.
- Its 1d twin passes only by luck: it fails on 18 of 50 seeds.
- The 15 new tests pass.
- The existing suite never reaches the identity-init install through a real container pipeline.

## Defects found

1. **Stale reference moments.** This is the main defect, found by both verifiers.
   - The moments are computed once, when the extension is assigned.
   - `normalize_optimal_updates`, `scale_layer_extension`, `gradmax_normalization` and neuron pairing later rescale the rows in place.
   - The new gain, bias and running variance then describe the wrong weights. Measured amplitudes: 0.33 after a ×3 edit, 1.46 after `normalize_optimal_updates`.
   - The harness numbers are not affected: the ResNet and VGG path never calls those functions.
   - Scored = installed still holds, because both read the same stale moments, so that equality cannot be the correctness test.
   - Fix: store the input moments with S (E[x̃], E[x̃x̃ᵀ], and E[x] for layers without a bias), and compute μ and σ² from the current rows at scoring and at install.
2. **Layers without a bias** (every ResNet first conv): the mean comes from the last stored batch. The variance error reaches 19% for linear layers and about 1% for convs. FullConv2d's fallback is off by 6–22%. The fix in 1 removes this.
3. **The moments hook runs under every variant**, including `baseline`. It casts to float64, which would likely fail on MPS (not checked), and it catches only three exception types.
4. **Zero-padded channels** (`zeros_if_not_enough`) get variance 0, so a gain of s·√ε. Once their rows train away from zero, the norm crushes them. Use gain s when the variance is about 0.
5. **Variance transfer:** if `create_layer_extensions` runs while statistics are held, paired neurons get different gains and pairing stops preserving the function (8.7e-2 vs 4.4e-16).
6. **A post-merge BatchNorm** (DAG nodes; the Demeter cell's "batch" option) silently stays on the baseline behaviour.
7. **Train-mode scoring still updates every non-grown BatchNorm** in the model under all variants: 15 buffers in the ResNet, 9 in the VGG.

These were already in the base, not caused by the patch:
- a second VGG growth raises an assertion;
- `.to(float32)` after `compute_optimal_updates` fails;
- `evaluate_model(use_extended_model=True)` on a GrowingBlock scores the first sample broadcast to the whole batch (1.14183 vs 1.10649).

## The bigger issue the prototype exposed

Amplitude selection is distorted by the non-grown BatchNorms, not only by the grown one.
- gromo scores in eval mode, where the downstream norms use stale running statistics.
- In the ResNet with running statistics, the line search picks s* = 464 (VGG: 1047.6). The eval loss there drops to 0, while the train-mode loss after install (0.812) is worse than before growth (0.805).
- None of the variants touches this. For choosing s, it matters more than V1 or V2.
- Options: score in train mode without updating buffers, or recalibrate the downstream running statistics before scoring.

## What this does and does not show

**It shows:**
- Honest scoring makes scored equal installed in every mode.
- Identity init keeps the line-searched amplitude through a train-mode forward, on the statistics data, at no cost to function preservation at s = 0.

**It does not show that growth gets better.** The toys are in a regime where ε dominates. Training was at most 1 epoch on 96 samples, with no growth schedule and no final accuracy.

**The decisive next experiment:**
1. Fix the moments (defect 1).
2. Add train-mode or recalibrated scoring for the downstream norms.
3. Compare baseline, V3, and V3 with that scoring on a CIFAR-scale ResNet or VGG: several growth events, 3 or more seeds, SGD and Adam, candidate normalisation on.
4. Measure the gap between scored and installed in train mode, amplitude survival on held-out batches, s*, and final accuracy at equal compute.

If V3 does not beat the baseline on final accuracy there, its exactness gains are cosmetic.

**An upstream PR would also need:**
- a real option instead of the environment variable (for example `growth_init="identity"` on GrowingBatchNorm);
- a whats_new entry, since s* changes;
- rewrites of the two pass-through tests;
- an end-to-end container test;
- tests for in-place rescaling;
- buffers or `.to()` handling for the moments;
- docs.
