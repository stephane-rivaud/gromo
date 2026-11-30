# gromo.lite and the v1 bugs filed in November 2026

Twelve v1 bugs were filed upstream as [growingnet/gromo#304](https://github.com/growingnet/gromo/issues/304) to [#315](https://github.com/growingnet/gromo/issues/315); [#316](https://github.com/growingnet/gromo/issues/316) tracks their fix order, decisions and release. They are fixed in v1 first; gromo.lite never gets a lite-only fix. For each bug, gromo.lite gets a regression test that runs the bug's scenario and compares the result with fixed v1 (or with an analytic oracle).

This file tracks that work, so the upstream issues and PRs do not need to mention gromo.lite.

## Rules

- **Fixed v1 is the reference.** The reference is v1 after the fix PRs merge. Unfixed v1 (0.2.0, or main at 75572488) is never a reference for gromo.lite.
- **Shared code is fixed once, upstream.** gromo.lite calls v1's `optimal_delta`, so #310 is fixed there and picked up by rebasing. A parity test cannot catch a bug in shared code, because both sides run it, so the #310 test compares with an analytic oracle (the minimum-norm delta).
- **Equivalence before benchmarks.**
  - A feature counts as ported only when its equivalence tests pass against fixed v1: the v1-comparison tests in `tests/test_lite*.py` (`test_lite.py`, `test_lite_growing_block_loops.py`, `test_lite_natural_gradient_invariance.py`), the upstream end-to-end DAG growth-step test (not pushed yet), and the tests below.
  - Accuracy, size and time comparisons come after that. Run both libraries on the same seeds, data order and growth schedule, and report each result with the design differences that were active.
- **Design differences are ablations.** Measure each deliberate difference on its own against fixed v1, never folded into an end-to-end comparison (table below).
- **Keep upstream links one-way.**
  - Upstream issues and PRs do not mention gromo.lite.
  - In this branch, link upstream issues only from this file.
  - Do not reference them in commit messages (`#304`, `growingnet/gromo#304` or the issue URL): once pushed, such a commit can show up in the upstream issue's timeline. A link inside a committed file, as here, does not.

## Status per upstream issue

"Today" means the branch at 6d5154b2. The test names are proposals.

| Upstream issue | Bug | gromo.lite today | Regression test (proposed) | Can be checked after | Done |
|---|---|---|---|---|---|
| [#304](https://github.com/growingnet/gromo/issues/304) | Scoring DAG node candidates removes the live node LayerNorm. Two related bugs: the shared node norm grows once per incoming edge, and the extension goes through the node LayerNorm. | Not affected: no DAG support yet, and candidates are scored on deep copies, so scoring cannot touch the live model. | `test_lite_dag_scoring_leaves_live_model_unchanged`, `test_lite_shared_node_norm_widened_once`, `test_lite_extension_through_node_norm` | the #304 fix; the DAG port; LayerNorm widening | [ ] |
| [#305](https://github.com/growingnet/gromo/issues/305) | Growth through a norm scores a network that is never installed: GroupNorm in ResNet and VGG (live today), and a DAG node LayerNorm (once #304 is fixed). | Avoided by construction: it scores the grown copy it installs. LayerNorm and GroupNorm widening do not exist yet (`widen_norm` handles BatchNorm only), and the #305 decision decides how they will work. | `test_lite_scored_candidate_is_installed` (every scenario of the end-to-end test, LayerNorm included, plus a GroupNorm site as in ResNet and VGG) | the #305 decision and fix; for the end-to-end scenarios: the end-to-end test, the DAG port and LayerNorm widening; for the GroupNorm site: GroupNorm widening | [ ] |
| [#306](https://github.com/growingnet/gromo/issues/306) | DAG merge statistics are on the batch-mean scale (deltas and bottleneck 1/B, decrease 1/B²). | Not affected at its current (non-DAG) sites. `collect` expects a sum-reduced loss but does not check it. | `test_lite_loss_scale_contract`, `test_lite_merge_moments_match_fixed_v1` | the #306 fix; the DAG port, for the merge test | [ ] |
| [#307](https://github.com/growingnet/gromo/issues/307) | The DAG fit of new units is scale-invariant, so their installed size is arbitrary. | Not affected at its current sites: statistics-based proposals are computed in closed form, with no iterative fit, so their size does not depend on an initialisation or an optimiser. The DAG port will fit new units in closed form; the #307 decision sets whether that matches v1 or is measured as an ablation. | `test_lite_new_unit_fit_is_scale_equivariant` | the #307 decision and fix; the DAG port | [ ] |
| [#308](https://github.com/growingnet/gromo/issues/308) | Conv growth rebuilds S/M with the wrong shapes. | Not affected: statistics are collected fresh each time, and surgery returns new modules. | `test_lite_conv_moments_after_repeated_growth` (3 growths, bias on and off) | the #308 fix | [ ] |
| [#309](https://github.com/growingnet/gromo/issues/309) | A stale `bordering_weight` cache in restricted-conv chains, after the middle conv's input grows or is pruned. | Not affected: no cache outlives a statistics collection, and there is no pruning yet. | `test_lite_chained_conv_sites_after_input_growth` (3-conv chain, schedules B,A,B and A,B,A,B; add a pruning case when pruning is ported) | the #308 and #309 fixes | [ ] |
| [#310](https://github.com/growingnet/gromo/issues/310) | `optimal_delta` returns a noise-inflated delta on a numerically singular S (or empirical-Fisher E). | **Affected**: the natural-gradient solve calls `optimal_delta`, also with `use_fisher=True`. The upstream fix is picked up by rebasing. | `test_lite_natural_gradient_rank_deficient_s` (minimum-norm delta on rank-deficient S, and with `use_fisher=True` on a cross-entropy head's rank-deficient E; full-rank S unchanged) | the #310 fix | [ ] |
| [#311](https://github.com/growingnet/gromo/issues/311) | `compute_BIC` prefers the higher loss. | Not affected: no BIC or candidate selection yet. | `test_lite_bic_prefers_lower_loss` | the #311 fix and decision; the BIC port | [ ] |
| [#312](https://github.com/growingnet/gromo/issues/312) | Growth with `amplitude_factor=True` crashes, and the amplitude search leaves the last probe installed. | Not affected: no `find_amplitude_factor`, and candidates are scored on copies. | `test_lite_gamma_search_installs_minimizer` | the #312 fix; the DAG port, with a γ search | [ ] |
| [#313](https://github.com/growingnet/gromo/issues/313) | Choosing a NEW_NODE between two unlinked nodes crashes. | Not affected: no DAG support yet. | `test_lite_one_hop_new_node_without_direct_edge` | the #313 fix; the DAG port | [ ] |
| [#314](https://github.com/growingnet/gromo/issues/314) | NEW_EDGE crashes with `use_bias=False`. | Not affected: every bias decision follows the module's own bias. | `test_lite_new_edge_without_bias` | the #314 fix; the DAG port | [ ] |
| [#315](https://github.com/growingnet/gromo/issues/315) | Expanding all candidates on a DAG with parallel nodes creates a cycle. | Not affected yet: no DAG support, and the DAG port will score candidates on copies. | `test_lite_parallel_nodes_score_every_candidate` | the #315 fix; the DAG port | [ ] |

Already covered at non-DAG sites (#314): `test_layers_without_bias_grow_without_bias_column` (bias-free linear layers). The repeated-growth and chained-conv scenarios for #308 and #309 were checked with one-off scripts; they still need to become tests.

## Upstream decisions that also decide gromo.lite

- **#305: scoring through a LayerNorm or GroupNorm.** The chosen option sets how gromo.lite widens LayerNorm and GroupNorm.
- **#307: fitting new DAG units.** If option (a) is chosen (a closed-form least-squares fit), v1 and gromo.lite fit new units the same way. Otherwise gromo.lite's closed-form fit is a deliberate difference, measured as an ablation.
- **#310: singular-S policy.** gromo.lite inherits the shared fix, but the #310 test expects what the recommended option (A) gives: the minimum-norm delta on a rank-deficient S (or E), and full-rank S unchanged. Update the test if another option or threshold is chosen.
- **#315: candidates on a DAG with parallel nodes.** If v1 scores each candidate on its own copy of the DAG, v1 and the gromo.lite DAG port score the same candidates. If v1 instead never expands a candidate whose reverse is already expanded, the port's larger candidate set is a deliberate difference, measured as an ablation, and `test_lite_parallel_nodes_score_every_candidate` compares only the candidates v1 scores.

## Design differences, measured as ablations against fixed v1

| Difference | v1 | gromo.lite | Expected gap after the v1 fixes | Measured by |
|---|---|---|---|---|
| Candidate scoring | `extended_forward` on the live model | evaluate a grown deep copy | none with #305 option (a), apart from the eps term the installed BatchNorm applies to new channels (at most 7.3e-8 in #305's float64 ResNet and VGG runs); with option (c), the gap is the #305 mismatch itself | `test_lite_scored_candidate_is_installed` on every end-to-end scenario, on a GroupNorm site and on a BatchNorm site |
| New-unit fit (DAG) | AdamW on `bottleneck_loss`, or the #307 option | closed form from the moments | none with #307 option (a); otherwise run gromo.lite with v1's fit vs with the closed form, on the same seeds | the scenarios of the upstream end-to-end DAG growth-step test; a fit-vs-least-squares test |
| Statistics storage | one `TensorStatistic` per moment, each with its own sum and sample count | one `Moments` per site: sums with a shared sample count | none (float rounding only) | the v1-vs-lite S/M tests; a test that merges statistics from two data shards |
| Hooks vs module subclasses | growing-module classes | hooks on plain `nn.Module`s | none | the v1-comparison tests in `tests/test_lite*.py` |

## Keeping this file current

- **New upstream issue.** When another v1 bug is filed upstream, add a row with the plain-language bug, the gromo.lite status and a proposed test. Do not list bugs here before they are filed upstream.
- **Upstream fix merged.**
  - Rebase gromo.lite so that the v1-comparison tests in `tests/test_lite*.py` compare against fixed v1.
  - Write or enable the row's test once everything in its "Can be checked after" cell is in place, and tick Done once it passes.
- **Another prerequisite landed** (such as the DAG port, a norm widening, a γ search, a BIC port or the upstream end-to-end test). Check the open rows again, and write the test of each row whose "Can be checked after" cell is now complete (for #305, each part once its own prerequisites are in place).
- **Upstream decision taken (#305, #307, #310, #315).** Record the chosen option in the decisions section, update the ablation table (the expected gap, or a new row if the option creates a deliberate difference, as #315's second option would), and adapt the row's test if the option changes what it expects.
