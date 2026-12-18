# Growing through normalisation layers: a principled approach

2026-12-13. A design note for gromo #305 and beyond. Code references are to gromo main 118be45b.

**How this was made.** Eight agents ran: two literature surveys, derivations with float64 torch checks, a map of gromo's code, a design synthesis, two adversarial verifiers and a completeness critic.
- The math verifier re-implemented every numerical check from scratch. It confirmed 30 claims, found 6 partly wrong and could not check 4.
- The literature verifier re-opened the sources. It confirmed 19 claims and found 5 partly wrong.

This note has all of their corrections folded in. Raw outputs and scripts are in `evidence/norm-growth/`. Numbers marked "toy" come from small random networks, not trained models.

## 1. Two problems, one root

A normalisation layer computes statistics over a set of values and divides by them. Growth adds values to that set. That causes two distinct problems.

**Problem 1: statistics shared across channels.** LayerNorm, RMSNorm and GroupNorm average over channels. A new channel changes the mean and the variance applied to the old channels, even when it is zero. The root is the 1/n in the average: growth changes n.
- BatchNorm averages over the batch, not over channels, so it does not have this problem.
- LayerNorm over [C,H,W], as in the Demeter cell and gromo's conv DAG nodes, is the worst case: it couples every channel and every position.

**Problem 2: scale invariance.** A norm removes any scale applied before it to the values it normalises. If new channels are normalised by their own statistics, an amplitude applied before the norm vanishes. This happens with BatchNorm in batch-statistics mode, a new GroupNorm group, or the LayerNorm of a brand-new DAG node.
- gromo applies the growth amplitude s to the new incoming rows, bias included, before the post-layer function, which holds the norm (`growing_module.py:1672-1677`).
- So for those norms, s is erased once s·std ≫ √eps.
- Near zero, the curvature is amplified by about √((var+eps)/eps).

**Where gromo stands today:**
- The norm classes pass the extension around themselves when scoring.
- `grow()` never touches eps, and the DAG LayerNorm has no affine gain.
- GroupNorm defaults to `num_groups = 1` (`growing_normalisation.py:59`). That is LayerNorm over [C,H,W], so gromo's ResNet and VGG "group" option has the worst-case coupling too.
- `GroupNorm.grow()` with G > 1 keeps G, which moves old channels into other groups (toy error 0.88). That is a bug of its own.
- ResNet and VGG default to BatchNorm (`resnet.py:100`, `vgg.py:167`).
- gromo has no RMSNorm.
- The first-order prediction (`activation_gradient`, `growing_module.py:1291-1358`) treats BatchNorm as the identity. It raises a RuntimeError when a GrowingLayerNorm is in the post-layer function.

## 2. The rule

Three parts, each answering one problem:

1. **Score through the norm the installed network will have.** This is #305's option (a). It makes selection honest.
2. **Install new channels at a neutral point**, where they leave the old channels' statistics unchanged. It makes growth function-preserving at s = 0.
3. **Put the amplitude after any norm that sees the new channels alone**: on the new norm gain, or on the outgoing weights. This answers problem 2.

These conditions are sufficient, not necessary. Copies (duplicating channels) and whole new groups are other ways to keep the old statistics.

The point of the rule: (a) alone is honest but not function-preserving, and (b) alone is function-preserving but changes the architecture. With a neutral install, (a) becomes function-preserving wherever a neutral point exists. Option (b) is then needed only where none exists, and even there it can be temporary (section 3, gated statistics).

**The bookkeeping trick, the elegant core.** For RMSNorm, appending zero channels leaves the sum of squares unchanged; only the count n changes. For LayerNorm, appending channels at the per-sample mean leaves both the mean and the sum of squared deviations unchanged; again only the count changes.

So keep the divisor of the second moment fixed at the original count n₀: the RMSNorm becomes x/√(Σx²/n₀ + eps). Nothing changes at install. In the usual parameterisation this is the same as multiplying the old gains by √ρ and eps by ρ, with ρ = n/(n+k) (toy error ≤ 4e-15). The fixed divisor has three advantages:
- parameters and gradients don't change at install, so Adam's moments stay valid;
- it works for norms without an affine gain;
- eps never shrinks.

eps must be included; forgetting it leaves an error of 0.08–0.10 at small activations. This bookkeeping is derived here. The literature uses the gain-and-eps form (LEMON App. D.3).

## 3. Per norm: what is exact, and how

| Norm, as used | Mechanism | Exact at s = 0? | Precedent |
|---|---|---|---|
| **BatchNorm**, train mode or without running statistics (gromo's ResNet/VGG default) | No channel coupling. Score with per-channel normalisation of the extension (a); put s on the new gain and on the outgoing weights | yes | GradMax App. C (zero outgoing weights); Yuan et al. 2023 (running-statistics rescale) |
| **RMSNorm**, any normalised shape | New channels at 0; fixed divisor | yes (≤ 4e-15) | Gesmundo & Maile 2023; LEMON |
| **LayerNorm over channels only** (per token; per position, ConvNeXt-style) | New incoming rows = mean of the old rows on every incoming edge, mean bias on the biased edge; fixed divisor | yes, for Pre-LN, including convs with any padding and stride, and summed edges (≤ 3e-15). Not for Post-LN with per-coordinate gains (3.83; 1.11 even with zero read-in columns) | LEMON's "average expansion" |
| **LayerNorm over [C,H,W]**, and GroupNorm with `num_groups = 1` (Demeter; gromo's DAG conv nodes and "group" option) | k a multiple of C: copies of all channels as base rows. Other k: gated statistics. The mean kernel is only approximate: error ≈ kr/(2C), 10.6% at k = C | copies: yes (2e-16). Other k: no convolution-realisable neutral point was found (not proven impossible) | Shen et al. 2022; HyperCloning; muPscaling (uniform copies) |
| **GroupNorm with a fixed group size** | New channels form whole new groups, with the amplitude after the norm | yes, with widths in steps of the group size. Unequal growth per group with a shared eps breaks it (0.048) | Deep Fusion's per-chunk norm |
| **LayerNorm of a brand-new DAG node** | Amplitude after the norm | yes | — |
| **Any of the above: gated statistics** | New channels enter the mean and variance with weight λ, 0 at growth, annealed to 1, then collapsed to the standard norm | yes at λ = 0 for any shape (≤ 1.3e-15); standard norm at λ = 1 | MSG (ICLR 2024) masks LayerNorm statistics, but also masks the outputs |

Notes on the rows:
- **BatchNorm is the cheapest win and gromo's most common case.** Because it has no channel coupling, normalising the extension per channel in the mode training will use already makes scoring honest and preserving at s = 0. Moving s after the norm then fixes the erasure and the ranking.
  - gromo's `_grow_post_layer_function` calls `grow(k)` only (`growing_module.py:2502-2515`), so there is no path yet to put s on the new gain.
  - New channels get running_mean 0 and running_var 1, which is wrong for eval mode. Setting them from the statistics TINY already collects is derived, not tested.
  - The first train-mode step rescales a new channel by about 1/(s·std).
- **Gated statistics cost the most.** They need:
  - a training-loop hook to step λ, which gromo lacks;
  - a state_dict change;
  - one λ per chunk if a second growth comes before the anneal ends (not designed);
  - unfused kernels during the ramp.

  The function also moves at first order in λ during the anneal. The variant that centres the new channels by λ·μ ("gated centring") is our own construction. MSG silences new outputs with a mask instead. TaperNorm (arXiv 2602.10408, abstract only) is a related published gated-anneal norm.
- **For ResNet and VGG**, a cheaper route than gates is to switch GroupNorm to a fixed group size and grow by whole groups. Warn on `num_groups = 1`.
- **ResNet blocks start with zero hidden channels** (`resnet.py:95`). The first growth of each block is the "all channels new" case, which whole groups plus the amplitude after the norm handle for any k. Only later growths are coupled.

## 4. What it does to selection (TINY)

TINY chooses new neurons from a second-order expansion that is bilinear in the incoming and outgoing weights around zero. A norm in between changes that expansion:
- **RMSNorm with a neutral install.**
  - There is no first-order term.
  - The second order is TINY's bilinear term on features divided by rms(x), plus a quadratic Q in the incoming weights alone.
  - Q is not a small correction: in both toys it dominated (−1.70 vs 0.65; −12.12 vs 0.07). Q < 0 means the norm coupling itself lowers the loss.
  - TINY's SVD is then not the optimum. TINY plus Q is still a closed-form second-order problem, a generalised eigenproblem (derived, not tested).
- **LayerNorm with a neutral install.**
  - The mean shift adds an O(s) term in the incoming weights alone, which dominates TINY's O(s²) term near 0.
  - TINY's (α, ω) pairs have an arbitrary joint sign that the bilinear term ignores but this term does not. So choose each neuron's sign to make the O(s) term lower the loss; it is free.
  - The line search only scans s ≥ 0, and its first-order prediction in γ = s² is wrong when an O(s) term is present.
- **Gated statistics at λ = 0, with gated centring.**
  - The score is exactly TINY's bilinear form with each sample weighted by 1/σ_old(x): S = E[xxᵀ/σ²], N = E[xGᵀ/σ] (toy: 1.44380 vs 1.44380).
  - For SELU this holds one-sided only, like TINY itself.
  - This is the only construction found that keeps TINY exact for every norm shape.
- **BatchNorm with the amplitude after the norm** gives TINY on centred statistics. This was checked for one neuron and only derived for k neurons.
- **New-node LayerNorm or new groups with the amplitude after the norm.** The statistics are per sample, so the objective is not TINY's form. Selection there is open.
- **The no-growth guard** must compare against the plain forward loss. `line_search` includes s = 0 through `extended_forward` (`utils.py:261-310`; `growing_graph_network.py:812-847`), and under (a) with a cross-channel norm that point is not the current network.

The research opportunity: "TINY through normalisation", a selection rule that includes the norm's terms. We found no paper that handles cross-channel norms for few-neuron optimised growth; only GradMax handles BatchNorm. Two web searches are not exhaustive.

## 5. Recommendation for gromo, by value

1. **BatchNorm:** per-channel scoring, then the amplitude after the norm, with a path from `_grow_post_layer_function` to the new gain. This removes the 46× gap in the default ResNet/VGG setting.
   - **Update 2026-12-14 (`2026-12-bn-growth-cifar.md`):** on CIFAR-10, V3 lost 4.35 pt with pre-activation ResNet-18 and Adam, and gained nothing elsewhere. V3 is exactly this combination: per-channel scoring plus the amplitude after the norm. Which part is responsible is untested. Do not make it the default. With running statistics, the baseline is already exact in eval mode, so the 46× gap does not appear there. A zero-width block's stale first BatchNorm is the more useful fix.
   - **Update 2026-12-17:** the follow-up runs in `2026-12-bn-growth-cifar.md` locate the harm in the amplitude after the norm (identity init). Per-channel scoring alone has no measurable effect (3 seeds, Adam, train scoring). New channels added with a tiny BatchNorm gain to a block that already has trained channels mostly die in training; a gain of order 1, as the baseline uses, trains better, at least with Adam. The zero-width BatchNorm fix changes placement but not accuracy detectably, so argue it on correctness.
   - **Update 2026-12-17, round 3 (`2026-12-bn-growth-cifar.md`):** a gain of order 1 is now tested directly. Identity init with the new channels' gain raised to at least 1, and the scale moved to the fan-out, matches the baseline, with Adam. The tiny gain, not the exact install, is what costs accuracy. The stage-0 lock-in it causes needs Adam. Its cost on Adam's stage-0-heavy placement does not; at SGD's own placement the cost is within noise.
   - The 46× was measured in eval mode with `track_running_stats=False`.
   - That the erasure explains it quantitatively is not checked.
2. **#304's joint node pass**, growing the shared norm once with the total k, plus (a) for LayerNorm and GroupNorm, with the guard of section 4.
3. **GroupNorm:**
   - fixed group size with whole groups;
   - fix the reshuffle in `grow()` with G > 1, with a regression test;
   - warn on `num_groups = 1`.
4. **Neutral installs with a fixed divisor:**
   - a new GrowingRMSNorm;
   - a per-position LayerNorm option for conv nodes;
   - a base-row hook so that only the direction, not the mean rows, is scaled by s.
5. **Gated statistics,** as an opt-in for [C,H,W] statistics. This is research-grade.
6. **Solver work:** TINY with the norm terms.

This ordering also resolves #305's (a)/(b) question:
- (a) everywhere, for honesty;
- neutral installs where a neutral point exists;
- the principled form of (b), temporary gates, only where none exists.

A permanent per-chunk norm, (b) proper, keeps some support: in Deep Fusion's T5 experiments it trained better than the joint norm.

## 6. Two settings

**Demeter DAG figures.**
- **For the rerun, keep the method.** A new install rule or a different norm changes what is reproduced.
- Option (a) plus the guard is the smallest honest change, if the rerun uses a gromo with #304 fixed. Label it as a variant.
- Log three losses at every growth step, so the figures report the mismatch: scored, installed at the chosen s, and installed at s = 0.
- The measured #305 gap (1.29543 vs 1.39613) is the end-node expansion [4,16,16] → [8,16,16], with k = C. There, copies as base rows would be exact. That would also change the method, so it is not for the rerun.

**Transformers at scale.**
- In Pre-norm LLaMA- and Qwen3-style blocks, only d_model growth crosses a norm. The MLP hidden width and the heads, with per-head QK-norm, do not (checked in the HF code). So TINY-style neuron growth in MLPs is norm-free.
- For d_model growth, the neutral install is exact:
  - RMSNorm: zero writers into the residual stream and the fixed divisor at every norm; works Pre and Post (3e-15).
  - Pre-LN: mean writers.
- Post-LN with per-coordinate gains is not exact (above). bert2BERT and LOIRE are Post-LN models.
- **LOIRE (ICLR 2025)** states that zero padding preserves LayerNorm. That is false for a standard LayerNorm: 0.15–0.43 in toys.
- **Exceptions:** NormFormer (a LayerNorm over d_ff); OLMo 2's layer-wide QK-norm (the RMS rule applies); head_dim growth (QK-norm and the softmax temperature); depth growth (a new Post-LN block is not the identity, even with a zero branch).
- **Element-wise replacements remove problem 1 by construction:** DyT (CVPR 2025) matches RMSNorm on LLaMA 7B–70B. But:
  - DyT failed to replace BatchNorm in ResNet-50 (68.9% vs 76.2%);
  - its α₀ depends on width, the same 1/n root;
  - it is untested under growth.
- **Width-dependent constants** need the same fixed-n₀ treatment: muP multipliers and 1/√L residual scaling, as well as DyT's α₀.

## 7. Next experiments

1. **BatchNorm in a ResNet.** Reproduce the 46× gap. Check that per-channel scoring removes it, then that the amplitude after the norm fixes the ranking against the line search.
2. **GrowingRMSNorm** against pass-around and plain (a): scored vs installed, preservation at s = 0, then the loss after a short lag.
3. **A linear DAG node with LayerNorm**, after #304: mean base rows and a fixed divisor. Check the O(s) term against its closed form, then the sign choice, then whether the chosen candidate changes.
4. **Demeter features:** measure r, then compare copies (k = C), gates, the mean kernel and per-position LayerNorm, at s = 0 and after 1–2 epochs.
5. **5–10 growth events** with neutral installs: track the effective scale √(n₀/n), which the fixed divisor and the gain rescale both shrink, and the optimiser state. Compare with non-preserving installs (SPARKLING-style).
6. **TINY plus Q** as a generalised eigenproblem against TINY, on RMSNorm toys, then trained nets.

## 8. Verified and not verified

**Verified:**
- Code facts at 118be45b (section 1).
- Every exactness number above, in independent float64 re-implementations.
- The literature mechanisms, re-read in the sources, with these corrections:
  - Net2Net copies through a random mapping, so it is exact only for per-channel BatchNorm, not LayerNorm.
  - Gesmundo & Maile released code that tests preservation, and their norm has no eps.
  - MSG's 101B result is evidence for MSG-derived growth, not for a masked-LayerNorm ramp at that scale.
  - SPARKLING's runs are 0.45–1.5B active-parameter MoE.
  - Unlu's results are mixed, and exact-copy starts often win.

**Not verified:**
- The #305 numbers, which come from earlier evidence on fork pins.
- Training dynamics after any install, and the optimiser state.
- That no convolution can realise a neutral point for [C,H,W] with k < C.
- The k-neuron centred TINY, and TINY plus Q.
- The running-statistics initialisation from TINY's statistics.
- DyT under growth.
- All line-count estimates, which are in `evidence/norm-growth/note-raw.md`.
