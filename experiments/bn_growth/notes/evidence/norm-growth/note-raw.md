# Normalisation layers during growth: a design note for #305

gromo main at 118be45b, 2026-12-13. "Measured" means a float64 toy check from the inputs. "Prototype" means a script run against an archived gromo. Line counts are estimates.

## 1. The principle

A norm computes statistics over a set of elements and divides by them. Width growth adds elements to that set. Two invariances cause the trouble.

- **Statistics shared across channels** (LayerNorm, RMSNorm, GroupNorm). New channels change the statistics applied to old channels, even when the new channels are zero. This is #305's s = 0 gap (1.29543 vs 1.39613, from earlier evidence, not reproduced). BatchNorm shares statistics across samples, not channels, so it escapes this.
- **Scale invariance of what is normalised.** When new channels are normalised by their own statistics (BatchNorm in train mode, a new GroupNorm group, a brand-new DAG node's LayerNorm), an amplitude applied before the norm vanishes. gromo puts s on the new incoming rows, bias included, before the norm (growing_module.py:1672-1677). Once s·std ≫ sqrt(eps), s is erased. Below that, the curvature is amplified by 1/sqrt(eps). This mechanism explains the 46x BatchNorm gap.

At s = 0, growth through a norm preserves the function only if both of these hold:
1. Old channels see the same statistics. Either new channels start at a value *neutral* for the statistic (zero for RMSNorm, the per-sample mean for LayerNorm) and a known factor is absorbed by gain and eps, or the statistic ignores them for a while.
2. New channels output zero after the norm, or have zero outgoing weights.

Honest selection also requires scoring through the installed norm, with the amplitude placed where the norm cannot erase it.

The root of point 1 is the 1/n in the mean. Suppose the count is fixed when the norm is built: g̃·x/sqrt(Σx² + ε̃), with g̃ = g·sqrt(n₀) and ε̃ = n₀·eps. Then appending zeros (RMSNorm) or mean-valued channels (LayerNorm on centred x) changes nothing. In the usual parameterisation this means old gains × sqrt(ρ) and eps × ρ, with ρ = n/(n+k) (checked to 1e-16).

## 2. The toolbox

### A. Neutral-point install with gain/eps bookkeeping
- **Idea.**
  - RMSNorm: new channels at 0, which gromo already installs at s = 0. Old gains × sqrt(ρ), eps × ρ.
  - LayerNorm over channels only: new channels at the old channels' per-sample mean, with the same bookkeeping. On every incoming edge the new rows are the mean of the old rows, and the biased edge also gets the mean bias. New outputs are then 0.
- **Exactness.** Measured ≤ 3e-15 for RMSNorm over any shape. For LayerNorm, only per token or per position (convs and summed edges included). Conditions:
  - A gain is needed. gromo's DAG LayerNorm is non-affine, so it needs a scale buffer. Without one, a uniform 1/sqrt(ρ) error remains, and SELU stops downstream layers from absorbing it.
  - eps must be explicit and rescaled. torch RMSNorm's eps=None means machine eps.
  - Base rows must come from the post-delta rows (untested).

  Pruning cannot be compensated exactly. Gains drift by sqrt(n₀/n_T) over repeated growth.
- **Cost.**
  - GrowingRMSNorm: about 90-120 lines plus tests. A prototype ran through gromo's sequential path with no library change. Scored vs installed was ≤ 1.2e-7. The change at s = 0 was 2.4e-7, against 0.319 without compensation.
  - LayerNorm: about 60 lines plus 40-80 for a base-row install hook. The hook is needed because today the extension's weight and bias are both scaled by s. The prototype, with base rows added by hand, gave 4.8e-7 (scored vs installed) and 2.7e-7 (change at s = 0).
- **Selection.**
  - RMSNorm: no first-order term. The second-order term is TINY's bilinear term on features rescaled by 1/rms(x), plus a quadratic in α alone. TINY's SVD is then no longer the exact optimiser.
  - LayerNorm: the mean shift adds an O(s) term in α alone, which dominates TINY's O(s²) term near 0. Removing it needs new directions that sum to zero. That loses one direction and is impossible for k = 1.
- **Precedent.** LEMON (ICLR 2024); Gesmundo and Maile 2023 (RMSNorm, theory only). LOIRE (ICLR 2025) claims zero padding is exact through LayerNorm. That is false for a standard LayerNorm (0.15 measured).

### B. Gated statistics
- **Idea.** New channels enter the statistics with weight λ, a fade-in of the statistics. λ is 0 at growth and is annealed to 1 during training; the norm is then collapsed to the standard one. With "gated centring" (centring new channels by λ·μ_λ), new channels output 0 at zero amplitude.
- **Exactness.** At λ = 0 it is exact for any shape, including LayerNorm over [C,H,W] and GroupNorm (≤ 1.3e-15). At λ = 1 it is the standard norm. In between, the norm is a weighted variant, and the function moves at first order in λ during the anneal.
- **Cost.** About 150-250 lines in the norms, plus 30-60 for a container method that steps and collapses the gates. It also needs a training-loop hook that gromo lacks, changes the state_dict, and loses fused kernels during the ramp.
- **Selection.** With gated centring the score is exactly TINY's bilinear form, with each sample weighted by 1/σ_old(x): S = E[xxᵀ/σ²], N = E[xGᵀ/σ]. No other construction here keeps TINY exact for every norm shape. Without gated centring, an O(s) term in ω alone appears.
- **Precedent.** MSG (ICLR 2024) ramps mask-weighted LayerNorm statistics linearly; 500 steps or more were enough. Growth from 16B to 101B is reported in MSG's appendix (the FLM paper itself was not checked).

### C. Whole new groups
- **Idea and exactness.** GroupNorm at constant group size: new channels form new groups, via grow(k, new_num_groups=G + k/c). Exact for any new values, but widths are quantised. With gromo's default num_groups = 1, only doubling is possible. Today, grow() with G > 1 keeps num_groups, which moves old channels into other groups (1.79 measured).
- **Cost.** About 50-100 lines, plus rounding of neuron counts.
- **Selection.** New groups are scale-invariant, so C also needs D.
- **Precedent.** Deep Fusion's per-chunk norm, which is #305's option (b).

### D. Amplitude after the norm
- **Idea.** Where new channels are normalised alone, install the incoming rows at unit scale. Put s on the new norm gain, or on the outgoing weights when there is no gain.
- **Exactness.** Exact at 0 and linear in s (6.7e-16).
- **Cost.** About 80-180 lines. The norm must know s. The uniform s/s² convention breaks, so first_order_improvement no longer predicts the curve.
- **Selection.** BatchNorm with gain s gives TINY on centred statistics (checked for one neuron; derived only for k neurons). With s on the incoming side, as today, the toy curvature at 0 is 572 instead of 7.2.
- **Precedent.** GradMax App. C (zero outgoing weights with BatchNorm); PGGAN fade-in.
- **Limit.** A linear DAG node with k = 1 and LayerNorm is dead whatever the amplitude.

### E. Joint scoring with a no-growth guard (option (a))
- **Exactness.** Honest, but on its own not function-preserving at s = 0 for cross-channel norms (0.83 in the LayerNorm prototype). TINY then expands around the wrong network.
- **Cost.**
  - a few lines per norm class;
  - 3 lines in GrowingBlock;
  - +6 lines in the DAG node pass, on top of #304's fix;
  - a guard of about 15 lines (unwritten).

  A to D all need this joint call: it is the substrate, not an alternative.
- **Precedent.** Methods that accept the gap:
  - bert2BERT: loss 1.70 vs 1.67 at 1.5x.
  - SPARKLING (ICML 2026): RMS preserved in expectation.
  - LAG and Unlu: selection after a short lag beats preservation at initialisation.

### F. Copies
Uniform duplication (Net2Net, HyperCloning, muPscaling) leaves cross-channel statistics unchanged. For joint [C,H,W] statistics it needs k ≥ C. That is splitting, not optimised few-neuron growth.

### G. Change the norm
- **RMSNorm.** The strongest evidence at scale (LLaMA up to 65B). O(s²) coupling. Exact with A.
- **Per-position (ConvNeXt-style) LayerNorm for convs.** Exact with A.
- **BatchNorm.** No channel coupling. Needs D, and is poor at small batch.
- **DyT.** Element-wise, so the problem disappears. One paper shows it matching RMSNorm on LLaMA 7B-70B. It fails to replace BatchNorm in ResNet-50 (68.9% vs 76.2%), and its width-dependent α₀ is untested under growth.
- **Fold LayerNorm's centring into upstream layers** (Pre-RMSNorm, CBWC). This leaves an RMSNorm.

## 3. Recommendation

**General rule: score through the joint norm, install at the neutral point.**
- Scoring always passes the extension through the norm the installed network will have (E).
- Each norm's grow() places new channels at its neutral point and applies the bookkeeping, so the network at s = 0 is exactly the pre-growth network.
- The no-growth guard stays as insurance.

| Norm and placement | Mechanism | Exact at s = 0 |
|---|---|---|
| RMSNorm, any shape | A (zeros) | yes |
| LayerNorm over channels (per token or per position) | A (mean base rows) | yes |
| BatchNorm, train mode or no running statistics | D | yes |
| BatchNorm, eval | current pass-through (off by 5e-6) | yes, but training resumes in train mode |
| New DAG node, new GroupNorm groups | D (+ C) | yes |
| GroupNorm, fixed group size | C | yes, quantised |
| LayerNorm over [C,H,W]; GroupNorm with fixed G (incl. default num_groups = 1) | B, or change the norm | only with B |
| anything else | (c): warn | no |

This removes the (a)/(b) dilemma. Option (a) is needed for honesty everywhere, and with a neutral install it no longer costs function preservation, except for the [C,H,W] norms. Option (b) is needed only for those. Its principled form is temporary: the gates are annealed back to the standard norm, so the final architecture is unchanged.

Under A, TINY's directions are approximations because of the α-only term, plus the mean term for LayerNorm. Joint scoring still measures the true loss, so the choice of s and the decision to accept stay honest. Where exact TINY matters, use B with gated centring, or D for BatchNorm.

Not covered:
- prune;
- optimiser state under repeated rescaling (unstudied);
- non-affine norms, which need a buffer (a state_dict change);
- unequal GroupNorm growth with a single shared eps;
- head_dim growth.

Order of work:
1. #304: the joint node pass, and growing the shared norm once with the total k. Per in-edge, the compensation would use the wrong k.
2. E.
3. GrowingRMSNorm.
4. D.
5. LayerNorm base rows.
6. B.

## 4. Consequences

### (i) Demeter DAG figures
The end node is Sequential(norm, SELU, AvgPool). The norm is a non-affine LayerNorm over [C,H,W] or an affine BatchNorm2d. The LayerNorm case is the hardest: it has no neutral point for k < C and no gain. The example [4,16,16] → [8,16,16] is k = C, where plain duplication would be exact, but that is not the TINY method.

**For the rerun.** Changing the norm or the install rule changes the method being reproduced, so keep both. Instead:
1. Establish what the original path did. Whether InterMergeExpansion on the end node went through #304's norm removal was read in the code, not run.
2. At each growth step, log the scored loss, the installed loss at the chosen s, and the installed loss at s = 0, so the figures report the size of the mismatch.

If the rerun must use a gromo with #304 fixed, option (a) plus the guard is the smallest honest change. Label it as a variant.

**For gromo next.** Offer per-position LayerNorm or RMSNorm over C as the node norm, with A (exact in conv toys). Offer B for users who need [C,H,W] statistics. One approximation is worth measuring: mean kernels plus a sqrt(ρ) buffer. It leaves about 0.1% relative RMS error on features of a small trained net (r ≈ 0.01) and about 3% on random features. It is untested on real Demeter features.

### (ii) Transformers at scale
In Pre-LN and Post-LN blocks, only d_model goes through a norm. In LLaMA- and Qwen3-style blocks, neither the MLP hidden width nor the head count (with per-head QK-norm) crosses a norm (HF code checked). TINY/GradMax neuron growth there avoids the problem. The norms in gromo's transformer, mixer, ViT and residual-MLP containers act on dimensions that do not grow (checked).

d_model growth needs A at every norm:
- RMSNorm: every writer gives zero new coordinates, and every norm gets the sqrt(ρ)/ρ rescale.
- LayerNorm: writers give mean-valued new coordinates.

This was exact in a toy with three residual MLP blocks (2.7e-15). LEMON is a precedent.

Exceptions:
- NormFormer: LayerNorm over d_ff.
- OLMo 2: one QK RMSNorm over all heads, so the RMS rule applies.
- head_dim growth: QK-norm plus the softmax temperature.

RMSNorm couples at second order, so the dominant LLM norm is also the friendliest for growth. SPARKLING argues that exact preservation is unnecessary at that scale; this is untested for gromo.

## 5. What to test next
1. GrowingRMSNorm against pass-around and plain joint scoring. Check scored = installed and preservation at s = 0, then the loss after a short lag.
2. A DAG linear LayerNorm node with a buffer and mean base rows (after #304). Check the first-order mean term against its prediction, and whether the chosen candidate changes.
3. Demeter features. Measure r, then compare mean kernels + buffer, gates, and per-position LayerNorm, at s = 0 and after 1-2 epochs.
4. BatchNorm without running statistics. Reproduce the 46x gap, check that D removes it, and check that the centred-TINY ranking matches the line search.
5. 5-10 growth steps with A. Track gain drift and the Adam moments, against SPARKLING-style non-preserving installs.
6. A regression test for GroupNorm grow() with G > 1.

## 6. Verified vs not verified

**Verified.**
- Code at 118be45b:
  - s scales the new incoming rows (bias included) before the norm, both when scoring (1672-1677) and when installing (2485-2492);
  - s scales the outgoing columns, and s² scales the deltas;
  - the norms pass the extension around themselves, and grow() never changes eps;
  - the DAG LayerNorm is non-affine;
  - gromo has no RMSNorm;
  - GroupNorm defaults to num_groups = 1, and with G > 1, grow() reassigns old channels.
- The section-2 identities and coupling orders, in float64 toys.
- Both prototypes (LayerNorm base rows added by hand).
- The literature mechanisms, read in the primary sources.

**Not verified.**
- The #305 numbers (1.29543 vs 1.39613; 46x) and the line counts.
- The InterMergeExpansion/Demeter path.
- Training dynamics, and the interaction with the optimiser, after any install.
- "No neutral point for LayerNorm over [C,H,W]": this rests on a derivation plus numerical fits, not a proof.
- That gromo's TINY statistics ignore the norm (inferred).
- The k-neuron centred TINY.
- The order of delta and extension in sequential containers.
- DyT under growth.
- LOIRE's code.

No paper handles norms for few-neuron optimised growth, so this recommendation is a synthesis of the inputs, not a published method.

Scripts behind the measured numbers:
- /private/tmp/claude-1188235592/s/874500987710/scratchpad/norm-growth/math/ (run_all.log)
- /private/tmp/claude-1188235592/s/874500987710/scratchpad/norm-growth/feasibility-map/ (checks.py, checks2.py, rms_proto.py, ln_proto.py)
- /private/tmp/claude-1188235592/s/874500987710/scratchpad/norm-growth/lit-survey/scripts/
- /private/tmp/claude-1188235592/s/874500987710/scratchpad/norm-growth/norm-options-survey/code/