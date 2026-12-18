# BatchNorm growth on CIFAR-10: results

2026-12-14. This is the CIFAR-scale experiment that `2026-12-bn-growth-prototype.md` called decisive. It compares the BatchNorm prototype's V3 (honest scoring plus identity init) with gromo's current behaviour, on 48 runs on margaret.

> **Update 2026-12-17.** 38 follow-up runs on one GPU type answer most of the open questions (section "Follow-up runs"). Whether the effect is specific to Adam (hypothesis c) remains untested. **Round 3:** tested; see the next update.
> - Identity init causes all of V3's loss; honest scoring alone has no measurable effect on final accuracy.
> - Both the stage-0 lock-in and the install itself cost accuracy, the lock-in more.
> - Part of the mechanism: most identity-init channels added to an already-grown block enter with a tiny BatchNorm gain and die (133 of 151). The install raises the training loss already at epoch 4, before any regrowth, so dead channels are not shown to be the whole cost. **Round 3:** they are not; regrowths kept alive by a floor, by kept Adam state or under SGD still cost 1.3–1.8 pt.
> - The zero-width BatchNorm fix changes placement but not accuracy detectably, and does not rescue V3.
>
> Statements below that the follow-up corrects are marked **Corrected 2026-12-17**.

> **Update 2026-12-17, round 3.** 34 more runs test SGD, Adam without the optimiser reset, and gain floors (section "Round 3").
> - With Adam, a BatchNorm gain of 1 at install removes V3's loss to within noise. gf1 keeps identity init exact but raises every new channel's gain to at least 1, moving the scale to the fan-out. It matches the baseline within 0.2 pt, in free runs and on V3's layer sequence.
> - Hypothesis (c) splits.
>   - The stage-0 lock-in needs Adam, but not its state reset. Under SGD there is no lock-in, and V3's free-run cost is within noise.
>   - On Adam V3's stage-0-heavy sequence, identity init still costs about 1.8 pt with SGD or with Adam that keeps its state, and 2.8 pt with Adam's reset.
> - Keeping Adam's state stops identity-init regrowths from switching off, and recovers about 1.2 pt for V3 on V3's sequence (2.4 pt free, where placement also changes). They stay small, and the lock-in stays. It does not change the baseline.
> - Dead channels are not the whole install cost: kept alive, small regrowths still cost 1.3–1.8 pt.
>
> Statements below that round 3 changes are marked **Round 3**.

> **Update 2026-12-18, round 4.** 72 short probes and 9 full runs (section "Round 4").
> - TINY's score barely tracks the realised loss drop. The best-scored layer gives the best immediate eval-mode drop at 16% of events (stage A and full runs), close to the 12.5% of a random layer. This holds with gain-1 installs and at the baseline's first growth, not only for V3. The train-mode drop is tracked somewhat better: 25% in the full runs, and in stage A 35% under SGD (8% under Adam).
> - The stage-0 lock-in is a selection artefact: Adam V3 scores stage 0 2.4–3.4× ahead at events 1–3 while the drop there is equal or smaller. Adam's event-0 score lead (3.2–3.6), shared by every Adam arm, shrinks to 0.59–1.06 in the eval-mode drop.
> - Under kept-state Adam and SGD, a block's next growth at large s* (1–2) kills its previous tiny-gain regrowth: the update of existing weights multiplies its fan-out by 17–170. Protection keeps it alive, with no consistent accuracy difference at epoch 8. With Adam's reset, most regrowths die before that growth.
> - On V3's sequence, a gain-1 first install or gain-1 regrowths each end the lock-in. Tiny regrowths carry most of the cost (−1.78 ± 0.58 pt), and they contribute nothing at the end of training.
> - gf1 generalises to SGD (it recovers 0.82–1.09 of the install cost). The event-0 lead depends on optimiser and learning rate together.
> - B4, SGD at lr 0.005 (6 more full runs): V3's lock-in is short (3–5 stage-0 events, not the 6 or more predicted), but V3 still loses 3.2–3.8 pt to the baseline, against −0.6 ± 1.0 pt at lr 0.05. The cost starts with the first install, and V3's 42 S2B0 regrowths stay at tiny gain.
> - B6, growing the layer with the largest realised drop instead of the best score (12 more full runs): in train mode, V3's lock-in disappears (1/0/0 stage-0 events) and V3 gains 4.9 ± 2.0 pt, but it grows a larger network (+21% to +171% parameters), and it still ends 0.84 ± 0.74 pt below gain-1 installs. For the baseline, drop selection moves accuracy by under 1 pt in either mode. Gain-1 installs remain the recommendation.
>
> Statements below that round 4 changes are marked **Round 4**.

**How this was made.**
- The code is branch `proto/bn-growth` on the fork `stephane-rivaud/gromo`:
  - commits 1c0dbf45 for 45 runs and 6cd02d36 for 3 reruns;
  - the library code is the same in both: commit 7319c17a, which is the prototype 4d70c340 (GrowingBatchNorm routing) plus the stale-moments fix, on top of 118be45b;
  - 6cd02d36 only adds memory recording and allocator settings to the harness.
- Eight agents analysed the results. Four analysts covered:
  - integrity;
  - accuracy;
  - scored-versus-installed;
  - placement.

  Four adversarial verifiers re-derived every claim with their own scripts. Of 62 claims, 33 were confirmed and 29 corrected; none were refuted.
- Two more agents then checked every number in this note against the raw JSON: 36 of about 280 statements needed a fix.
- All corrections are folded in.
- Evidence is in `evidence/bn-cifar/`:
  - `results/`: the 48 final JSON files;
  - `analyze.py` and `analysis-full.txt`: the per-arm table;
  - the harness and library patch, and `run_grid.sbatch`.

  The agents' scripts were in the session scratchpad (`bn-cifar/wf/`), which was cleared on 2026-12-17. Only `evidence/` is durable.

## The answer

1. **V3 never beats the baseline on final accuracy beyond noise.** Pooled over the two scoring modes, V3 − baseline is:
   - −4.35 pt for pre-activation ResNet-18 with Adam;
   - −0.74 pt with SGD;
   - −0.31 pt for post-activation ResNet-18 with Adam;
   - 0.00 pt with SGD.

   The prototype note's own test was: "If V3 does not beat the baseline on final accuracy there, its exactness gains are cosmetic." V3 fails it, and in one setting V3 does real harm. Which of its two parts causes the harm was not tested: honest scoring and identity init were not run separately. **Corrected 2026-12-17:** identity init causes all of it (follow-up section 1).
2. **V3 does what it was built to do.** Installed equals scored to float32 rounding (|gap| ≤ 1.05e-7) in both modes. The chosen amplitude survives the norm (train-mode survival about 1), except at one artefact that comes from gromo, not from V3 (side finding 1).
3. **The baseline problem is much smaller at CIFAR scale than in the toys.**
   - In eval mode the baseline is already exact: the new channels install with running mean 0, variance 1, gain 1 and bias 0, so the norm passes them through.
   - In train mode, its scored-versus-installed gap is 2–5% of the claimed gain for the median event, pooled. Per arm it runs from 0.3% to 21%.
   - It is usually in the helpful direction.
   - Nearly all large absolute gaps come at the first growth of a block that starts at width 0.
4. **Train-mode scoring does not change final accuracy:** +0.03 pt over the whole grid.
5. **The toys' runaway amplitude does not reproduce.**
   - The toy ResNet picked s* = 464 under eval scoring (the toy VGG 1047.6).
   - Here s* ≤ 4 in all 959 accepted events.
   - The median is 0.25–0.5 per variant and scoring mode (0.25–1 per arm).

## Follow-up runs, round 2 (2026-12-17)

**What ran.** 38 runs of pre-activation ResNet-18, all on RTX 2080 Ti nodes, with the schedule of the first grid (section "Setup").
- **Stage A, 32 runs:**
  - the ResNet-18 + Adam cell, seeds 0–2: baseline and V3 under both scoring modes, plus V1 alone and V2 alone under train scoring, and V2 under eval scoring for seed 0;
  - the zero-width BatchNorm fix (side finding 1) with eval scoring: baseline with Adam and with SGD, V3 with Adam, seeds 0–2, and the unfixed SGD partners;
  - one control: the fix with train scoring (Adam, seed 0).
- **Stage B, 6 runs: placement replay**, eval scoring, Adam, seeds 0–2, 50 epochs. V3 grows the baseline's layer sequence, and the baseline grows V3's, taken from the stage-A runs of the same seed. Only the layer is forced: each run still chooses its neuron count and s*.
- **New logs:**
  - both parts of every layer's first-order improvement: the update of existing weights and the new neurons;
  - the BatchNorm gain |γ|, eval-mode gain, bias and fan-out of each event's new channels, at install and after every epoch.
- **Code:** commit 89260767 on `proto/bn-growth`. It changes the harness only; the library is the one of the first grid. The test evaluation uses batches of 250.
- **Checks:**
  - three agents reviewed the harness change before submission;
  - four analysts and four adversarial verifiers analysed the results: 49 claims, 28 confirmed and 21 corrected, none refuted. The verifiers also fixed details in several confirmed claims.
- **Evidence:** `evidence/bn-cifar/followup/`, holding the 38 JSON files, the harness patch, `run_followup.sbatch` and `analyze_followup.py`. The agents' scripts were in the scratchpad (`bn-cifar/wf2/`), cleared on 2026-12-17.

**Data quality.**
- All 38 runs finished, on the same commit and GPU model.
- Within each optimiser and seed, every run has the same epoch-1 and epoch-2 losses. On one GPU type, seeds are true pairs: runs of the same optimiser and seed are bit-identical up to the first growth. From epoch 3 on they differ wherever the first install differs, even when the first decisions match.
- The 9 runs that repeat a first-grid run made on a 2080 Ti reproduce it bit for bit in training and final accuracy. The test loss differs by up to 8.5e-8 and one test image flips once, from the smaller test batch.
- Memory:
  - training peaked at 2.73 GiB;
  - growth peaked at 9.88 GiB of the card's 10.58 GiB, in the runs with the longest stage-0 lock-in;
  - four of those runs logged allocator out-of-memory retries and recovered.
- **Statistics:** each comparison rests on 3 seeds. A 3-of-3 sign test gives p = 0.125, the smallest possible. The evidence is the size of the effects against the seed spread, not p-values.

### 1. Identity init causes all of V3's loss

Final test accuracy, ResNet-18 + Adam, seeds 0/1/2 (%):

| | train scoring | eval scoring |
|---|---|---|
| baseline | 90.50 / 90.74 / 90.19 | 90.54 / 90.95 / 90.95 |
| V1 (honest scoring only) | 90.21 / 90.46 / 90.48 | not run (equals the baseline by construction) |
| V2 (identity init only) | 87.13 / 86.41 / 87.03 | 86.49 (seed 0) |
| V3 (both) | 87.13 / 86.41 / 87.03 | 86.49 / 85.97 / 82.19 |

- **Identity init alone** (V2 − baseline, train scoring): −3.37 / −4.33 / −3.16 pt.
  - The within-arm seed SD is at most 0.39 pt.
  - At epoch 16 it is −13.1 / −14.8 / −15.2 pt.
- **Honest scoring alone** (V1 − baseline): −0.29 / −0.28 / +0.29 pt, within the seed spread.
  - V1 picks a 4× smaller first amplitude (s* = 0.5, against 2).
  - It leaves stage 0 as fast as the baseline does: 6 of 60 events on Stage 0 Block 0, against 5 of 60.
- **V2 and V3 train bit-identically** in all 4 tested pairs (3 train-scored seeds, 1 eval-scored seed): every epoch, every layer choice, every s*.
  - Given identity init, honest scoring moves the scored loss at s* by at most 2.3e-4 nats, and the rest of the line-search curve by up to 0.012 nats.
  - At all 80 events, the shift between the two best amplitudes stays below a quarter of their margin, so s* never changes. A finer amplitude grid could change it.
  - The 2×2 design therefore has only three distinct arms.
- **The cell replicates on one GPU type.**
  - V3 − baseline is −4.05 / −4.98 / −8.76 pt with eval scoring and −3.37 / −4.33 / −3.16 pt with train scoring; pooled −4.78 pt, against −4.35 pt in the first grid.
  - The difference comes from V3, eval scoring, seed 2. On a 2080 Ti it never leaves stage 0 (20 of 20 events) and ends at 82.19%. The first grid's −4.35 used its A100 rerun (85.53%), which left stage 0 at event 11. Its failed 2080 Ti copy had followed the same path as the new run.
  - The pooled gap peaks at −14.6 pt at epoch 16; the first grid peaked at about −15.
  - The epoch-4 training-loss gap replicates: +0.028 (eval scoring) and +0.030 (train scoring).
  - Not independent: 7 of the 12 V3 and baseline runs are bit-identical repeats of first-grid runs.

### 2. Both the lock-in and the install cost accuracy, the lock-in more

The replay crosses the install (V3 or baseline) with the layer sequence (V3's or the baseline's). Eval scoring, Adam, seeds 0/1/2:

| | epoch 16 (%) | final (%) |
|---|---|---|
| baseline, own sequence | 83.73 / 85.06 / 84.52 | 90.54 / 90.95 / 90.95 |
| V3 on the baseline's sequence | 82.69 / 80.28 / 84.27 | 89.50 / 89.91 / 89.39 |
| baseline on V3's sequence | 72.36 / 71.22 / 70.51 | 89.24 / 88.02 / 85.76 |
| V3, own sequence | 70.10 / 70.26 / 68.53 | 86.49 / 85.97 / 82.19 |

- **The install costs accuracy on either sequence, in all 6 comparisons (3 seeds × 2 sequences).**
  - On the baseline's sequence: −1.04 / −1.04 / −1.56 pt at the end.
  - On V3's sequence: −2.75 / −2.05 / −3.57 pt.
  - The training loss is higher under the V3 install in all 6, at every epoch checked.
- **Placement costs more.**
  - Moving to V3's sequence costs −1.30 / −2.93 / −5.19 pt with the baseline install, and −3.01 / −3.94 / −7.20 pt with the V3 install.
  - Split symmetrically (Shapley), the install accounts for 29–47% of the final deficit and placement for 53–71%. At epoch 16, placement accounts for 81–93%.
  - At the end of training the two hurt more together than apart: the final interaction is −1.0 to −2.0 pt, negative in 3 of 3 seeds (also at epochs 24 and 40). Earlier it is not consistent: positive in 3 of 3 seeds at epoch 12, mixed at epochs 8, 16, 20 and 32.
- **At epoch 16, the cost goes with the baseline's sequence**, which grows stage 2 and carries about 2× the parameters.
  - The baseline on V3's sequence is only 1.0–2.3 pt above V3, with 6% fewer parameters.
  - So extra live stage-0 channels buy only 1–2 pt.
  - The replay cannot tell stage-2 placement apart from parameter count.
- **The install alone.** V3 on the baseline's sequence and the baseline share every layer and neuron count through epoch 30 (32 for seed 2); only s* still differs.
  - Over that window, from epoch 3 on, V3's training loss is higher at every epoch, in every seed.
  - At epoch 50 its training loss is 2.5–2.9× the baseline's (0.107–0.115 against 0.039–0.043), for a 1.0–1.6 pt accuracy gap.
- **Caveat: forcing the layer does not force the size.**
  - V3 installs add the full 32 neurons at every event.
  - Baseline installs add fewer late in training, or when forced to keep growing stage 0.
  - So the baseline on V3's sequence ends with 5–34% fewer parameters than V3, and V3 on the baseline's sequence with 6–9% more than the baseline.

### 3. The mechanism: identity-init channels added to a grown block mostly die

- **First growth.**
  - At the first growth of Stage 0 Block 0, V3 installs the new channels with a BatchNorm gain |γ| = s*·σ of 0.078–0.082 (train scoring) and 0.074 / 0.038 / 0.072 (eval scoring). This confirms the earlier estimate of about 0.08 wherever s* = 2; eval-scored seed 1 picked s* = 1 and installs at half that.
  - The baseline installs gain 1.
  - The new channels' pre-norm std is the same in both variants, about 0.04. Only where the scale sits differs.
  - These first channels stay alive. Their gain grows to 0.22–0.31 by epoch 50; under the baseline and V1 installs it sits at 0.88–0.98.
- **Regrowths: installs into a block that already has trained channels.**
  - Under identity init, they enter with smaller gains: median 0.018 over all 151, range 0.002–0.25. The median is 0.014 with eval scoring and 0.031 with train scoring. The main cause is s* falling from event to event (2, then down to 0.125).
  - 133 of 151 lose more than half their gain within 2 epochs (median ×0.20).
  - Their median bias/gain falls to about −3.6, so the ReLU after the norm almost never fires.
  - Of the 121 small-gain regrowths (gain < 0.05, installed by epoch 36), 95 keep the median channel's fan-out bit-for-bit unchanged from 10 epochs after install to the end of training. That implies zero gradient.
  - Baseline and V1 regrowths: 0 of 196 collapse.
- **Collapse tracks the gain at install**, and gain/lr even more closely (section 4). Gain is confounded with epoch, stage and scoring mode.
  - Regrowths installed at a gain of 0.05 or more never collapsed (0 of 16).
    - **Round 3:** not with a floor. rgf0.2 regrowths, installed at 0.2 with the scale moved to the fan-out, collapse in 30 of 106 cases, but none dies (round 3, section 3).
  - Below 0.05, they lose about 80% of their gain within an epoch of the fresh Adam state.
  - **Round 3:** the fresh state is needed for this. With Adam's state kept, 1 of 52 regrowths collapses, against 51 of 52 (round 3, section 2).
  - With train scoring, 16 of 26 stage-2 regrowths survive, all installed at gains of 0.03–0.25. With eval scoring, all 59 stage-2 regrowths collapse.
  - Across all identity runs, 64 of 66 stage-0 regrowths collapse.
- **Dead capacity.**
  - At epoch 50, 75–90% of V3-installed neurons are dead (median gain < 0.05) under eval scoring.
  - Under train scoring, 9–12 of the 19 events after the first end with |γ| < 0.01.
  - At epoch 50, the median of |γ| × fan-out is 5e-5 to 3.7e-4 under the V3 install with eval scoring, against 0.67–1.50 under the baseline install. With train scoring it is 1.2e-3 to 3.1e-2, against 1.38–1.94.
  - So V3's parameter count overstates its live capacity.
- **Function preservation points the wrong way.**
  - **Round 3:** the cost comes from the tiny gain, not from preserving the function. gf1 preserves it at install and matches the baseline (round 3, section 3).
  - At the first install, V3 lowers the train-mode loss on the scoring batches (−0.003 to −0.033 nats), as designed. The baseline raises it (+0.025 to +0.33).
  - Yet two epochs later, with the same layer, 32 neurons, identical improvement vectors and the same s*, the baseline has the lower training loss in every pair: +0.021 to +0.039 for V3 at epoch 4.
  - The identity-specific gap is small at epoch 3 (V3 − V1 +0.0004 to +0.0062, train scoring) and grows at epoch 4. At epoch 3, V1 shows 45–94% of V3's gap.

### 4. Why the lock-in happens

- **After the first V3 install, the improvement stays high across the whole of stage 0.**
  - At event 1, the grown block's improvement is 3.4–4.1× the baseline's (train scoring), in both parts. Stage 0 Block 1, still ungrown, is about 3.5× the baseline's.
  - Stages 1–3 are only 1.1–1.4× higher.
- **After regrowths, the total retained is similar under both installs, about 0.9.** What differs is the composition:
  - under identity init, the new-neuron part stays at 0.31–0.53 of the previous total;
  - under the baseline install it falls to 0.05–0.24, and the update of existing weights carries the rest.
  - The first grid's contrast (82% / 92% against 38% / 31%) mixed the baseline's first growths with V3's regrowths. Forced onto V3's sequence, the baseline keeps 0.88 per regrowth.
  - Dead channels are not the whole reason: surviving identity regrowths also keep the new-neuron part high (median 0.41).
- **The preference follows the install, not the layer sequence it grows** (3 of 3 seeds each way).
  - Forced off stage 0, V3 on the baseline's sequence would still have chosen stage 0 at 4 events per seed (events 1–6), then agreed with the forced stage-2 layer at every event from event 7.
  - Forced to stay in stage 0, the baseline on V3's sequence would have left at its first chance, at 38 of 43 forced stage-0 events.
- **Adam (hypothesis c) remains untested.**
  - Collapse ranks with gain/lr (Spearman 0.90) better than with gain alone (0.55). That fits Adam's scale-free steps, but gain/lr is confounded with epoch and stage.
  - No SGD run uses identity init with gains logged.
  - **Round 3:** tested (round 3, sections 1, 2 and 4). The lock-in needs Adam but not its state reset.
    - The preference follows the install only under Adam. SGD, even forced along Adam V3's sequence with identity-init channels, never prefers stage 0.
    - The first install's gain decides the lock-in. A tiny-gain install keeps most of the stage-0 lead that every Adam run has at event 0. A gain-1 install cuts it to near parity: stage 0 still wins event 1 and loses the lead from event 2.

### 5. The zero-width BatchNorm fix

The fix keeps a zero-width block's pre-activation BatchNorm statistics current during training.

- **It changes the scores.**
  - Every zero-width block's first-event improvement rises: 42 of 42 ratios are above 1, by up to 44%.
  - The two blocks fed by stage 1's shortcut (Stage 1 Block 1, Stage 2 Block 0) change most, in all 6 seed comparisons.
  - Blocks fed by the stem change least with SGD (under 2%), but 3–15% with Adam, which is not explained.
- **It changes placement.**
  - In 7 of 7 informative pairs, the first differing choice grows a zero-width block where the unfixed run regrew a grown one.
  - It changes the first choice in 1 of 6 comparisons (SGD seed 1, where the margin was 0.6%).
  - All 9 pairs diverge in training from epoch 3.
- **Final accuracy does not move detectably.** Fixed − unfixed, seeds 0/1/2:
  - baseline with Adam: +0.11 / −0.56 / +0.13 pt;
  - baseline with SGD: +0.43 / +1.61 / −0.27 pt;
  - V3 with Adam: −3.57 / −3.21 / +3.64 pt.

  That is 5 up and 4 down. Changing only the GPU type moves the same configuration by as much: 3.3 pt for V3, eval scoring, seed 2.
- **It does not rescue V3.**
  - The lock-in gets longer in 2 of 3 seeds: 57 of 60 events in stage 0 with the fix, against 43 of 60 without. In seed 2 it is shorter (17 against 20).
  - V3's first-install gain is unchanged.
  - V3 with the fix leads V3 without it at epoch 16 (+1.9 to +3.7 pt at equal size). In seeds 0 and 1, where the fix lengthens the lock-in, it then falls behind. In seed 2, where the unfixed run is the one stuck in stage 0, it stays ahead.
- **It confirms side finding 1's mechanism.**
  - V3's train-mode survival at first growths is 0.98–1.01 with the fix, against 0.21–0.51 without.
  - Two independent estimates agree that the stale BatchNorm under-scales Stage 0 Block 0's input by 4–5×.
- **The control trains bit-identically** (final 90.50% in both). Only eval-mode quantities measured right after a first growth differ.

### What the follow-up changes

- **Do not adopt identity init as gromo's BatchNorm default.** It meets its design goal, the function preserved in train mode, and that costs 3.6 pt (train scoring) to 5.9 pt (eval scoring) on average here. **Round 3:** the cost comes from the tiny gain, not from preserving the function (round 3, section 3).
- **Honest scoring alone shows no measurable effect** (−0.29 / −0.28 / +0.29 pt; 3 seeds, Adam, train scoring). It is not worth the code.
- **Give new channels a gain of order 1, not a tiny one.** The baseline's loud install trains better than a faithful small one, at least with Adam.
  - If function preservation is wanted, an option to test is the reverse placement of the scale: γ = 1, with s·σ moved to the fan-out weights.
  - **Round 3:** tested as gf1, with Adam. It matches the baseline, and its exactness is gone within the first epoch (round 3, section 3).
- **The zero-width BatchNorm stays the upstream candidate, argued on correctness:** first growths are scored on the wrong input distribution. An accuracy gain is not shown at this scale.
- **Next experiments, if this line continues:**
  1. Hypothesis (c): identity init with SGD, forced onto V3's stage-0 sequence with gains logged, and Adam without the optimiser reset.
  2. Whether dead channels are the whole install cost: identity init with a gain floor (for example |γ| ≥ 0.05), or with the scale moved to the fan-out.
  3. Detecting a fix-sized effect on one GPU type takes about 10 paired seeds per arm for 1 pt at the SGD spread (paired SD about 0.95 pt), and about 30 for 0.5 pt.
- **Round 3:** items 1 and 2 ran (section "Round 3"). Dead channels are not the whole install cost.

## Round 3 (2026-12-17)

**What ran.** 34 runs of pre-activation ResNet-18 with eval scoring, seeds 0–2, 50 epochs, the schedule of the first grid, all on RTX 2080 Ti nodes. They answer next experiments 1 and 2 of round 2 (section "Follow-up runs, round 2").
- **SGD (hypothesis c), 10 runs:**
  - V3 with SGD, free;
  - SGD V3 and the SGD baseline forced onto Adam V3's layer sequence;
  - one control, the SGD baseline for seed 0, which repeats a stage-A run.
- **Adam without the reset ("keep"), 12 runs:** baseline and V3, free and on V3's sequence.
  - A new optimiser is still built after each growth, but it takes over the old state by parameter name.
  - A grown tensor's new entries start with a first moment of 0 and a second moment equal to the mean of the tensor's old entries, and share its step count.
  - This is Adam with inherited preconditioning. New entries take first steps of about lr·(1 − β1)·|g|/√(mean v), far smaller than a fresh Adam's first step of about lr.
  - Blocks opened for the first time still start fresh.
- **Gain floors, 12 runs:** free and on V3's sequence.
  - After V3's identity init, any new channel with |γ| below a floor F gets γ and β multiplied by F/|γ|, and its fan-out divided by the same factor. Channels already at F or above are left alone.
  - ReLU and dropout commute with a positive factor, so the installed function is unchanged in train and eval mode.
  - Two floors: **gf1** (F = 1 on every install) and **rgf0.2** (F = 0.2 on regrowths only).
- **"V3's sequence"** is the layer sequence of the stage-A Adam V3 run of the same seed: 10 / 13 / 20 of 20 events in stage 0. As in round 2, only the layer is forced.
- **Definitions used below:**
  - **dead:** a channel is dead when β/|γ| < −3, below which the ReLU after the norm almost never fires. A regrowth counts as dead when at least half its channels are. This replaces round 2's "median gain < 0.05" (section 3 of round 2), which also counts channels that are only small.
  - **collapse**, as in round 2: the regrowth's median gain two epochs after install is below half its install gain.
  - **stage-0 lead:** the best stage-0 first-order improvement over the best one outside stage 0. Above 1, TINY grows stage 0.
- **New logs:** per channel, β/|γ| and the dead fraction; the optimiser-state carry at each event; the floor's factors.
- **Code:** commit 7fec4ea9 on `proto/bn-growth`, harness only.
- **Checks:**
  - three agents reviewed the harness change before submission;
  - four analysts and four adversarial verifiers analysed the results: 54 claims, 37 confirmed and 17 corrected, none refuted;
  - three more agents checked this section against the raw JSON; their fixes are folded in.
- **Evidence:** `evidence/bn-cifar/round3/`, holding:
  - the 34 JSON files;
  - `analyze_round3.py`, which reads the round-2 partners from `../followup/results`, and its output `analysis-round3.txt`;
  - `run_followup.sbatch`;
  - the harness patch.

  The agents' scripts were in the scratchpad (`bn-cifar/wf4/`, `bn-cifar/wf5/`), cleared on 2026-12-17.

**Data quality.**
- All 34 runs finished with their intended configuration.
  - All 18 replays grew the forced layers, and every forced event was accepted with s* > 0, including the SGD runs' 86 forced stage-0 events.
  - One event was rejected: the last growth of the Adam baseline with keep, seed 1, whose line search rose from s = 0. It does not matter.
- The control reproduces its stage-A twin bit for bit. The three SGD V3 runs reproduce the first grid's 2080 Ti runs: same layers, same losses, same final accuracy.
- **Seeds are true pairs on one GPU model.**
  - Across rounds 2 and 3, all runs of the same optimiser and seed share their epoch-1 and epoch-2 losses: 20 / 18 / 18 Adam runs and 6 / 5 / 5 SGD runs.
  - First-grid runs on an RTX 2080 (not Ti) differ from epoch 1.
  - The GPU model alone moved the SGD baseline, seed 1, by 1.4 pt (92.41% against 91.01%).
- **Memory:** growth peaked at 9.75 GiB, in rgf0.2 free, seed 0, which grew stage 0 at all 20 events. That is below round 2's 9.88 GiB. The cluster logs were not synced, so allocator retries were not checked.
- **Shared history.** The V3-keep and rgf0.2 free runs share history with their replay twins until they first choose a different layer (event 7–13). Their epoch-16 values coincide and are not independent. The gf1, baseline-keep and SGD V3 twins split at event 0–2.
- **Fragile metrics:**
  - **Collapse depends on the threshold** wherever gains shrink slowly.
    - Under SGD, weight decay shrinks every gain: free SGD baseline regrowths "collapse" at a threshold of 0.7 (8 / 11 / 5).
    - rgf0.2's median ratio, 0.54–0.60, sits at the 0.5 cut-off.
  - **Dead, in round-2 runs.** They lack per-channel β/|γ|. For them, a regrowth counts as dead when its median β over its median |γ| is below −3. That proxy agrees with the per-channel count in 204 of the 207 regrowths of the round-3 V3 arms without a floor two epochs after install, and in 206 of 207 at epoch 50. Its misses are deaths it fails to count.
  - **Epoch-16 accuracy** is one snapshot. It moves by 1–5 pt from epoch to epoch, so epoch-16 contrasts under 2 pt are noise.
- **Statistics:** as in round 2, 3 seeds per arm. The evidence is effect size against seed spread.

### 1. SGD: no lock-in, but the install still costs on Adam's sequence

Final test accuracy, eval scoring, seeds 0/1/2 (%):

| | free | on Adam V3's sequence |
|---|---|---|
| SGD baseline | 91.24 / 91.01 / 92.66 | 90.96 / 90.09 / 86.88 |
| SGD V3 | 91.30 / 90.91 / 90.95 | 89.22 / 87.86 / 85.37 |

- **On Adam V3's sequence, identity init costs SGD as much as Adam with kept state, and less than Adam with the reset on average.** V3 − baseline on that sequence:
  - SGD: −1.74 / −2.23 / −1.51 pt (mean −1.83);
  - Adam with kept state: −1.61 / −2.20 / −1.53 (mean −1.78);
  - Adam with the reset: −2.75 / −2.05 / −3.57 (mean −2.79).

  Adam with the reset is not worse in every seed: SGD minus Adam-with-reset is +1.01 / −0.18 / +2.06.
- **SGD never locks into stage 0.**
  - With free choice, SGD V3 and the SGD baseline grow stage 0 at 0 of 20 events in every seed. Their sequences agree at 13, 20 and 15 of 20 events.
  - The split comes before any install differs. At event 0, every Adam run compared here has a stage-0 lead of 3.2–3.6. Under SGD it is 0.39–0.49, and SGD grows stage 2 or 3 first.
  - Forced to keep regrowing stage 0 with identity-init channels, SGD would still never choose it: 0 of 20 events, every seed. Adam V3 with kept state would choose it at 11 / 11 / 20.
- **So with free choice, V3 costs SGD little:** +0.06 / −0.10 / −1.71 pt (mean −0.58, mixed sign).
  - That is less than the GPU-model effect above.
  - The first grid's eval-scoring contrast, −1.05 pt, comes from the same V3 runs. It differs only through the seed-1 baseline, which ran on an RTX 2080: −1.50 there, −0.10 here.
  - At epoch 16 it is −3.10 / −1.03 / −2.43.
  - The install cost depends on placement. In seed 1, where both variants pick the same layers, it is −0.10 pt; on Adam V3's stage-0-heavy sequence, the same seed loses 2.23 pt.
- **Regrowths die later under SGD, and fewer.**
  - Dead within 2 epochs of install: SGD 1 of 52 (free) and 8 of 52 (replay), against 39 of 52 for Adam with the reset.
  - Dead at epoch 50: SGD 20 of 52 and 13 of 52, against 50 of 52. Baseline regrowths never die under either optimiser.
  - In the free SGD runs, 19 of 21 deaths come in the epoch after the same layer is regrown at s* ≥ 0.5.
    - None of the 26 regrowths whose next same-layer regrowth had s* ≤ 0.25 dies after it.
    - One of those 26 dies on its own two epochs after install, at exactly half its channels, and is alive again by epoch 50. It is the 21st death.
    - The same pattern appears under Adam with kept state (section 2).
  - In the replay, 8 of the 13 deaths come within 2 epochs of install. All 8 are late stage-2 regrowths with a large fan-out relative to their gain.
- **Alive is not large.**
  - SGD identity-init regrowths that stay alive end with |γ| × fan-out 45–2500× below baseline-installed regrowths (per-seed medians).
  - In the replay of seed 2, only 1 of 18 regrowths dies, yet the install still costs 1.51 pt.
- **Hypothesis (c), split.**
  - The stage-0 lock-in needs Adam, but not its state reset (section 2).
  - The fast death of regrowths needs Adam with the reset.
  - The install's cost on Adam V3's sequence needs neither.
- **Caveats:**
  - **"Adam" here means this Adam setting against this SGD setting.** They also differ in learning rate (1e-3 against 0.05) and weight decay (none against 5e-4, which also shrinks γ). These runs cannot say whether Adam's normalised step or the absence of weight decay creates the stage-0 lead at event 0.
  - **Improvement scores may not be comparable across optimisers.** Under SGD, a forced stage-0 growth still drops the scored loss by a median 0.071 nats and raises test accuracy by 2.4 pt at the growth step, although stage 0 ranks seventh of eight. Those drops are measured at other points in training.
  - On the forced sequence, SGD V3 adds more neurons than the SGD baseline: +7% / +9% / +37% final parameters.
  - No run has the SGD baseline replay SGD V3's own sequence. So SGD's free cost cannot be split into install and placement, except in seed 1.

### 2. Adam without the reset: regrowths stay active but small, the lock-in stays

Final test accuracy, Adam, eval scoring, seeds 0/1/2 (%). V3 with the reset on V3's sequence is the free stage-A run itself.

| | reset (round 2) | keep |
|---|---|---|
| baseline, free | 90.54 / 90.95 / 90.95 | 90.93 / 90.82 / 91.01 |
| V3, free | 86.49 / 85.97 / 82.19 | 87.71 / 87.18 / 86.88 |
| baseline on V3's sequence | 89.24 / 88.02 / 85.76 | 89.41 / 88.29 / 85.84 |
| V3 on V3's sequence | 86.49 / 85.97 / 82.19 | 87.80 / 86.09 / 84.31 |

- **Keeping the state stops the fast collapse.**
  - Collapsed within 2 epochs, on V3's sequence: 1 of 52 with keep, against 51 of 52 with the reset.
  - Median gain two epochs after install, over the install gain: 0.87–0.89, against 0.12–0.21.
  - Dead at epoch 50: 6 of 52, against 50 of 52.
  - **But the regrowths stay small.** By round 2's definition (median |γ| < 0.05 at epoch 50), 78 of 103 kept-state regrowths are still dead, against 51 of 52 with the reset. Keeping the state stops the ReLU from switching off, not the shrinking.
  - At epoch 50, their |γ| × fan-out is 0.3–1.8% of the same block's first-install channels (per-seed medians), against 26–48% for baseline regrowths.
- **It raises V3, not the baseline.**
  - V3 on V3's sequence gains +1.31 / +0.12 / +2.12 pt (mean +1.18), almost none of it by epoch 16 (+0.07 to +0.31). Free, where placement also changes, V3 gains +1.22 / +1.21 / +4.69 (mean +2.37).
  - The baseline gains +0.17 pt on V3's sequence (all seeds positive) and +0.11 free (mixed sign).
  - V3's install cost on V3's sequence falls on average from −2.79 to −1.78 pt, SGD's level. Seed 1 gains nothing. The per-seed match with SGD (within 0.13 pt) may be coincidence at n = 3.
- **The lock-in stays.**
  - V3 with kept state grows stage 0 at 11 / 11 / 11 events; with the reset it was 10 / 13 / 20, and both baselines 2 / 2 / 1.
  - It repeats the reset run's first 11 / 11 / 7 choices. So the optimiser reset is not needed for the lock-in.
  - Free, V3 with keep loses 3.22 / 3.64 / 4.13 pt (mean −3.66) to the baseline with keep.
  - On V3's reset sequence, the install accounts for 1.78 pt of that. V3 with keep leaves that sequence at event 7–11, and its own sequence ends +1.19 pt better on average. So its own placement cost cannot be split cleanly with these runs.
- **A block's first regrowth still dies, after the block's next growth.**
  - 11 distinct first regrowths were followed by another growth of the same block. 10 of them die. In the 11th, the gain falls to 0.37 of its install value and 41% of the channels die. The one first regrowth followed by a growth elsewhere survives.
  - Every death shows between the record 2 epochs after install and the next one, an interval that contains the block's next growth.
  - Over that interval, the fan-out of these first regrowths grows ×26–46 (per-arm medians; ×17–139 per event), their |γ| falls ×0.2, and their median β/|γ| drops from −0.3 to −7.2.
  - **What separates first regrowths from later ones is the s* of the next growth.**
    - In the free runs, 7 of the 8 regrowths followed by a same-layer growth at s* ≥ 1 die, and none of the 34 followed by one at s* ≤ 0.25.
    - The growth right after each first regrowth, event 2, has s* = 1 in every seed. Later growths have smaller s*.
    - Later regrowths: 1 of 43 (free) and 0 of 45 (on V3's sequence) are dead at epoch 50. Three more cross the dead line during training and recover.
  - **Suspected cause:** the next growth's update of the existing weights. TINY applies s*² × the optimal delta to all of conv2, including these channels' fan-out.
    - This is not established: the per-epoch records cannot separate the update at growth time from the epoch of training after it.
    - The SGD deaths (section 1) fit the same pattern at large s*, but not cleanly at s* = 0.5.
- **Caveat: keep changes the state of every parameter, not only the new entries.**
  - So the rescue cannot be pinned on the new entries' inherited preconditioning alone.
  - One hint that the step size matters: in the first epoch, keep damps the fan-out growth of tiny-gain V3 channels (×1.4–1.7, against ×4.7–14 with the reset), but not of gain-1 baseline channels (×8.5–9.0, against ×7.8–8.1).

### 3. Gain floors: a gain of 1 removes V3's loss to within noise

Final test accuracy, Adam, eval scoring, seeds 0/1/2 (%):

| | free | on V3's sequence |
|---|---|---|
| baseline | 90.54 / 90.95 / 90.95 | 89.24 / 88.02 / 85.76 |
| V3 | 86.49 / 85.97 / 82.19 | the same run |
| V3 + gf1 | 90.80 / 90.94 / 90.26 | 89.11 / 87.89 / 85.60 |
| V3 + rgf0.2 | 80.69 / 85.55 / 85.05 | 87.82 / 86.28 / 84.89 |

- **gf1 behaves like the baseline.**
  - Free: −0.15 pt against the baseline (+0.26 / −0.01 / −0.69, mixed sign), and +5.78 against V3, positive in every seed.
  - It grows stage 0 at 2 / 2 / 2 events. In seeds 0 and 1 it picks the baseline's exact 20-layer sequence, with near-identical neuron counts.
  - On V3's sequence: −0.13 / −0.13 / −0.16 pt against the baseline, the same sign in every seed but within noise. It recovers 94–96% of V3's install cost.
- **What gf1 actually tests.**
  - Its regrowths install with a tiny fan-out: median 0.00075, 25× below the baseline's (0.019).
  - Measured: within the first epoch (about 390 steps) the fan-out grows about 400× to the baseline's level, while the gain stays near 1.
  - Not measured: by Adam's update rule, a fresh state moves each weight by about the learning rate on its first step. That step alone would exceed the installed fan-out in 42 of 48 regrowths of the free runs.
  - So the exact install is gone within an epoch, probably within a few steps. gf1 tests gain-1 channels that start with a near-zero fan-out, not a lasting function-preserving install.
  - The reading: preserving the function at install neither helps nor hurts measurably here. The tiny BatchNorm gain is what costs accuracy.
- **rgf0.2 helps on a fixed placement, not in free runs.**
  - On V3's sequence:
    - it gains +1.33 / +0.31 / +2.70 pt over V3, which is 48 / 15 / 76% of the install cost;
    - it stays below the baseline (mean −1.34);
    - its regrowths stay alive (0 of 52 dead), but their gain shrinks to about 0.1 by the end.
    - By round 2's criterion, 30 of its 106 regrowths (free and replay) collapse, yet none dies. Collapse and death part ways once the gain is floored.
  - Free:
    - −9.85 / −5.40 / −5.90 pt against the baseline;
    - −5.80 / −0.42 / +2.86 against V3, mixed sign;
    - it grows stage 0 at 20 / 17 / 15 events, against V3's 10 / 13 / 20.
    - Seed 0 grows stage 0 at all 20 events and ends at 80.69%, the lowest of the 120 runs across the three rounds.
  - A floor on regrowths cannot reach the first install, where the lock-in is decided (section 4). At a fixed placement it even chooses stage 0 a little more often than V3 would (11 / 14 / 19 events, against 9 / 12 / 19).
- **Size does not explain it.** On V3's sequence, V3 and rgf0.2 add 32 neurons at every event (640 in all), while gf1 and the baseline add 361–570. V3 is less accurate with 5–54% more parameters (gf1 and the baseline have 5–35% fewer).
- **The floors work as specified.** Every targeted channel below the floor was raised, by factors up to 318. The installed function is unchanged to 8.9e-8 nats.
- **Dead channels are not the whole install cost.** On V3's sequence, the install still costs accuracy where few or no regrowths die: rgf0.2 (0 of 52 dead) −1.34 pt, keep (6 of 52) −1.78, SGD (seed 2: 1 of 18) −1.51. What these arms share is a small output scale.

### 4. Under Adam, the first install's gain decides the lock-in

**Round 4:** only for the first events. A gain-1 first install ends the lead from event 2, but a tiny first install with gain-1 regrowths loses it from event 4 too; only both tiny keep the lock-in (round 4, section 3). The stage-0 lead itself is in TINY's score, not in the realised drop (round 4, section 1).

- **Every Adam run starts with stage 0 ahead.** At event 0 all arms are identical, and the stage-0 lead is 3.18 / 3.58 / 3.58. Under SGD it is 0.39–0.49 (section 1).
- **A tiny-gain first install keeps most of the lead; a gain-1 install cuts it to near parity.**
  - At event 1, the stage-0 lead is 2.83 / 3.25 / 2.97 for V3 and rgf0.2, which are identical up to that point. It is 1.12 / 1.23 / 1.18 for gf1 and 1.02 / 1.12 / 0.85 for the baseline.
  - So stage 0 still wins event 1 under gf1 (every seed) and the baseline (seeds 0 and 1), and loses the lead from event 2.
  - The still-empty Stage 0 Block 1 shows the same pattern: 2.65–2.87 against 0.84–1.14 over the best layer outside stage 0.
  - No regrowth exists yet at event 1, so the lead does not come from dead channels.
  - A floor on the first install alone was not run; the event-1 comparison and rgf0.2 at a floor of 0.2 are the evidence.
- **Gain-1 installs never regain the lead,** even when forced to keep growing stage 0. On V3's sequence, the stage-0 lead is above 1 at 1 / 1 / 0 events for the baseline and 1 / 1 / 1 for gf1 (event 1 only), against 9 / 12 / 19 for V3 and 11 / 14 / 19 for rgf0.2.
- **The identity-init networks' high stage-0 scores do not pay off.**
  - On V3's sequence, over events 1–8 (all in stage 0), V3 scores the grown layer 3.7–6.1× higher than gf1 and the baseline do (rgf0.2: 3.7–6.4×).
  - Yet the line search's loss drop is equal or smaller.
  - The drop per unit of score is about 5× lower at stage 0 and about 2× lower elsewhere. Timing confounds this, since the stage-0 events come first, so a stage-specific over-score is not established.
- **Why a tiny-gain network keeps stage 0's lead is not known.** **Round 4:** the lead is not in the realised loss drop, so it is a property of the score; why the score over-rates stage 0 there is still not known.
  - Candidates: a larger stage-0 output gradient caused by the small-gain channels, or curvature along the growth direction.
  - The zero-width BatchNorm fix does not change it (event-1 lead 2.80–3.22 with the fix).
  - Under SGD, tiny-gain stage-0 channels create no lead.

### What round 3 changes

- **With Adam, new channels need a BatchNorm gain of order 1. This is now tested directly** (eval scoring, 3 seeds).
  - gf1 (γ at least 1, with the scale moved to the fan-out) matches the baseline both in free runs and on V3's sequence, to within 0.2 pt.
  - Whether the install preserves the function makes no measurable difference here.
  - gf1 was not run with SGD.
- **If an exact install is wanted,** for example for invariance tests, gf1 provides one at no measured accuracy cost with Adam. Its exactness is gone within the first epoch, probably within a few steps.
- **Hypothesis (c) splits.**
  - The stage-0 lock-in needs Adam but not its state reset. Under Adam, a tiny-gain first install keeps stage 0's score lead, and growth locks in there. Under SGD there is no lock-in, and V3's free-run cost is within the noise.
  - The fast death of regrowths needs Adam with the reset.
  - The install's own cost on Adam V3's stage-0-heavy sequence appears with both optimisers: about 1.8 pt with SGD or kept-state Adam, 2.8 pt with Adam's reset. At SGD's own placement it is small (−0.10 pt in seed 1).
  - "Adam" means this Adam setting: SGD also differs in learning rate and weight decay. **Round 4:** weight decay only scales the event-0 lead; at a 10× lower learning rate SGD leads stage 0 too (1.38–2.09).
- **Dead channels are not the whole install cost.** Kept alive by a floor, by kept state or under SGD, identity-init regrowths stay small and the install still costs 1.3–1.8 pt on V3's sequence.
- **Keeping Adam's state does not change the baseline** (+0.11 pt free, +0.17 on V3's sequence). The harness's optimiser reset is not what makes the baseline work.
- **A new suspected mechanism:** a block's next growth at large s* may kill its previous tiny-gain regrowth through the update of existing weights. It matters only for small-gain installs. **Round 4:** confirmed under kept-state Adam and SGD, 6 of 6; with Adam's reset most regrowths die before the next growth (round 4, section 2).
- **Next experiments, only if the identity-init line continues.** None is needed for the BatchNorm recommendation. **Round 4** ran 1 and 3, ran 2 with floors of 0.2–1 on the first install only, and cut 4 and 5.
  1. Log the channel state right after `apply_change`, to test whether the growth update kills the previous regrowth.
  2. A floor on the first install only, and floors between 0.2 and 1 on all installs, to see how the stage-0 lead scales with the first install's gain.
  3. SGD without weight decay, or AdamW, to tell whether Adam's normalised step or the missing weight decay creates the stage-0 lead.
  4. The SGD baseline replaying SGD V3's own sequence, for the install cost at SGD's own placement.
  5. More seeds: with 3, contrasts under about 1–2 pt are not resolved.

## Round 4 (2026-12-18)

**What ran.** 81 runs of pre-activation ResNet-18 with eval scoring, seeds 0–2, all on RTX 2080 Ti nodes, following the plan `2026-12-bn-growth-round4-plan.md`. Its decision rules were fixed before the runs.
- **Stage A, 72 probes** stopped after epoch 2 (event 0) or epoch 8 (events 0–3). The epoch-8 probes grow Stage 0 Block 0 at events 0–3, which is Adam V3's own choice in every seed.
  - A0, 21 probes: the baseline at event 0 under 7 optimiser settings: Adam and SGD at their reference settings, AdamW with decay 0.25, SGD without decay, and Adam and SGD at a 10× lower learning rate (SGD with and without decay).
  - A1, 24 probes: V3 and gf1 under Adam, SGD, AdamW 0.25 and SGD without decay.
  - A2, 18 probes: Adam with a floor on the first install only (fgf, F = 0.2, 0.3, 0.5, 0.7, 1), and rgf1 (regrowths floored at 1, first install not).
  - A3, 9 probes: kept-state Adam V3, as control and with protection, and SGD V3 with protection. The SGD control is A1's SGD V3 probe.
- **Stage B, 9 full runs** on Adam V3's sequence (as in round 3, only the layer is forced):
  - first1 (first install floored at 1, regrowths not) and rgf1 under Adam;
  - gf1 under SGD.
- **New logs, all off by default:**
  - **all-candidate line search:** before selection, every layer's line search on its own (the other seven layers' extensions off), in eval mode, with each layer's eval-mode and installed train-mode loss at its best amplitude. For the baseline, the installed train-mode loss is measured with V1's extended forward, which normalises new channels as the baseline's install does;
  - every tracked event's channel state right after each growth;
  - **protection** (`--protect-regrowth-fanout 0.05`): right after `apply_change`, restore conv2's old columns for the grown block's earlier regrowth channels with |γ| < 0.05. First-install channels are never protected;
  - **final ablation:** zero each event's channels' fan-out, and groups of events, then evaluate the test set raw and after recalibrating BatchNorm statistics on 50 training batches.
- **Definitions:** as in round 3 (dead, stage-0 lead). In addition:
  - **realised drop:** a layer's best loss drop in its own line search, measured on the scoring batches;
  - **realised lead:** the best stage-0 drop over the best drop outside stage 0. The train-mode version uses the installed train-mode loss;
  - **score lead:** round 3's stage-0 lead;
  - gains are per-event channel **medians**.
- **Code:** commit 977c112c on `proto/bn-growth`, harness only. The CPU checks are in `experiments/bn_growth/checks/`.
- **Checks.**
  - Before submission: three agents reviewed the harness change, and 49 CPU checks passed on margaret's CPU partition. They show that with the new options off the old and new harness give bitwise-equal JSON, that the all-candidate search changes nothing, and that AdamW with zero decay equals Adam.
  - After the runs: 8 analysts and 8 adversarial verifiers. The verifiers refuted no verdict. They corrected transcription slips, several caveats and several over-firm readings, including the 2×2 interaction and the SGD retention curve, folded in below. Three more checkers and three adjudicators then checked this section against the raw JSON; 35 fixes are folded in.
- **Evidence:** `evidence/bn-cifar/round4/`, holding:
  - `stageA/`, `stageB/`: the 81 JSON files;
  - `analysis/`: the analysts' and verifiers' scripts and outputs, and both workflows' results;
  - `twins.py` and `twins_all.txt`;
  - `cpu-checks-compare.txt`;
  - the harness patch and `run_followup.sbatch`.
- **Conditional runs** (section 7 and after): B4, 6 full runs (indices 153–158, commit dd706ffc, evidence in `round4/B4/`), and B6, 12 full runs (indices 159–170, commit 2d4fa3f2, evidence in `round4/B6/`).

**Data quality.**
- All 72 probes ended as "stopped" and all 9 full runs as "done", with no failed task.
- **39 twin pairs are bit-identical** up to the point where their configurations differ (`twins.py`; it skips the all-candidate search's own record, which is also bit-identical in the 21 pairs where both runs have it):
  - A0 against the round-2 baselines, and A2 fgf1 and rgf1 against A1 gf1 and V3, through event 0;
  - A1 Adam V3, Adam gf1 and SGD V3, and the A3 control, against their round-2 or round-3 runs through event 3;
  - the protected arms against their controls through epoch 6;
  - B2 and B3 against their probes through epoch 8.
- The chosen layer's installed loss equals the search's prediction to within 6e-7 at every event without protection. The chosen layer's all-candidate curve equals its line search exactly at all 225 stage-A events.
- The final ablation restores the network exactly: the re-evaluation equals `final_test` in 9 of 9 runs. Recalibration alone moves the intact network by −0.18 to +0.11 pt.
- **Memory:** growth peaked at 8.86 GiB (first1, seed 2, event 19).
- **Limits of the new measure:** a realised drop is the immediate drop on the scoring batches, the same batches the line search uses. It is not the layer's long-run value.

### 1. TINY's score barely tracks the realised drop

- **The best-scored layer is rarely the layer with the best drop.** Across all 8 layers:
  - Stage A: the two agree at 16% of 225 events in eval mode and 16% in train mode.
  - Full runs: 28 of 180 events in eval mode, where a random layer would give 22.8; 45 of 180 in train mode, against 22.5.
  - In eval mode the rankings barely correlate (median Spearman +0.06 in stage A). In train mode the sign splits by optimiser: −0.36 under Adam, +0.52 under SGD at lr 0.05 (pooled −0.19).
- **The score spreads, the drops do not.** Per run, the median max/min across layers is 220–290× for the score against 1.8× for the eval-mode drop under SGD gf1, and 6–10× against 1.6–2.1× in the Adam full runs. In each full run, the median gap between the best and second-best eval drop is 4–9% of the best.
- **When the score misses, it gives up a median 28% of the best eval-mode drop** (interquartile range 17–39%, 0.012 nats) and 44% in train mode.
- **The two modes disagree with each other too.** The eval-best and train-best layers coincide at 48 of 180 full-run events (27%).
- **No single bias.**
  - Under Adam, early on, the score over-rates stage 0 against both drops.
  - Under SGD gf1, the score never puts stage 0 first, yet stage 0 has the best eval drop at 25 of 57 events.
  - What is stable: the score stays on one or two layers (S2B1 or S2B0 in the Adam full runs, S3B0 under SGD) while the best-drop layer moves around.
- **Plan rules:**
  - "The lock-in is a selection artefact" **holds**, in both modes, 3 of 3 seeds.
    - At V3's events 1–3, the score lead is 2.4–3.4, while the realised lead is 0.78–1.04 in eval mode and 0.34–0.77 in train mode.
    - Taking only the layer V3 actually grows, the realised lead is 0.63–0.93 in eval mode and 0.21–0.77 in train mode.
    - In eval mode two seeds pass with exactly the minimum (2 of 3 events), and every eval lead lies within 22% of 1; the train-mode verdict (9 of 9 events below 1) is the robust one.
  - "Adam's first-growth lead is real" **does not hold.**
    - At event 0 the score lead is 3.18 / 3.58 / 3.58, while the realised eval lead is 1.06 / 0.59 / 0.85.
    - In train mode, installing stage 0 the baseline's way raises the loss by 0.03–0.33 nats; under V3's install the train-mode lead is 0.26 / 0.11 / 0.52.
    - Across the 21 A0 probes, the realised eval lead at event 0 is below 1 in 19.
- **So the stage-0 lock-in is a property of the score, not of the loss.** Under Adam, V3 scores stage 0 far above the drop it gives.

### 2. The kill mechanism: confirmed under kept-state Adam and SGD

On Adam V3's sequence, a block's next growth rewrites conv2's existing columns by −s*²·δW. In round 3's kept-state Adam and SGD twins this coincided with the previous tiny-gain regrowth dying. A3 tests it on Stage 0 Block 0's first regrowth, at event 2.
- **Controls (rule a holds, 6 of 6).**
  - Event 2's update multiplies the first regrowth's fan-out by 16.6–18.7 under kept-state Adam (s* = 1) and by 141–170 under SGD (s* = 2). Per channel, the median column change is ×15–19 and ×141–175.
  - The jump is 0.21–0.23 of s*²/|γ| under Adam and 0.42–0.50 under SGD.
  - All 6 regrowths are dead one epoch later (84–100% of channels), and all 6 controls reproduce their round-3 twins.
- **Protected (rule b holds: 0 of 6 dead at epoch 8).**
  - The protected regrowths stay alive. Their |γ| grows ×1.3–1.6 over two epochs but stays at 0.016–0.020.
  - Under kept-state Adam their eval-mode gain falls (×0.68–0.77), while under SGD it rises (×1.7–1.9).
  - Accuracy at epoch 8 shows no consistent difference: protected − control is −0.80 to +0.95 pt and train loss within 0.002.
- **Protection gives up part of the growth.**
  - At event 2, protection gives up more than half the scored drop in 1 of 12 cases (SGD seed 1, train mode). At event 3 it is 3 of 12, and one SGD growth's train-mode drop turns negative.
  - The protection must stay on: event 3, at s* = 1–2, would again multiply event 1's fan-out by 7–33 (Adam) or about 130 (SGD).
- A3 is not ambiguous, so B1 is not triggered.
- So under kept-state Adam and SGD, the block's next growth kills the first regrowth: removing only that growth's update of its conv2 columns prevents all 6 deaths, which appear during the following epoch of training.
- Under Adam with the reset, V3's regrowths die before the next growth (A2 V3: 5 of 6 first regrowths; first1: 43 of the 45 regrowths that meet a next same-block growth), so this is not what kills them there.
- Gain-1 regrowths survive it: in rgf1 (Adam with the reset), the 5 regrowths hit by a same-block growth at s* = 1–2 grow their fan-out only ×1.02–1.95, and none of the 52 dies (section 3).

### 3. First install against regrowths: either floor alone ends the lock-in

On Adam V3's sequence, final test accuracy (%) and the number of events 1–19 with a score lead above 1, seeds 0/1/2:

| first install | regrowths | arm | events 1–19 with lead > 1 | final accuracy | mean ± SD |
|---|---|---|---|---|---|
| tiny | tiny | V3 (round 2) | 9 / 12 / 19 | 86.49 / 85.97 / 82.19 | 84.88 ± 2.35 |
| tiny | gain 1 | rgf1 | 3 / 3 / 3 | 88.63 / 87.86 / 85.68 | 87.39 ± 1.53 |
| gain 1 | tiny | first1 | 1 / 1 / 1 | 87.69 / 86.41 / 83.15 | 85.75 ± 2.34 |
| gain 1 | gain 1 | gf1 (round 3) | 1 / 1 / 1 | 89.11 / 87.89 / 85.60 | 87.53 ± 1.78 |
| baseline | | baseline (round 2) | 1 / 1 / 0 | 89.24 / 88.02 / 85.76 | 87.67 ± 1.77 |

- **None of the plan's three labels applies.**
  - first1 has at most 2 in every seed, but rgf1 has 3, not the 9 needed for "the first install decides".
  - rgf1 has more than 2, so "regrowths decide" fails, and neither reaches 5, so "tiny regrowths re-create the lead" fails too.
- **The pattern.** Only V3, with both a tiny first install and tiny regrowths, keeps the lead.
  - A tiny first install keeps event 0's lead at event 1.
  - With gain-1 regrowths, that lead decays over events 2–3 and is gone from event 4 in every seed (rgf1's largest lead after event 3 is 0.96).
  - After a gain-1 first install, tiny regrowths never bring it back: first1's lead is below 1 from event 2 in every seed (at most 0.94, and at most 0.68 from event 4).
- **Tiny regrowths carry most of the cost.**
  - first1 − gf1 = −1.42 / −1.48 / −2.45 pt (−1.78 ± 0.58).
  - A tiny first install with gain-1 regrowths costs nothing measurable: rgf1 − gf1 = −0.48 / −0.03 / +0.08 (−0.14 ± 0.30).
  - The costs compound: V3 − gf1 is −2.65 ± 0.75, against −1.93 ± 0.43 for the sum of the two. The interaction is −0.72 ± 0.32 pt, the same sign in 3 of 3 seeds, but with p ≈ 0.06 (t-test with 2 degrees of freedom).
  - One confound: first1's tiny regrowths install 1.3–4× smaller than V3's, so "tiny regrowths" is not quite the same treatment in both rows.
- **Mechanism.**
  - In first1 the tiny regrowths die (52 of 52 by epoch 50).
  - In rgf1 the gain-1 regrowths stay alive (0 of 52 dead), and the tiny first install grows faster than V3's but stays at a median |γ| of about 0.34 at epoch 50.
  - The `first` floor scope also floors later block-opening installs: V3's sequence opens a new block at events 7–16.
- **Early look (A2, events 1–3).**
  - The lead falls smoothly with the first install's floor, with a knee near F = 0.3 at event 1. Every F up to 0.7 keeps the lead above 1 through event 3 in every seed; F = 1 loses it from event 2.
  - At events 2–3 (event 1 comes before any floored regrowth), the first install's gain moves the score lead more than the regrowths' gain does (log2 main effects 1.58 and 1.41 against 0.51 and 0.77), with a narrowing margin.
  - Events 1–3 predicted first1's count exactly. But the epoch-8 train loss ranked the two factors the wrong way round: final accuracy says the regrowths matter more.
- Round 3's rgf0.2 (regrowths floored at 0.2) kept the lead (11 / 14 / 19). Its regrowths were small but alive, so of the two regrowth floors tried (0.2 and 1), only 1 ends it.

### 4. The optimiser: learning rate matters as much as Adam

**Creation of the event-0 lead** (A0, score lead, seeds 0/1/2):

| setting | score lead | realised eval lead | train loss, epoch 2 |
|---|---|---|---|
| Adam, lr 1e-3 (reference) | 3.18 / 3.58 / 3.58 | 1.06 / 0.59 / 0.85 | 1.446–1.462 |
| AdamW, lr 1e-3, decay 0.25 | 2.34 / 2.65 / 2.70 | 0.74 / 0.63 / 0.72 | 1.460–1.473 |
| Adam, lr 1e-4 | 1.33 / 1.54 / 1.61 | 0.47 / 0.02 / 0.34 | 1.701–1.715 |
| SGD, lr 0.05, decay 5e-4 (reference) | 0.49 / 0.48 / 0.39 | 0.52 / 0.85 / 0.61 | 1.485–1.496 |
| SGD, lr 0.05, no decay | 0.64 / 0.64 / 0.63 | 0.75 / 0.43 / 0.69 | 1.480–1.488 |
| SGD, lr 0.005, decay 5e-4 | 1.38 / 1.93 / 1.99 | 0.45 / 0.63 / 1.11 | 1.620–1.644 |
| SGD, lr 0.005, no decay | 1.50 / 1.87 / 2.09 | 0.53 / 0.71 / 0.93 | 1.618–1.642 |

- **At the reference learning rates, the plan's label is "Adam's normalised step".**
  - Adam and AdamW are above 1.5 and both SGD settings below 1, in 3 of 3 seeds.
  - Weight decay only scales the lead, by ×0.62–0.76.
  - The training state at epoch 2 is similar; what differs is the stage-0 score, 5–19× higher under Adam.
- **But at 10× lower learning rates the gap closes.** Both optimisers lead stage 0 (1.33–2.09), with less-trained networks.
  - So the lead depends on optimiser and learning rate together, not on Adam as such.
  - In every setting, the realised eval lead is below 1 in at least 2 of 3 seeds.
- **Keeping the lead (A1, A2).**
  - Under Adam, the ratio of V3's lead to gf1's falls with the first install's measured gain (Spearman −0.90 to −0.97 per event; at event 1 it is flat up to a gain of about 0.3).
  - At event 1, the SGD points fall on Adam's curve. SGD's first install grows its gain 2.5–4.3× faster (+0.23–0.33 from install to epoch 4, reaching 0.38–0.41, against +0.07–0.09 and 0.13–0.15 under Adam), and its ratios (1.39–1.79) lie inside the 95% interval of Adam's curve at that gain, though below its prediction (1.80–1.87) in all 3 seeds. This is consistent with round 3's lower retention under SGD coming from that faster growth, but does not show it.
  - At event 3, no gain measure puts both SGD settings on Adam's curve: with |γ|, SGD with decay falls below it (3 of 3 seeds); with the eval-mode gain, SGD without decay does (3 of 3). At event 2 one SGD point is off, within Adam V3's own scatter.
  - So the plan's label, "the optimiser acts through how fast the tiny gain grows", holds at event 1. After it, it holds only under the plan's pooled fit (0 of 18 SGD points outside, but all 9 SGD-with-decay residuals negative), not per event.
- **B4's trigger is met** by SGD at lr 0.005, with and without decay (3 of 3 seeds each). The two settings are close to duplicates: at lr 0.005, decay moves the lead by only ×0.92–1.03.

### 5. SGD with gain 1: the gain-1 recommendation generalises

On Adam V3's sequence under SGD, final test accuracy (%) and the recovered fraction f = (gf1 − V3) / (baseline − V3):

| seed | gf1 | V3 | baseline | f | gf1 − baseline (pt) |
|---|---|---|---|---|---|
| 0 | 90.64 | 89.22 | 90.96 | 0.82 | −0.32 |
| 1 | 89.84 | 87.86 | 90.09 | 0.89 | −0.25 |
| 2 | 87.01 | 85.37 | 86.88 | 1.09 | +0.13 |

- **"Generalises"** by the plan's rule (f ≥ 0.75 in 3 of 3), but only just in seed 0: 0.12 pt less for gf1 would flip it.
- The mean recovery equals Adam's on the same sequence (0.93 ± 0.14 against 0.95 ± 0.01), and gf1 − baseline is −0.15 ± 0.24 pt against −0.14 ± 0.02. The larger SGD spread comes mostly from gf1 − baseline (SD 0.24 against 0.02 pt), not from SGD's smaller denominators (1.5–2.2 pt against 2.1–3.6): over Adam's denominators, SGD's f would still have an SD of 0.09.
- **At the logs' one-epoch resolution, SGD does not keep the exact install longer.**
  - Gain-1 regrowths multiply their fan-out by a median ×883 in their first epoch under SGD, against ×384 under Adam.
  - After that first epoch, a gain-1 regrowth's fan-out is about the baseline's at the same event: ratio 1.00 under SGD, 0.99 under Adam.
- No SGD arm has a stage-0 score lead above 1 at any event, and all three would choose the same layer at 20 of 20 events in every seed, so on this sequence the gain does not move placement under SGD.

### 6. Dead capacity: tiny regrowths contribute nothing

Final ablation, cost = drop in final test accuracy (pt), seeds 0/1/2:

| arm | group | channels | raw | recalibrated |
|---|---|---|---|---|
| first1 | tiny regrowths | 544 / 544 / 576 | +0.00 / +0.01 / +0.00 | +0.00 / −0.04 / +0.01 |
| rgf1 | gain-1 regrowths | 529 / 514 / 480 | +76.6 / +73.6 / +66.6 | +23.7 / +28.5 / +29.2 |
| SGD gf1 | gain-1 regrowths | 404 / 354 / 294 | +64.3 / +68.6 / +72.7 | +22.0 / +27.4 / +29.9 |
| first1 | first installs | 96 / 96 / 64 | +77.7 / +76.4 / +72.0 | +60.1 / +61.2 / +58.6 |
| rgf1 | first installs | 96 / 96 / 64 | +69.5 / +65.5 / +67.9 | +34.4 / +22.3 / +29.5 |

- **"Dead capacity" holds**, raw and recalibrated, in 3 of 3 seeds.
  - first1's tiny regrowths are 85–90% of its grown channels: all 52 are dead, 44 are exact nulls, and zeroing them all costs at most 0.04 pt.
  - Zeroing rgf1's gain-1 regrowths costs 72.3 ± 5.1 pt raw and 27.1 ± 3.0 pt recalibrated.
- **Gain-1 regrowths matter less the later they come in the block.** In rgf1 and SGD gf1, each block's first regrowth costs a median 2.3–2.7 pt (recalibrated) and its fourth and later about 0.
- Raw costs overstate function because zeroing channels shifts the BatchNorm statistics: recalibrated costs are 2.3–3.2× smaller for gain-1 regrowths. Neither scale is additive across events.
- So in first1 the regrowths are parameters with no function, and by round 3's death counts (50 of 52 dead at epoch 50) nearly all of V3's are too.

### 7. B4, SGD at lr 0.005: a short lock-in, but a large cost that starts at the install

V3 and the baseline, free choice, SGD at lr 0.005 with decay 5e-4, 50 epochs, seeds 0–2. Two analysts and an adversarial verifier recomputed every number; 17 of 22 claims held as stated and 5 needed corrections, mostly wording, folded in.

| setting | V3 stage-0 events | baseline stage-0 events | V3 (%) | baseline (%) | V3 − baseline (pt) |
|---|---|---|---|---|---|
| SGD, lr 0.005 (B4) | 5 / 3 / 4 | 1 / 1 / 1 | 86.04 / 86.42 / 86.56 | 89.84 / 89.87 / 89.77 | −3.80 / −3.45 / −3.21 |
| SGD, lr 0.05 (rounds 2–3) | 0 / 0 / 0 | 0 / 0 / 0 | 91.30 / 90.91 / 90.95 | 91.24 / 91.01 / 92.66 | +0.06 / −0.10 / −1.71 |
| Adam, lr 1e-3 (round 2) | 10 / 13 / 20 | 2 / 2 / 1 | 86.49 / 85.97 / 82.19 | 90.54 / 90.95 / 90.95 | −4.05 / −4.98 / −8.76 |

- **The B4 rule fails on placement.** V3 grows stage 0 at 3–5 events, not 6 or more (0 of 3 seeds). Its accuracy half holds in 3 of 3: V3 − baseline is −3.49 ± 0.30 pt.
- **Data quality.**
  - All 6 runs finished on 2080 Ti nodes, in 41–50 minutes, with no rejected event.
  - The baselines are bit-identical to their stage-A probes through event 0.
  - V3 and the baseline share epochs 1–2 and event 0's statistics exactly.
- **Placement: a short lock-in.**
  - The three baselines grow the same sequence: S0B0 once, S2B1, then S2B0 18 times, with identical parameter counts.
  - V3 inserts 2–4 more stage-0 events before its S2B1 growth: 3 S0B0 regrowths and S0B1's first install in seed 0, 2 S0B0 regrowths in seed 1, and 3 in seed 2. It then follows the baseline's S2B0 path.
  - The score lead is above 1 exactly at the stage-0 growths, and ends after event 4, 2 and 3. Adam V3's lasts 10–20 events.
  - At V3's stage-0 events after event 0, the realised lead is below 1 at 7 of 9, in each mode.
- **Score against drop (120 events).**
  - The best-scored layer gives the best drop at 20% of events in eval mode and 21% in train mode, against about 12.5% for a random layer. For the baseline in eval mode it is at chance (7 of 60).
  - When it misses, the chosen layer gives up a median 18% of the best eval-mode drop and 37% of the best train-mode drop.
  - For the baseline, stage 0 has the best eval-mode drop at 28 of 60 events, but the score puts it first only at event 0.
- **The cost starts at the first install, before placement differs.**
  - At event 0 both arms grow S0B0 by 32 channels at s* = 2, and they have the same eval-mode network after the install. V3's new channels have |γ| 0.065–0.073, against 1.
  - With identical architectures, V3's train loss is already 0.064–0.074 nats higher at epoch 3, and 0.094–0.104 higher at epoch 4.
  - The gap peaks at +0.27 to +0.34 nats around V3's exit from stage 0 (epochs 8–12); the test-accuracy gap is at its worst, −14 to −17 pt, at epochs 9–13. The train-loss gap then narrows slowly, to +0.17–0.18 nats at epoch 50.
  - V3 ends underfitting: train loss 0.27–0.28, against 0.09–0.10.
  - At lr 0.05, the train-loss gap never exceeds 0.076 nats.
- **V3's S2B0 regrowths stay tiny.**
  - Its 42 S2B0 regrowths install at a median |γ| of 6.5e-3 and are at 6.3e-3 at epoch 50; none reaches 0.1.
  - Their fan-out stays at about 0.016, while the baseline's regrowths grow theirs from 0.015 to 0.119.
  - Their output scale (|γ| × fan-out) is about 900× below the baseline's regrowths, the same order as first1's dead regrowths.
  - But by round 4's measure they are alive (3 of 42 dead), and B4 ran no ablation, so whether they contribute is not measured.
- **Few regrowths die:** 6 of 50 at epoch 50, against 20 of 52 at lr 0.05, and none within 2 epochs of install.
  - The 6 are each block's first regrowth. In each case the block's next growth, at s* = 2–4, multiplied its fan-out ×28–195. That matches section 2's kill mechanism (B4 has no protection arm to test it).
- **Size.** V3 ends 6–13% smaller (2.07–2.21M parameters against 2.36M). This comes entirely from the 2–4 extra events it spends in stage 0 instead of S2B0, whose channels are cheaper (1,154 against 3,458 parameters per channel): every event adds 32 channels in both arms.
- **The lower learning rate costs both arms:** against lr 0.05, V3 loses 4.4–5.3 pt and the baseline 1.1–2.9 pt.
- **What B4 does not show.**
  - How the 3.2–3.8 pt split between the install and placement: no lr-0.005 run replays a common sequence. Only epochs 3–4 isolate the install.
  - Whether gain-1 installs recover the cost at lr 0.005: no such run exists.
  - Why the early deficit lasts at lr 0.005 but not at lr 0.05. V3's whole-network output scale, relative to the baseline, is just as small at lr 0.05 (0.19–0.37 against 0.23–0.26). Slower convergence at lr 0.005 is consistent with this but untested.

### 8. B6, growing the layer with the largest drop: V3 recovers most of its loss, with more capacity, but not to gain 1

Adam, free choice, seeds 0–2. At each event, grow the layer whose own line search gives the largest loss drop on the scoring batches: in train mode (installed train-mode loss, run first) or in eval mode. Partners: the round-2 V3 and baseline runs, which select by the score and are bit-identical up to event 0's choice. Three analysts and two adversarial verifiers recomputed every number; 35 of 51 claims held as stated and 16 needed corrections, mostly wording, folded in. A further checker compared this section with the evidence; its 15 fixes are folded in.

| arm | stage-0 events | final parameters (M) | accuracy (%) |
|---|---|---|---|
| V3, by score (round 2) | 10 / 13 / 20 | 1.70 / 1.55 / 0.92 | 86.49 / 85.97 / 82.19 |
| baseline, by score (round 2) | 2 / 2 / 1 | 2.08 / 2.06 / 2.20 | 90.54 / 90.95 / 90.95 |
| gf1, by score (round 3) | 2 / 2 / 2 | 2.07 / 2.06 / 2.12 | 90.80 / 90.94 / 90.26 |
| V3, by train drop | 1 / 0 / 0 | 2.88 / 1.87 / 2.50 | 90.73 / 89.39 / 89.35 |
| baseline, by train drop | 0 / 0 / 0 | 2.41 / 2.46 / 2.38 | 90.48 / 91.16 / 91.47 |
| V3, by eval drop | 13 / 0 / 0 | 1.53 / 2.40 / 3.14 | 88.73 / 88.84 / 90.46 |
| baseline, by eval drop | 5 / 3 / 4 | 1.57 / 1.89 / 1.87 | 90.44 / 90.93 / 90.26 |

**Rule verdicts.**
- **Train mode: "selection artefact"**, by the comparator reading, which governs: V3 grows stage 0 at 1/0/0 events and the baseline at 0/0/0. But the rule is met at a base rate of about 0: under train-mode selection the baseline never grows stage 0 and V3 grows it once (seed 0, event 10). The plan's own rule (at most 3 stage-0 events) also holds.
- **Eval mode: "partial".** V3 grows stage 0 at 13 events in seed 0 (13 against the baseline's 5 meets "survives") and at none in seeds 1–2 (0 against 3 and 4 meets "artefact"). The plan's rule fails in seed 0. Events 4–19 give the same verdicts.
- **Default path: the 1 pt rule fails in both modes.** Baseline-by-drop − baseline is +0.22 ± 0.29 pt (train, mixed signs) and −0.27 ± 0.37 pt (eval, same sign). Three seeds detect about 1.3 pt, so this does not show that selection is irrelevant.
- **Capacity: all four drop-against-score contrasts get the label "selection changes capacity"** (final parameters differ by more than 15% in at least one seed). V3-by-drop − V3 is +4.94 ± 1.97 pt (train) and +4.46 ± 3.31 pt (eval), positive in 3 of 3 seeds, with +21% to +240% more parameters in all but one run. It cannot be read as selection quality alone.
- **Held-out check: "reliable" in 12 of 12 runs.**
  - The chosen layer's held-out drop beats TINY's choice on average in every run. It is the held-out best layer at 53–55% of events, against 12.5% for a random layer and 2–11% for TINY's choice.
  - In train mode the test is weak for the baseline. TINY's choice is S0B0 at all 120 train-mode events, and for the baseline that install raises the train-mode loss at 59 of 60 held-out events. The informative runs are V3 in train mode (+0.004 to +0.006 nats per event, positive at 17–18 of 20) and all six eval-mode runs (+0.007 to +0.016).
  - The winner's curse is small. In train mode the chosen layer's drop shrinks on held-out images by 0.001 nats (12% of its drop), 0.0013 more than the other candidates', positive in 5 of 6 runs. In eval mode the excess is 0.0009 nats (1.8%), under 2 standard errors. Both are below the per-candidate noise (0.0020 and 0.0028 nats).

**Data quality.**
- All 12 runs finished with 20 events and no rejected event. Recomputing the rule from the logged searches reproduces the grown layer at 240 of 240 events, and no event fell back to the score.
- The 4 GPU prechecks are bit-identical to the seed-0 runs through epoch 2. They ran at commit 4dba1c21, whose harness is identical to 2d4fa3f2's.
- All 12 runs match their partners exactly in epochs 1–2 and in event 0's scores.
- Runs took 34–64 minutes, 10.0 GPU-hours in all.

**What changes for V3 in train mode** (placement, install gains and capacity change together; their shares are not measured).
- **Placement.** TINY's score still puts stage 0 first at every train-mode event; drop selection overrides it at 119 of 120. In V3, a stage-0 candidate keeps a median 6–10% of its eval-mode drop in train mode, against 16–24% in stage 3. V3 grows S3B0 at 11/13/7 events instead.
- **Larger install gains in late stages.** Under identity init a new channel's gain is s* times its running standard deviation, and that standard deviation rises with stage: per unit of s*, first installs get |γ| 0.040 in stage 0 and 0.42 in stage 3 (about 10×; 16–25× for regrowths). So V3's train-mode regrowths install at a median |γ| of 0.145, against 0.0087 under the score, and 31 of 45 install at 0.05 or more, against 1 of 52.
- **Few deaths.** Its 28 stage-3 regrowths sit at |γ| 0.28 at install and at epoch 50, and none dies. 8 of 45 regrowths are dead at epoch 50, all in stages 1–2, where its regrowths install at a median |γ| of 0.03–0.04. Under the score, 50 of 52 are dead.
- **Size.** It ends with +70% / +21% / +171% parameters against its partner, and the ratio is already 1.5–1.8 right after event 0.
- **But not to gain 1.** V3-by-train-drop − gf1 is −0.07 / −1.55 / −0.91 pt (−0.84 ± 0.74, negative in 3 of 3), and V3-by-drop − baseline-by-drop is −1.21 ± 1.28 (train) and −1.20 ± 1.23 (eval), against −5.93 ± 2.49 under the score. V3's train loss stays above baseline-by-train-drop's from epoch 3 in every seed.
- **Across the 6 V3-by-drop runs** (n = 6, confounded), final accuracy follows the number of dead regrowth channels (Spearman −0.97), stage-3 channels (+0.94) and parameters (+0.77). The two runs within 0.5 pt of the baseline (V3 train seed 0 and eval seed 2) are the stage-3-heavy ones with the most parameters.

**Eval mode can still lock V3 into stage 0.**
- In seed 0, stage 0 wins event 0 narrowly (drop 0.1009 against 0.0954 for S3B1; held-out lead 1.07) and then 12 more events (1, 6, 8–16 and 18), 13 in all.
- These are near-ties: at the 13 events the eval-mode lead is 1.00–1.32, with margins of 0.0002–0.0055 nats, against a median 0.0073-nat gap between the grown layer's scoring and held-out drops. The held-out images confirm stage 0's lead at 9 of 13 events; train mode puts it behind at 10 of 13.
- The score's stage-0 lead there is lower than in the score lock-in (median 1.23, against 1.40–2.12), apart from events 0–1 (3.18 and 2.83).
- The outcome is the score lock-in's: 10 of 11 stage-0 regrowths are dead within 2 epochs.
- It is not specific to stage 0. Seed 1 grows no stage 0, yet 13 of its 16 regrowths, in S2B1 and S1B1, end tiny and dead, and it ends level with seed 0 (88.84 against 88.73).

**The baseline under drop selection** grows a different network: in train mode, never stage 0, S2B1 at event 0 in every seed, and stage 3 at 3/4/5 events; in eval mode, stage 0 at 5/3/4 events. In train mode it is 3–12 pt ahead of its partner in epochs 3–6 (4–9 pt at epoch 3, peaking at 9–12 pt at epochs 4–6), after the partner's event-0 S0B0 install, which raises the baseline's train-mode loss. The lead falls to about 0–2 pt by epochs 12–16. The final difference is under 1 pt in either mode.

**Install-only pairs.** Where V3 and the baseline grow the same layer at event 0 with the same s* (6 pairs: S0B0 in 3 seeds, S1B1, S2B1 and S3B0 in one each), V3's train loss is 0.021–0.048 nats higher at epoch 4 when its install gain is 0.04–0.30, and 0.003 lower at S3B0, where its gain is 0.81.

**What B6 does not show.**
- How much of V3's recovery is selection and how much is the extra capacity: parameters differ by more than 15% in every drop-against-score contrast, and no run is capacity-matched.
- How V3's remaining 0.8–1.2 pt splits between the install and placement: no gain-1 or baseline run replays V3-by-drop's sequence.
- Whether the eval-mode lock-in recurs: it rests on 1 seed of 3.
- Whether the winning layer is more than noise when margins are small: selection margins (median 0.0007–0.0022 nats) are about the size of the scoring/held-out discrepancy.
- Why the new channels' standard deviation rises with stage: observed, not explained.
- Whether the dead regrowths contribute: B6 ran no ablation, so "dead" is the β/|γ| < −3 measure.

### What round 4 changes

- **TINY's first-order score is a poor guide to which layer to grow,** at least at this scale with BatchNorm.
  - The best-scored layer gives the best immediate drop at about 16% of events (25% in the full runs' train mode), against 12.5% for a random pick.
  - The score spreads far more across layers than the drop: median max/min 220–290× against 1.8× under SGD gf1, and 6–10× against 1.6–2.1× in the Adam full runs.
  - It holds in the gain-1 arms and at the baseline's first growth, not only for V3, so it matters for gromo's default path too. The baseline's later growths were not measured.
- **The stage-0 lock-in is a selection artefact.**
  - At Adam V3's events 1–3, the score puts stage 0 2.4–3.4× ahead of other layers, while its drop there is 0.78–1.04× (eval) and 0.34–0.77× (train) the best elsewhere.
  - Even Adam's event-0 score lead (3.2–3.6), shared by every Adam arm, shrinks to 0.59–1.06 in the eval-mode drop and stays below 1 in train mode.
- **Gain-1 installs are confirmed** as the way to grow with identity init, under SGD as under Adam (gf1 recovers 0.82–1.09 of the install cost). The regrowths' gain carries the accuracy (rgf1 − gf1 = −0.14 ± 0.30 pt, first1 − gf1 = −1.78 ± 0.58); the first install's gain only ends the stage-0 lead sooner (after event 1, against event 3 in rgf1).
- **Why tiny-gain regrowths die under kept-state Adam and SGD** is now known: the block's next growth multiplies their fan-out by the s*²·δW update. With Adam's reset most die earlier, before that growth: 49 of 52 in first1 and 39 of 52 in round-2 V3 within 2 epochs of install. Protecting them keeps them alive, with no consistent accuracy difference by epoch 8.
- **The lead's origin is optimiser and learning rate together,** not Adam alone.
- **Identity init's cost depends on the learning rate, not only on the lock-in (B4).**
  - Under SGD at lr 0.005, V3's lock-in lasts only 3–5 events, yet V3 loses 3.2–3.8 pt, against −0.6 ± 1.0 pt at lr 0.05.
  - The cost opens at the first install, while the two architectures are still identical, and V3's 42 S2B0 regrowths never grow out of their tiny gain (none reaches |γ| 0.1). Most regrowths also end tiny at lr 0.05, so this alone does not explain the learning-rate dependence.
- **Selecting the layer by its realised drop is not a substitute for gain-1 installs (B6).**
  - In train mode it removes V3's lock-in and gains V3 4.9 ± 2.0 pt. It comes with growing stage 3, where identity-init installs get 10–25× larger gains per unit of s*, and with a larger network (+21% to +171% parameters); how much each contributes is not measured.
  - V3 still ends 0.84 ± 0.74 pt below gf1 (3 of 3 seeds) and, on average, 1.2 ± 1.3 pt below the baseline under the same rule (2 of 3 seeds; seed 0 is +0.25).
  - In eval mode, near-ties can still lock V3 into stage 0 (1 seed of 3).
  - The drop is a reliable choice on held-out images (best layer at 53–55% of events, against 12.5% at random), but on gromo's default path it moves accuracy by under 1 pt, below what 3 seeds detect.
- **Conditional runs:**
  - **B4** ran (section 7). It fails its rule's placement half and holds its accuracy half.
  - **B6** ran (section 8): "selection artefact" in train mode, "partial" in eval mode, the default-path rule fails in both, and every drop-against-score contrast is labelled "selection changes capacity".
  - **B1** is not triggered.

## Setup

| | |
|---|---|
| Models | `resnet18`: pre-activation blocks, every block's hidden width starts at 0. `resnet18post`: conv-BN-ReLU blocks, starting at (8, 16, 32, 64). BatchNorm after every grown layer. |
| Optimisers | SGD: lr 0.05, Nesterov 0.9, weight decay 5e-4. Adam: lr 1e-3, no weight decay. Cosine schedule over 50 epochs, batch 128. The optimiser is recreated after every growth. |
| Growth | TINY every 2 epochs up to epoch 40, so 20 events. At most 32 neurons per event, threshold 1e-3, `legacy_normalization`. The line search covers {0} ∪ {2⁻⁸ … 2¹⁰} on 8 × 256 training images; statistics use 16 batches. |
| Arms | variant {baseline, V3} × scoring {eval, train} × 3 seeds |
| Hardware | 35 runs on an RTX 2080 Ti, 9 on an RTX 2080, 4 on an A100. Deterministic cuDNN, no TF32. 13–41 minutes per run (median 25). |

**Metrics, per growth event:**
- **gap** = installed loss − scored loss, on the scoring batches, in eval mode and in train mode.
- **survival** = std of the new channels after the norm ÷ (s* × their unit-scale std), on 256 held-out test images. A value of 1 means the amplitude is intact.
  - Eval-mode survival is 1 by construction in both variants, so it carries no information.
  - Only train-mode survival discriminates.

**Seeds are replicates, not pairs.**
- Same-seed runs on the same GPU type are bit-identical up to the first growth (40 of 40 pairs).
- On different GPU types they already differ at initialisation.
- In the cell with the large effect, only 2 of the 6 seed pairs share a GPU type, and those diverge in layer choice by the second or third event.
- The within-arm spread of final accuracy has a median SD of 0.20 pt (range 0.06–0.76).
- **Corrected 2026-12-17:** with the GPU type pinned, seeds are true pairs. The follow-up runs all use one GPU type.

## Final accuracy

Final test accuracy, mean of 3 seeds (%):

| | baseline, eval | baseline, train | V3, eval | V3, train |
|---|---|---|---|---|
| resnet18, SGD | 92.10 | 91.70 | 91.05 | 91.28 |
| resnet18, Adam | 90.76 | 90.41 | **85.75** | **86.73** |
| resnet18post, SGD | 93.96 | 93.91 | 93.90 | 93.96 |
| resnet18post, Adam | 92.63 | 92.48 | 92.30 | 92.19 |

V3 − baseline in points, pooled over scoring (6 V3 runs against 6 baseline runs per row):
- **p:** exact stratified permutation (400 relabelings, minimum 0.005).
- **Holm correction:** over 8 tests, these 4 rows plus the 4 matching train-versus-eval-scoring tests.
- **Bootstrap intervals:** with 3 runs per group they are too narrow, so trust the permutation p over them.

| | V3 − baseline | 95% bootstrap | p (Holm) |
|---|---|---|---|
| resnet18, SGD | −0.74 | [−1.09, −0.32] | 0.010 (0.07) |
| resnet18, Adam | −4.35 | [−4.68, −3.97] | 0.005 (0.04) |
| resnet18post, SGD | −0.00 | [−0.12, +0.10] | 0.98 (1.00) |
| resnet18post, Adam | −0.31 | [−0.45, −0.17] | 0.010 (0.07) |

**ResNet-18 with Adam.**
- Every V3 run (85.2–87.0) is below every baseline run (90.2–91.0). This is the only effect that survives the correction.
- **Corrected 2026-12-17:** V3 with eval scoring, seed 2, ends at 82.19% on a 2080 Ti; this grid used its A100 rerun (85.53%). On one GPU type the pooled difference is −4.78 pt, and every V3 run is still below every baseline run.
- It is not an A100 artefact: the three V3 runs on an RTX 2080 Ti (86.41, 86.49, 87.03) are also below every baseline.

**The smaller effects.**
- V3 is below the baseline in 5 of 6 same-seed comparisons with ResNet-18 + SGD, and in 6 of 6 with resnet18post + Adam.
- With 3 seeds each, these −0.3 to −0.7 pt effects are not established.

**Training loss.**
- V3 ends with a higher training loss than the baseline in all 8 variant comparisons, with complete separation each time.
- This includes resnet18post + SGD, where accuracy is equal and both reach 99.8–99.9% training accuracy. A slightly higher training loss is a general V3 trait.
- Only with ResNet-18 + Adam is it real underfitting: V3 reaches 88.7–92.6% training accuracy (last-epoch running mean over augmented batches) against 98.0–99.0% for the baseline, and its train–test gap is smaller.

**Model size does not explain the deficit across the grid.**
- V3 ends with more parameters than the baseline with ResNet-18 + SGD and with resnet18post + Adam, and still loses.
- V3 ends clearly smaller only with ResNet-18 + Adam: 1.55–1.84M parameters against 1.94–2.20M. There size and variant cannot be separated.
- With resnet18post + SGD it also ends slightly smaller (5.94–5.98M against 5.98–6.15M), at equal accuracy.

**resnet18post with SGD isolates the norm change.**
- V3 changes every install in train mode, the mode training uses: survival is about 1, while the baseline amplifies new channels 7–21×. In eval mode both variants pass s*·z through.
- Placement is nearly the same. V3 grows Stage 3 Block 0 at all 60 events. The baseline does the same in 59 of 60 eval-scored events, but sends 13 of 60 train-scored events elsewhere.
- Accuracy is the same. So keeping the amplitude intact in train mode, on its own, does not move final accuracy here.

## Why V3 loses with ResNet-18 and Adam

**V3 gets stuck growing stage 0.**
- V3 grows Stage 0 Block 0 at every event for its first 9–13 events, then moves to stage 2.
  - **Corrected 2026-12-17:** on a 2080 Ti, V3 with eval scoring, seed 2, never leaves stage 0 (20 of 20 events).
- The baseline leaves stage 0 after 1–2 events and is in stage 2 from epoch 4–6.
- Over 60 events per arm, stage 0 gets 34 (V3, eval scoring) and 29 (V3, train scoring) events, against 4 and 4 for the baseline.
- A stage-0 neuron costs about 3× fewer parameters than a stage-2 neuron (1154 against 3458). So through epochs 10–20 V3 runs at about half the baseline's parameter count.

**The cause of the lock-in: the first-order improvement stays high after a V3 install.**
- TINY picks the layer with the largest first-order improvement.
- With ResNet-18 + Adam, two epochs after a stage-0 install, the grown layer's improvement is still, in median:
  - 82% (eval scoring; range 37–395%) and 92% (train scoring) of its value at install, under V3;
  - 38% and 31% under the baseline. This rests on only 4 stage-0 installs per arm, individual values 9–59%.
- At the first event, across all four settings, the grown layer's next improvement is higher under V3 in 14 of 15 same-seed, same-GPU pairs. Only 2 of those pairs are ResNet-18 + Adam (5.3× and 3.6×). The effect also appears with SGD, where there is no lock-in.
- So a persistent improvement after V3 installs is general. It becomes a lock-in when the grown block is also the cheapest and the starting block.
- A plausible reading: at the first stage-0 growth, V3's new channels enter with a BatchNorm gain of about s*·σ ≈ 0.08 (estimated from survival, not logged), where the baseline's norm boosts them to unit scale. They therefore absorb little of the available improvement, and TINY keeps recommending the same block.
- **Corrected 2026-12-17** (follow-up sections 3 and 4):
  - The gain estimate holds where s* = 2: 0.078–0.082 (train scoring) and 0.074 / 0.072 (eval scoring, seeds 0 and 2). Eval-scored seed 1 picks s* = 1 and installs at 0.038, half the estimate. Those first channels survive.
  - It is mostly the later installs into the grown block that enter with even smaller gains and die (64 of 66 stage-0 regrowths collapse).
  - The 82% / 92% against 38% / 31% contrast mixes first growths with regrowths. After regrowths, both installs retain about 0.9 of the improvement; only the new-neuron share differs.
- The variant does not change how the improvement is computed. At the first event, baseline and V3 compute bit-identical improvement vectors.

**Why only Adam.**
- At epoch 2, Stage 0 Block 0's improvement relative to the largest block outside stage 0 is:
  - 2.6–4.1× per run with Adam, so both arms start in stage 0;
  - 0.26–0.49× per run with SGD, and no SGD run ever grows stage 0.
- The optimiser and the starting stage are therefore confounded.
- **Round 3:** partly separated. Forced to keep regrowing stage 0 with identity-init channels, SGD still never prefers it: 0 of 20 events in each seed (round 3, section 1).
- Post-activation ResNet-18 with Adam also starts in stage 0, yet V3 stays there only 2–5 events and loses only 0.3 pt. Starting in stage 0 is not enough on its own.

**Timeline (V3 − baseline, test accuracy):**
- −0.9 pt at epoch 4, not significant;
- −5.3 pt at epoch 5;
- a peak of −15 pt at epoch 16, holding at 12–14 pt to epoch 24;
- −5.4 / −4.5 pt at epoch 40;
- −5.0 / −3.7 pt at the end (eval / train scoring).

The gap narrows once V3 reaches stage 2 (epochs 20–28) and as the learning rate decays.

**Not settled.** Two observations do not fit a pure capacity account:
- The training-loss gap is already significant at epoch 4 (+0.027; stratified exact p = 0.005, the minimum). That is after the same first layer choice in every pair (Stage 0 Block 0, 32 neurons, identical improvement vectors) and before placement diverges in any pair. What differs at that point is the install itself.
- At matched parameter count, V3 still has the higher training loss in about 90% of matched epochs. This rests on effectively 3 seeds per mode.

So the small-gain install may slow training by itself, on top of the lock-in. The data cannot separate:
- **(a)** small-gain channels that training uses less;
- **(b)** the lock-in and the capacity it costs;
- **(c)** something specific to Adam: tiny gains, plus the state reset after every growth.

The BatchNorm gains and the two parts of the first-order improvement were not logged.

**Update 2026-12-17** (follow-up sections 2–4):
- (a) is observed in a strong form: identity-init regrowths mostly die. All runs use Adam, so this cannot be told apart from (c). **Round 3:** now separate. With SGD or kept-state Adam most regrowths stay alive, and the install still costs about 1.8 pt on V3's sequence.
- (b) holds and costs more: placement accounts for 53–71% of the final deficit.
- (c) remains untested. **Round 3:** (c) splits. The lock-in needs Adam but not its state reset; the fast death of regrowths needs Adam with the reset; the install cost on Adam V3's sequence needs neither (round 3, sections 1 and 2).
- The epoch-4 training-loss gap replicates in every pair (3 seeds × 2 scoring modes), after the same first choice (layer, 32 neurons, s*) installed in the two different ways.

## Scored versus installed

| | max \|gap\|, eval mode | max \|gap\|, train mode | train-mode survival, median [p10, p90] |
|---|---|---|---|
| baseline, eval scoring | 1.4e-6 | 0.32 | 17.6 [3.1, 43.8] |
| baseline, train scoring | 2.8e-6 | 0.40 | 7.5 [3.0, 40.8] |
| V3, eval scoring | 7.5e-8 | 1.05e-7 | about 1; 0.23–0.54 at first growths (side finding 1) |
| V3, train scoring | 7.8e-8 | 8.7e-8 | about 1 (minimum 0.98) |

**Baseline, train mode:**
- The installed loss is lower than the scored one in 58–87% of events. Standardising the new channels usually helps a little.
- A heavy positive tail reaches +0.40 nats.
- For the median event, |gap| is about 2% (train scoring) to 5% (eval scoring) of the claimed gain, both measured in train mode and pooled over arms.
  - Per arm, the median runs from 0.3% (resnet18post + Adam) to 15–21% (ResNet-18 + SGD).
- 17 of the 18 baseline events with |gap| above 0.015 nats are first growths of zero-width blocks in ResNet-18 (the other is −0.0151). At a first growth, the gain comes only from new neurons. Relative to the train-mode gain:
  - under train scoring, |gap|/gain has a median of 0.29 at first growths and exceeds 1 in 30% of them;
  - under eval scoring, 8 of 23 first growths had no train-mode gain at all, and the other 15 have a median of 0.38.
- 12 of the 14 baseline events whose train-mode loss rose at install are such first growths; the other 2 are small (+0.007 and +0.0001 nats).

**Why the baseline amplifies.**
- The baseline's norm amplifies new channels 3.5–35× (median per arm) because their pre-activation at s* is small. The std is 0.03–0.29 per arm, with pooled medians of 0.06 (eval scoring) and 0.13 (train scoring).
- In the toys it was 0.002–0.014, around √ε = 0.0032, which gave 59–316×. Here it is about 10× larger.

## Eval versus train scoring

**Different amplitudes.** Eval scoring picks smaller amplitudes: about 0.72× pooled. The effect is clear in ResNet-18 and absent for the resnet18post baseline.

**Eval-scored gains mostly do not show up in train mode.**
- Per event, eval-scored installs realise in train mode about a fifth of the gain they claimed in eval mode (median 0.24 baseline, 0.18 V3).
- Train-scored installs realise their claim in their own mode, exactly for V3 and at the median for the baseline. In eval mode they realise 1.25–1.29× their claim at the median.
- The exception is the ResNet-18 + Adam baseline: in aggregate it realises only 0.30 of its claimed train-mode gain, because of its first-growth gaps.
- Under eval scoring, per-arm means show the cost (on the scoring batches, in sample):
  - each install lowers the eval-mode loss by 0.037–0.067 nats;
  - it moves the train-mode loss by between −0.011 and +0.006 nats;
  - in the ResNet-18 + Adam baseline, eval-scored installs raised the train-mode loss on average.

**Eval-scored accuracy jumps are partly given back.**
- Eval scoring raises test accuracy at the event 1.7–4.7× more than train scoring. Test accuracy is measured in eval mode, the mode the line search tuned.
- In 6 of 8 eval-scored arms, 67–78% of the epochs right after a growth then lower test accuracy.

**Final accuracy does not move.**
- Over the whole grid the difference is +0.03 pt, with no cell separated.
- For the baseline, train scoring is slightly worse in all 4 settings (−0.05 to −0.40 pt, none significant).
- For V3 with ResNet-18 + Adam it may help (+0.98 pt), but V3 stays far below the baseline.

**Line-search curves.**
- Every accepted curve has an interior minimum.
- In eval mode the right side rises as s² (about 1e7 × the loss at s = 0 by s = 1024).
- In train mode it flattens into a plateau, because the batch statistics normalise the huge channels away.

## Side findings

Items 1–3 are about gromo itself and do not depend on the variant. Items 4–5 come from V3 runs.

1. **A block that starts at width 0 never updates its first BatchNorm before it is first grown.**
   - `GrowingBlock.forward` skips `pre_activation` (BN + ReLU) when `hidden_neurons == 0` and only calls it while storing input for statistics (`growing_block.py:326-328` at 118be45b). In eval mode that call does not update the running statistics.
   - So that BatchNorm's running statistics stay at their initial values (mean 0, variance 1). In eval mode it passes its input through un-normalised, while training will standardise it.
   - Growth statistics and line searches in eval mode, gromo's current practice, therefore score a block's first growth on the wrong input distribution.
   - This is the likely reason V3's survival drops to 0.23–0.54 at all 17 first growths under eval scoring, and nowhere else. It is also the likely cause of the baseline's two largest negative train-mode gaps under eval scoring. Both readings come from the code and the pattern; no run recalibrated that BatchNorm.
   - **Corrected 2026-12-17:** the follow-up fix confirms both readings.
     - With the fix, V3's survival at first growths is 0.98–1.01.
     - The baseline's large negative train-mode gaps at first growths disappear.
     - Placement changes, but final accuracy does not move detectably (follow-up section 5).
   - It affects gromo's ResNet whenever blocks start at width 0 with pre-activation (the default `use_preactivation=True`).
   - Four searches of gromo's issues found no report of it. It is not in our issue review either.
2. **Stage 0 ties are broken by index.**
   - In ResNet-18 the two zero-width Stage 0 blocks get exactly equal first-order improvements: Stage 0 has no downsampling, so both see the same input.
   - `select_best_update` (`torch.argmax`) breaks the tie by index, so at epoch 2 all 12 Adam runs grow Block 0.
   - Stage 0 Block 1 was never chosen in the 24 ResNet-18 runs. It was chosen 9 times in 7 resnet18post Adam runs.
   - **Corrected 2026-12-17:** in ResNet-18 it was chosen in 6 of the 38 follow-up runs, always after Block 0 had grown. The failed 2080 Ti copy of V3, eval scoring, seed 2, in this grid had chosen it too. The tie at the first event persists with the zero-width fix.
3. **Selection is concentrated.**
   - Stage 1 Block 0 was never chosen in any run.
   - resnet18post spends 429 of 480 events on Stage 3 Block 0.
   - The 32-neuron cap, not the statistical threshold, sets the growth size in 10 of 16 arms.
4. **The one rejected event** (s* = 0; resnet18post, Adam, V3, train scoring, seed 1, epoch 36) is an update that raises the loss on the scoring batches at every amplitude, although the statistics batches predicted a decrease.
5. **Where the out-of-memory errors happened.**
   - All three were ResNet-18 + Adam V3 runs, whose stage-0 lock-in made the 32 × 32 stage 224–416 channels wide. The baseline never takes it past 64.
   - Earlier I said all three failed in the growth statistics. Two of the three were most likely in the harness's test evaluation, batches of 1000, right after the epoch-16 growth took Stage 0 Block 0 to 256 channels. 1000 × 256 × 32 × 32 × 4 bytes is exactly the 1000.00 MiB that failed to allocate.
   - The third (1.83 GiB) matches a statistics tensor.
   - **Corrected 2026-12-17:** the two 1000 MiB failures were on the 8 GiB RTX 2080 (margpu028, 7.62 GiB usable). The third was on a 2080 Ti. All three had more memory reserved but unallocated (3.21, 3.21 and 4.29 GiB) than they requested, so fragmentation contributed to each.
   - With test batches of 250 and expandable segments, and only on 2080 Ti nodes, the follow-up had no failure. Its growth phase still peaked at 9.88 of 10.58 GiB in the longest lock-ins.
   - Only the 3 A100 reruns record memory. Their per-epoch peak is most likely dominated by the end-of-epoch test evaluation, inferred from its size.

## Limits

- **Few seeds.** A single arm-versus-arm comparison (3 vs 3) can never reach p < 0.10. So the per-arm "not significant" results, including every per-arm eval-versus-train result, are guaranteed by the design and are not evidence of no effect. Pooled rows (6 vs 6) can reach p = 0.005.
- **GPU confound.** Initialisation depends on the GPU type. GPU type is partly tied to arm: the 3 out-of-memory reruns had to run on an A100. The follow-up removes it for the ResNet-18 + Adam cell.
- **Narrow settings.** One learning rate per optimiser, one schedule, one dataset. **Round 3:** this limits hypothesis (c). Adam and SGD also differ in learning rate and weight decay, so "needs Adam" means this Adam setting against this SGD setting.
- **No V1 or V2 alone.** The lock-in prediction is that identity init (V2) drives it and honest scoring (V1) does not. Untested. **Corrected 2026-12-17:** tested and confirmed.
- **Not logged:** BatchNorm gains, the two parts of the first-order improvement, checkpoints. The follow-up logs the first two.
- **In-sample measures.** The scored, installed and realised losses use the line-search batches.

## What this changes

**In `2026-12-norm-growth.md`, section 5 item 1** recommends "per-channel scoring, then the amplitude after the norm" for BatchNorm.
- V3, which is exactly that combination, costs 4.35 pt in one setting and gains nothing elsewhere at CIFAR scale. Do not make it gromo's default.
- Which part is responsible is untested. **Corrected 2026-12-17:** identity init, the amplitude after the norm, carries all of it.
- **Round 3:** more exactly, the small BatchNorm gain that identity init installs. Raising that gain to at least 1, with the scale moved to the fan-out (gf1), removes the loss to within 0.2 pt with Adam.
- Honest scoring has little room to help: the baseline is already exact in eval mode and close in train mode, apart from first growths.

**The 46× gap does not appear in the default ResNet setting.**
- The prototype's 46× came from `track_running_stats=False`. With running statistics in eval mode, the baseline is exact.
- The setting that matters is train mode, and there the large gaps are at first growths.

**The zero-width BatchNorm (side finding 1) is a better candidate for an upstream fix than V3.**
- It is small and it affects the default path.
- It likely distorts how eval-mode growth scores a block's first growth.
- Whether it changes which layer is chosen is untested. Same-seed pairs pick the same first layer under both scoring modes in 12 of 13 cases, and eval-mode improvements are larger than train-mode ones for every block, in both models.
- **Corrected 2026-12-17:** it does change placement, toward zero-width blocks in 7 of 7 informative pairs. Final accuracy does not move detectably with 3 seeds.
- A fix could run `pre_activation` on the zero-width path, or recalibrate before scoring.

**Next experiments, cheapest first.** A ResNet-18 run takes 13–23 minutes on a 2080 Ti. **Done 2026-12-17:** all four, with the replay run for 3 seeds and 50 epochs, and V2 with eval scoring for seed 0 only. For the next round, see the follow-up section "What the follow-up changes".
1. **Replay placement**, 1 seed, 16 epochs:
   - V3 with Adam, forced onto the baseline's layer sequence;
   - the baseline forced onto V3's sequence;
   - log the new channels' gains and the two parts of the improvement.

   The 15-pt gap at epoch 16 dwarfs the noise. This separates lock-in and capacity (b) from the install itself (a, c).
2. **V2 alone and V1 alone** with ResNet-18 + Adam, 3 seeds: 9 runs.
   - V2 alone runs in both scoring modes.
   - V1 alone runs with train scoring only: under eval scoring it normalises the new channels with running mean 0 and variance 1, which reproduces the baseline.
3. **Fix the zero-width BatchNorm** and rerun the baseline with eval scoring on ResNet-18, both optimisers, 3 seeds: 6 runs, plus 1 train-scored run as a bit-identity control.
   - Train scoring cannot change: it uses batch statistics, and a zero-width block outputs zeros whatever its BatchNorm holds.
   - This tests whether the fix changes placement or accuracy.
4. **Pin the GPU type** for the ResNet-18 + Adam cell, so its seeds become true pairs.
