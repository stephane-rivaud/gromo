# BatchNorm growth, round 4: plan

> **Status 2026-12-18.** Stage A (72 probes) and B2/B3 (9 full runs) ran on commit 977c112c; results are in `2026-12-bn-growth-cifar.md`, section "Round 4", with evidence in `evidence/bn-cifar/round4/`. B6 and B4 were triggered. B4 ran (indices 153–158, commit dd706ffc; results in the CIFAR note, Round 4, section 7). B6 ran both modes, drop-train first (indices 159–170, commit 2d4fa3f2; design below, results in the CIFAR note, Round 4, section 8). B1 is not triggered.

2026-12-17. Builds on `2026-12-bn-growth-cifar.md`, section "Round 3". Three agents reviewed a first draft: code feasibility, experimental design, and value. This version folds in their changes, and the numbers it relies on were rechecked against the JSON files. The reviewers' scripts are in the scratchpad (`bn-cifar/wf6/`), which is not durable.

None of this is needed for the BatchNorm recommendation: keep a gain-1 install, and the zero-width BatchNorm fix stays the upstream candidate. Round 4 asks why the lock-in happens and whether TINY's layer choice can be trusted.

## What changed from the draft

- **A new main question: does TINY's score pick the layer that helps most?** The existing runs contain 21 growth decisions where two runs of the same seed faced a bit-identical network, with the same scores, and grew different layers because one of them was forced. That allows comparing the drop each layer actually gave. Recomputed independently from the JSON files:
  - At V3's three lock-in decisions (Adam, seeds 0–2), TINY's score put Stage 0 Block 0 2.96–3.38× ahead of Stage 2 Block 1. The realised drop was 0.86–1.61× that layer's in eval mode and 0.21–0.66× in train mode.
  - With gain-1 installs (baseline, gf1, baseline with kept state), the higher-scored layer gave the larger train-mode drop at 9 of 9 decisions, but the larger eval-mode drop at only 3 of 9.
  - So the score overstates stage 0 at V3's lock-in in both modes, and which mode measures the true gain is itself open. A line search on every candidate layer, in both modes and logged without changing training, measures this at every growth. Whether Adam's stage-0 lead at the first growth reflects a real gain matters for gromo's default path too, since the baseline follows it for 1–2 events.
- **Probes replace most full runs.** The kill mechanism and the first-install question are decided in the first 8–10 epochs.
- **Probes copy V3's first four choices.** They force events 0–3 into Stage 0 Block 0 (layer 0), where Adam V3's first six growths go in every seed, and stop after epoch 8, at which point the score leads have separated. The Adam V3, Adam gf1, SGD V3 and kept-state probes then have bit-identical twins from round 2 or 3 through event 3, which is the built-in check. Probes without a full twin, such as SGD gf1 and the new floors, share at least event 0's scores with one.
- **Rules rewritten.** Three of the draft's five rules had wrong denominators or thresholds:
  - the kill rule counted 11 first regrowths, but the replay arm has 6;
  - the optimiser rule mixed up creating the stage-0 lead with keeping it;
  - the first-install rule's threshold equalled V3's own minimum.
- **Cut:** the SGD baseline replaying SGD V3's sequence (it cannot resolve the effect at n = 3), and the 14 extra-seed runs (no conclusion depends on them).

## Questions

1. **Score against realised drop.** At each growth, does the layer with the best first-order score also give the best loss drop? Most of all at Adam's first growth (every arm) and at V3's lock-in decisions.
2. **Kill mechanism.** Does a growth's update of conv2's existing weights (s*² × the optimal delta) kill the previous tiny-gain regrowth of the same block?
3. **First install against regrowths.** Does the first install's gain alone decide the lock-in? And how is V3's install cost split between a tiny first install and tiny regrowths?
4. **Optimiser.** Two parts:
   - What creates Adam's stage-0 lead at event 0: Adam's normalised step, or the absence of weight decay?
   - What lets a tiny-gain install keep that lead?
5. **SGD and gain 1.** Does raising the gain to at least 1 remove identity init's install cost under SGD too (−1.83 pt on Adam V3's sequence)?
6. **Dead capacity.** Do tiny regrowths contribute anything at the end of training?

## New logs and options (harness only)

All new code paths must do nothing at their defaults, so that a round-3 configuration reproduces bit for bit.

1. **`--line-search-all`** (logging only, question 1).
   - Runs after `compute_optimal_updates` and before selection, because selection deletes the other layers' updates.
   - For each of the 8 layers: set that layer's scaling factor to s and every other layer's to 0, since the ResNet's extended forward runs every block's extension. Normalise the update, and restore it afterwards (the normalisation is not idempotent); a check that every tensor is restored stops the run otherwise. Record the eval-mode curve on the same 20 amplitudes as the main line search, so the chosen layer's curve must equal it, and both modes' losses at that layer's own best s.
   - The baseline's extended forward passes new channels around the BatchNorm, while its install batch-normalises them, which differs in train mode. So the baseline's installed train-mode loss is measured under V1, whose extended forward normalises as the install does (`loss_best_train_installed`). The chosen layer's installed losses are compared with the search's in every event.
   - Derived: the realised lead, meaning the best stage-0 drop over the best drop outside stage 0, next to the score lead.
   - Cost: about 2.3–3.4 training epochs per growth event, so +12–22 minutes per full run and +1–3 minutes per probe.
2. **`--stop-after-epoch N`.**
   - Keeps the cosine schedule over `--epochs`, so a probe's prefix equals a full run's.
   - Stops after epoch N's growth and sets status `stopped`.
   - Stopped runs cannot serve as replay sources.
3. **`--optimizer adamw`** with an explicit `--adamw-weight-decay`.
   - It decays every parameter, BatchNorm included, as the SGD branch does.
   - A decay of 0.25 at lr 1e-3 matches SGD's per-step shrink: 2.5e-4, checked numerically to ×0.823 against ×0.824 over 780 steps.
   - The adam and sgd branches stay byte-identical.
4. **`--gain-floor-scope first`:** floor only block-opening installs (width − added = 0). The floor condition at `cifar_growth.py:1014` must be rewritten; adding the choice alone would silently run the regrowth scope.
5. **Post-growth channel state:** every tracked event's channel state right after the growth, after any floor or protection, recorded in `main()` before the test evaluation. The end-of-epoch record just before growth is the "before" side.
6. **`--protect-regrowth-fanout TAU`** (question 2). Inside `grow_once`, right after `apply_change`:
   - record the installed loss without protection;
   - restore conv2's pre-growth columns for channels of earlier regrowth ranges of the grown block with |γ| < τ. First-install channels are never protected.
   - then measure the gap and the installed state as usual, and log the number protected and the loss given up.

   `apply_change` changes the existing entries of conv2's weight and nothing else, and appends new columns at the end, so the restore is exact and complete.
7. **Final ablation** (question 6). After `final_test`:
   - for each tracked event and for groups (tiny-gain regrowths; gain-1 regrowths; first installs), zero the channels' fan-out and evaluate the test set;
   - evaluate again after recalibrating the BatchNorm running statistics on 50 training batches;
   - restore weights and buffers, and check that a re-evaluation equals `final_test` exactly.
8. **Configurations.**
   - Every new key gets its default in `base` and an explicit value in every round-4 index, so no command-line flag leaks across an array.
   - A per-configuration `force_source_dir` overrides the command line.
   - Run names encode every non-default value: `_lr…`, `_wd0`, `adamw…`, `_stopN`, `_prot…`, `fgf…` for the first-install floor, `_lsall`. A check asserts that names are unique over all indices.
9. **sbatch:** one probe per task, with no packing. Probes take 1–3 minutes.
10. **Conditional, only if B6 runs:** `--select-by realised` grows the layer with the best train-mode drop among all candidates.

**Checks before submission.**
- CPU smoke runs, plus a longer CPU configuration that reaches the protection path: growth every epoch, layers 0,0,0,0 forced, kept state, τ = 10.
- Default-flag JSONs of the old and new harness must be bitwise equal.
- AdamW with decay 0 must equal Adam.
- A stopped run's prefix must equal the full run's.
- With line-search-all on and off, the line search, s* and every loss must be equal.
- On the cluster, the reference probes must reproduce their round-2/3 twins (losses and growth vectors through event 3) before any other probe is read.

## Stage A: probes (72 short runs, about 30 minutes at 16 GPUs)

All with `--line-search-all-candidates` and the post-growth log, eval scoring, seeds 0–2.

**A0. Where the stage-0 lead comes from (question 4, first part), 21 probes.** The baseline, stopped after the epoch-2 growth (event 0). The event-0 lead does not depend on the install. Settings:

| setting | role |
|---|---|
| Adam, lr 1e-3, no decay | reference (lead 3.18 / 3.58 / 3.58) |
| AdamW, lr 1e-3, decay 0.25 | Adam step with SGD's shrink |
| SGD, lr 0.05, decay 5e-4 | reference (lead 0.49 / 0.48 / 0.39) |
| SGD, lr 0.05, no decay | SGD step without decay |
| Adam, lr 1e-4 | learning-rate modifier |
| SGD, lr 0.005, decay 5e-4 | learning-rate modifier |
| SGD, lr 0.005, no decay | learning-rate modifier |

**A1. Keeping the lead (question 4, second part), 24 probes.** V3 and gf1, events 0–3 forced to layer 0, stopped after epoch 8. Four settings: the Adam and SGD references, AdamW 0.25, and SGD without decay. Twins:
- Adam V3: the round-2 free runs;
- Adam gf1: the round-3 gf1 replays;
- SGD V3: the round-3 SGD replays of Adam V3's sequence.

**A2. The first install's gain (question 3), 18 probes.** Adam reference, events 0–3 forced to layer 0, stopped after epoch 8.
- First-install floor (scope `first`) at F ∈ {0.2, 0.3, 0.5, 0.7, 1}. F = 1 is first1's prefix.
- rgf1: regrowths floored at 1, first install not.
- V3 (no floor) and gf1 come from A1.

**A3. Kill mechanism (question 2), 9 probes.** Stopped after epoch 8, on Adam V3's sequence.
- Adam V3 with kept state: control and protected (τ = 0.05).
- SGD V3: protected. Its control is A1's SGD V3 probe, which is the same configuration.
- In all six round-3 twins, the first regrowth (event 1) has gain about 0.012 just before event 2. Event 2 grows the same block with s* = 1 (Adam) or 2 (SGD). By the next record the regrowth's fan-out is ×17–19 (Adam) or ×128–155 (SGD) and 84–100% of its channels are dead.
- The protected arm equals its control up to event 2's growth, so the tests are paired.

## Stage B: full runs (50 epochs)

All with line-search-all, the post-growth log and the final ablation.

**B2. First install against regrowths (question 3), 6 runs.** Adam, on V3's sequence, seeds 0–2. With V3 and gf1 from round 3 this completes a 2×2 at floor 1:

| | regrowths tiny | regrowths floored at 1 |
|---|---|---|
| first install tiny | V3 (round 3) | rgf1 (new) |
| first install floored at 1 | first1 (new) | gf1 (round 3) |

**B3. SGD and gain 1 (question 5), 3 runs.** SGD gf1 on Adam V3's sequence.

**Conditional, decided after stage A:**
- **B6, 6 runs (question 1).** V3 and the baseline, Adam, free, selecting by realised drop. Triggered if score and realised rankings disagree at 30% of events or more.
- **B4, 6 runs per setting, at most 2 settings.** V3 and the baseline, free, under a setting whose event-0 lead crosses 1 against its optimiser family's reference.
- **B1, at most 6 runs.** Full kill-mechanism runs, only if A3 is ambiguous.

## Decision rules (fixed before the runs)

- **Question 1, score against realised drop.**
  - Report, per probe and event, the score lead and the realised lead, both eval-mode and train-mode.
  - "The lock-in is a selection artefact" if, under V3 at events 1–3, the realised lead is below 1 at half or more of the events where the score lead is above 1.5, in at least 2 of 3 seeds.
  - "Adam's first-growth lead is real" if the realised lead at event 0 is above 1 in 3 of 3 seeds in the Adam reference.
- **Question 2, kill mechanism.**
  - (a) Across the 6 control kills, the fan-out from the record before growth to the state right after it jumps at least ×5 in at least 5. Report the jump against s*²/|γ|.
  - (b) In the protected arm, at most 1 of the 6 first regrowths is dead at epoch 8; 2–4 is partial.
  - The controls must reproduce their twins, with all 6 dead.
  - If protection gives up more than half the scored loss drop, the growth itself changed; say so.
- **Question 3, first install against regrowths.**
  - On V3's sequence (B2), count events 1–19 with a score lead above 1.
  - "The first install decides" if first1 has at most 2 in every seed and rgf1 at least 9 in every seed.
  - "Regrowths decide" if rgf1 has at most 2.
  - "Tiny regrowths re-create the lead" if both have 5 or more.
  - Accuracy: first1 − gf1 is the cost of tiny regrowths, and rgf1 − gf1 the cost of a tiny first install. gf1 − baseline on this sequence is −0.14 ± 0.02, so 3 seeds resolve them.
  - A2 gives events 1–3 early.
- **Question 4, optimiser.**
  - (i) Creation, from the event-0 lead at the reference learning rates:
    - "Adam's normalised step" if Adam and AdamW are above 1.5 in 3 of 3 seeds and both SGD settings are below 1;
    - "weight decay" if SGD without decay is above 1.5 and AdamW below 1;
    - otherwise, the pattern without a label.
  - (ii) Keeping the lead: plot the ratio of V3's to gf1's leads at events 1–3 against the first-install channels' measured gain at epochs 4 and 6, pooled with A2. "The optimiser acts through how fast the tiny gain grows" if the SGD points fall on Adam's curve. Round 3 already shows retention under SGD (V3/gain-1 ratio 1.6–1.8, against 2.5–2.6 under Adam), so retention is not Adam-only.
- **Question 5, SGD and gain 1.** Per seed, the recovered fraction is (gf1 − V3) / (baseline − V3), on Adam V3's sequence.
  - "Generalises" if it is at least 0.75 in 3 of 3 seeds.
  - "Fails" if it is at most 0.25 in 2 of 3.
  - Otherwise "partial".
  - Also report the gain-1 channels' fan-out growth in the first epoch under SGD, which may keep the exact install longer than Adam does.
- **Question 6, dead capacity.** "Dead capacity" holds if zeroing all tiny-gain regrowths of first1 costs under 0.5 pt, and under 20% of what zeroing rgf1's gain-1 regrowths costs on the same sequence. Report both the raw and the recalibrated cost.
- **B4 trigger and prediction:** V3 free grows stage 0 at 6 or more events while the baseline grows it at 3 or fewer, and V3 − baseline ≤ −1.5 pt in 3 of 3 seeds.
- **B6 rule:**
  - V3 selecting by realised drop grows stage 0 at at most 3 events per seed: the lock-in is a selection artefact.
  - Selection matters on the default path if baseline-by-drop − baseline is at least 1 pt in size, with the same sign in 3 of 3 seeds.

## Cost

| | runs | GPU time | wall time at 16 GPUs |
|---|---|---|---|
| Stage A probes | 72 | about 4–5 h | about 30 min |
| Stage B fixed (B2, B3) | 9 | about 6–7 h | about 45–50 min |
| Conditional (B6, B4, B1) | up to 24 | up to about 10 h | up to about 1 h 30 |

- The fixed stage-B runs go first (indices 144–152), then stage A (72–143, at most 16 at a time); the conditional runs wait for stage A.
- Memory: the B2 runs on V3's sequence for seed 2 grow stage 0 at 18 events (up to 576 channels), against the 9.44–9.88 GiB of the widest earlier runs; the search runs after the statistics are freed, so it should not raise the peak. Watch the first wave's growth peaks.

## Order of work

1. Code the harness changes and the checks above. Commit and push to `proto/bn-growth` on the fork.
2. Submit B2/B3, then stage A, on margaret, 2080 Ti nodes only (follow-up indices 72–152).
3. Verify the reference twins, then apply the rules.
4. Decide B6, B4 and B1 by their triggers.
5. Analyse with analysts and verifiers, and write the results into the CIFAR note as "Round 4".

## B6 design (2026-12-18)

B6 asks whether the stage-0 lock-in and the baseline's accuracy change when the layer is chosen by the loss drop it actually gives, instead of by TINY's score. Three reviewers (code, experimental design, numbers) and an adjudicator checked a first draft against the harness and the round-4 JSON. All 15 findings were upheld or partly upheld and are folded in below. Their scripts are in the scratchpad (`bn-cifar/r4/b6review/`), which is not durable.

**Mechanism.** A new option `--select-by`: `score` (default, unchanged), `drop-train` or `drop-eval`.
- It needs `--line-search-all`, and it excludes `--force-layers` and `--force-from-run`. It does not key on `--force-source-dir`, which the sbatch passes to every index.
- `drop-train` refuses V2, whose installed train-mode loss is not measured.
- `select_by` gets its default in `base`, so no command-line value leaks into earlier indices.

**What gets chosen.**
- At each event, after the all-candidate search and before selection, each candidate's drop is its loss before growth minus its loss at its best amplitude, in the chosen mode.
- In train mode the drop uses the installed loss (`loss_best_train_installed`). For the baseline this loss is measured under V1, because its pass-around forward differs from its install in train mode, by up to 0.26 at event 0.
- Only candidates with a best amplitude above 0 can be chosen. Such a candidate's eval-mode drop is always positive, while its train-mode drop can be negative (at 1 of 381 round-4 events, none under Adam).
- The eligible candidate with the largest drop is grown, even if that drop is negative. Ties go to the lowest index, as in TINY's own argmax: layers 0 and 4 tie exactly at event 0, while both stage-0 blocks are empty.
- If no candidate has a positive amplitude, TINY's choice is kept and rejected as now. This has not happened in round 4.
- The chosen index goes to the same `select_update` call as a forced layer, but as a local variable, so `forced` stays false. `free_choice_index` keeps TINY's choice. Each growth record adds `selected_by` (including the fallback) and the per-candidate `drops`.

**What gets installed.** The amplitude is still TINY's own line search in eval mode, so the growth installed is the one the search measured. At every round-4 event without protection, the search predicts the install to within 6e-7 in eval mode and 1e-7 in train mode (exactly, in train mode, at first installs). On the GPU the baseline's search was measured only at event 0; on CPU (check C2) its regrowths match to 1.2e-7.

**Which mode.** The modes choose different layers. In the Adam full runs, the eval-best and train-best layers by drop coincide at 19% of events (27% with SGD included).
- `drop-train` selects by the train-mode loss of the growth actually installed: what the next training step starts from. It is measured at the amplitude chosen in eval mode, which is not that layer's best amplitude in train mode.
- `drop-eval` selects by TINY's own line-search objective, applied across layers. Its loss uses the running statistics from before growth, which training overwrites within the first epoch.
- The past twins favour `drop-train`. These are 24 pairs of runs that faced a bit-identical network and grew different layers.
  - The sign of the train-mode drop difference matches the next epoch's test-accuracy difference in 19 of 24 pairs, against 11 of 24 for the eval-mode difference.
  - Where the two disagree, train mode is right in 9 of 10.
  - This evidence is narrow: most pairs are the same decision, stage 0 against S2B1 at events 0–2, and the outcome is the next epoch, not final accuracy.
- The event-0 choices are already known from the stage-A probes:
  - `drop-train` grows S3B0, S3B0 and S2B1 for V3, and S2B1 in all three seeds for the baseline.
  - `drop-eval` grows S0B0 (layers 0 and 4 tie), S1B1 and S3B0, for both.
  - So most runs leave their partner at event 0, and the contrasts stay paired only through the seed: initial weights, data order, and the statistics and scoring draws.
- Even on networks without a score lead, drop selection grows stage 0 often. On the six Adam gain-1 full runs (B2, on V3's sequence), stage 0 has the largest eval-mode drop at 5–8 of 20 events, and the largest train-mode drop at 0–4. A random pick of the 8 layers gives 5.

**Held-out check.** The drop is measured on the 2048 images that also chose the amplitude, and selection keeps the largest of 8. The gap between the best and second-best candidate (median 0.0023 in eval mode, 0.0016 in train mode) is about the size of one drop's sampling error (median 0.0024). So the choice may follow noise.
- **Where the images come from.** In the training loop, right after the scoring images are drawn and before the training images move to the CPU, 2048 other training images are drawn. They are disjoint from the scoring images and come from their own generator on the device, so no existing random stream changes. They are passed through `grow_once` to the search, and deleted with the other batches.
- **What is measured.** The search measures, for every candidate, the same quantities on them: the loss before growth in both modes, the eval-mode loss at its best amplitude, and the installed train-mode loss there (under V1 for the baseline, in the same `try`/`finally`).
- **When it runs.** It runs behind its own switch, which `--select-by drop-*` turns on. It adds about 10% to the search.
- **Reading.** Per event, the held-out drop of the chosen layer minus that of TINY's choice (0 when they agree). The drop selection counts as reliable if this is positive on average in every run. Also reported: how often the chosen layer is the held-out best, and how much its drop shrinks on the held-out images.

**Runs.** For each mode: V3, then the baseline, Adam, eval scoring, free choice, 50 epochs, seeds 0–2, so 6 runs.
- `drop-train` runs as indices 159–164 and `drop-eval` as 165–170.
- Names end in `_seldrop-train` or `_seldrop-eval`.
- Partners: indices 1, 7 and 13 (V3), and 0, 6 and 12 (baseline).

**Checks before submission.** On margaret's CPU partition, as an array:
1. With default flags, a short configuration gives a JSON bitwise equal to commit dd706ffc's.
2. **Whole-run check of the new code** (like C2): the new harness with `--select-by score --line-search-all` and the held-out pass on is checked against dd706ffc with `--line-search-all`. On the short V3-Adam and baseline-SGD configurations, every epoch and growth record must be equal; only the new keys may differ.
3. **Selection.** Short `--select-by` runs of V3 and the baseline in both modes, with at least one regrowth per run (otherwise lengthen to `--epochs 10 --last-growth-epoch 9`). At every event:
   - the grown layer is the largest recorded drop among candidates with a positive amplitude, lowest index on ties;
   - the installed losses match the search to within 1e-5 in both modes.
4. **Fallback.** A run with `--amplitudes 0`: every event keeps TINY's choice and is rejected, `forced` is false, and `selected_by` records the fallback.

Then on the GPU, before the array: one run stopped after epoch 2 for each of V3 and the baseline in each mode. Its event-0 search must equal that of the Adam baseline probes (indices 72–74) and the Adam V3 probes (93–95). This is also the device test, which CPU runs cannot give.

**Rules.** The plan's two rules stay, and their verdicts are reported. The following are fixed before the runs and govern the reading:
- **Stage 0.** The plan's threshold of 3 events came from score-selected baselines. Drop selection has its own base rate for stage 0, so B6's own baseline in the same mode and seed is the comparator:
  - "selection artefact" if V3-by-drop grows stage 0 at no more than baseline-by-drop's count + 2, in 3 of 3 seeds;
  - "the lock-in survives drop selection" if V3-by-drop grows it at 6 or more events and at least baseline-by-drop's count + 4, in 3 of 3 seeds;
  - "partial" otherwise.

  Report the counts for events 0–19 and 4–19, the stage-0 channels, and each run's event-0 choice.
- **Accuracy.** The 1 pt of baseline-by-drop − baseline is the mean over the 3 seeds, with the same sign in each. Also report V3-by-drop − V3.
  - Three seeds reliably detect about 1.3 pt or more (paired per-seed SD about 0.3–0.4 pt), so a contrast under 1 pt does not show that selection does not matter.
- **Capacity.** Drop selection grows stage 3, which the score never grows under Adam and which costs 6–8× more parameters per channel than stage 0 (2–2.7× more than stage 2). Report final parameters and channels per stage next to each partner, per seed. If final parameters differ from the partner's by more than 15% in any seed, the contrast is labelled "selection changes capacity", not "selection quality". A budget-matched arm is decided only after the runs, and only if that happens.

**Cost.** B2's runs took 51–61 minutes with the all-candidate search. The held-out pass adds about 3 minutes, and a free baseline may grow wider, so count on 1 h to 1 h 10 per run.
- Each mode costs about 6–6.5 GPU-hours and about 70 minutes of wall time with its 6 runs in parallel.
- Both modes cost 12–13 GPU-hours. With B4 (about 6 h), the conditional runs exceed the plan's budget of 10 h.

**Recommendation: both modes, 12 runs, `drop-train` first.** One mode answers only half of question 1: the modes agree at 19% of Adam events. If only one runs, it should be `drop-train`, which the twins favour.
