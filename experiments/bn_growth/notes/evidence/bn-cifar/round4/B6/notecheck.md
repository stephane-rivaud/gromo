# Check of the B4 and B6 text in the CIFAR note (2026-12-18)

One adversarial checker compared the note's new B4 and B6 text with:
- the verified claims in `B4/analysis/` and `B6/analysis/digest.txt`;
- the raw JSON.

It recomputed the tables, rule verdicts, indices, commits, run times, finals, parameter counts, sequences and references. They all matched. It found 15 problems, all fixed in the note:

1. The update block said "V3's later regrowths stay at tiny gain". Only the 42 S2B0 regrowths do: the event-2 S0B0 regrowths grow ×4.9–6.1 by epoch 50.
2. "What round 4 changes" said "never grow out of their tiny gain at this learning rate". Most regrowths also end tiny at lr 0.05, so this does not explain the learning-rate dependence.
3. "Much of that comes from growing stage 3 ... and from a larger network" stated a cause. The three factors are confounded and their shares are not measured.
4. "1.2 pt below the baseline under the same rule" hid mixed signs: +0.25 / −1.77 / −2.12.
5. The section 7 heading said "a large install cost". The split between install and placement is not measured.
6. "V3's later channels stay tiny". Its later first installs grow (S2B1 to 0.52–0.61), so the claim holds only for its S2B0 regrowths.
7. The −14 to −17 pt test gaps occur at epochs 9–13, not at the train-loss peaks. The test gaps at the peaks are −12.5 / −8.1 / −16.7.
8. "Neither arm grows stage 0" contradicted the counts 1/0/0. V3 seed 0 grows S0B0 at event 10.
9. "4–12 pt ahead in epochs 3–6": seed 2 is +3.07 at epoch 5, so the range is 3–12.
10. "12 more events, at events 0, 1, ..." listed event 0 twice.
11. "the 2–4 events it spends in stage 0": these are the 2–4 extra events, which displace S2B0. V3's total is 3–5.
12. B4 had two analysts, not one, and its 5 corrections were not all wording.
13. B6's 16 corrections were not all wording: heldout-C4 and mechanism-C10, C15.
14. "That is section 2's kill mechanism": B4 has no protection arm, so it only matches that mechanism.
15. "Why V3 recovers" became "What changes for V3": the stated cause is not tested.

Spot-checked from the raw JSON before applying: finding 7 (−12.49 / −8.11 / −16.69 at epochs 12 / 8 / 12) and finding 9 (seed 2: +8.52, +9.24, +3.07, +6.08 at epochs 3–6).
