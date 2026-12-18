Completeness critique of the #305 norm design note, most important first. I checked these in code at 118be45b with git show: resnet.py, vgg.py, the BN grow() defaults, _grow_post_layer_function, line_search and find_amplitude_factor. Items marked "derived" are my own reasoning and were not run.

1. **The recommendation does not cover gromo's own conv cases, and the note does not say so.**
   - ResNet and VGG put a growing norm on the grown dimension. ResNet: mid_activation built with growing=True, resnet.py about line 439. VGG: the norm sits in each conv's post_layer_function.
   - With normalization="group", gromo uses base_norm_kwargs num_groups=1 (growing_normalisation.py:59). GroupNorm(1, C) is LayerNorm over [C,H,W]. So the "B or change the norm" row also covers gromo's ResNet and VGG group option, as well as the Demeter cell and DAG conv nodes.
   - A (neutral-point install) only helps linear DAG nodes and a future d_model growth. "This removes the (a)/(b) dilemma" is too strong: for every conv cross-channel norm gromo has today, the dilemma remains.
   - ResNet hidden_channels default to (0,0,0,0) (resnet.py:95). The first growth of each block is therefore the "all channels new" case: exact with C+D for any k. Only later growths are coupled. The note should separate these two.

2. **BatchNorm is gromo's main case today, and E is the cheaper fix for it.**
   - normalization="batch" is the default for ResNet (resnet.py:100) and VGG (vgg.py:167). The 46x gap came from this setting.
   - BatchNorm has no cross-channel coupling. Normalising the extension per channel when scoring, in the mode training will use (E), is therefore already honest and function-preserving at s = 0. D only improves the ranking.
   - Test 4 ("check that D removes it") should check E first. In the order of work, BN (E, then D) should come before GrowingRMSNorm, which has no user in gromo.
   - Also missing from the note:
     - grow() gives new channels weight 1, bias 0, running_mean 0 and running_var 1 (growing_normalisation.py:178-272).
     - _grow_post_layer_function calls grow(k) only (growing_module.py:2502-2515), so D's "gain = s" has no path to the norm.
   - The "BN eval: yes" row hides two problems:
     - The first train-mode step rescales the new channels by about 1/(s·std).
     - running_var 1 is wrong for the new channels, so eval and train outputs disagree.
   - Cheap fix (derived): set the new running mean and variance from the statistics TINY already collects. This assumes S includes the bias column, which I did not verify.

3. **Correction (verifier): Post-LN d_model growth.** A is exact for Pre-LN, Pre-RMS and Post-RMS. It is not exact for Post-LN with per-coordinate gains: 3.83, and still 1.11 with zero read-in columns. Section 4(ii) and the table must say this. In Post-norm blocks the read-in columns are not free either. bert2BERT and LOIRE are Post-LN models.

4. **Correction: the case actually measured has k = C, and there an exact neutral point exists.**
   - The #305 gap (1.29543 vs 1.39613) is the Demeter end-node expansion [4,16,16] to [8,16,16]. It was already run in earlier evidence (rerun-gate/families.json), on fork pins c9f5819b/fc597d29, not on 118be45b.
   - Copies give an exact neutral point when k ≥ C: plain duplication when k is a multiple of C, a 1x1 isometric mixing otherwise. Plain copies were measured exact (2.2e-16).
   - Derived: such copies can be used as the base rows for TINY's s·α perturbation, with outgoing weights at 0 when s = 0. This is exact at s = 0 without B.
   - Fix 4(i) to say "no conv-realisable neutral point for k < C (unproven)", and the table row to say "B, or base rows copied when k ≥ C".
   - The mean-kernel approximation error is about kr/(2C): 10.6% at k = C, not the quoted 0.1-3% (those figures were for k = 1).

5. **Structural claims to correct (verifiers).**
   - Section 1 "only if": the conditions are sufficient. They are necessary only under gromo's convention that old outgoing weights stay fixed at s = 0. Copies and whole new groups are further ways.
   - "A to D all need the joint call": only A and B need joint statistics. C and D need the norm to process the extension by itself.
   - C: with G = 1, any multiple of C works, not only doubling.
   - The amplification is sqrt((var+eps)/eps), not 1/sqrt(eps).
   - The 572 vs 7.2 and 1.79 figures depend on the toy (the verifier got 17.1 vs 0.295, and 0.876).

6. **Selection claims are stronger than checked.**
   - Under A for RMSNorm, the α-only term Q is not a small correction: it dominated in both toys (Q = -1.70 vs 0.65, and -12.12 vs 0.07). "TINY approximation" understates this.
   - Derived, a missed option: Q is a genuine gain from the new channel, not noise. TINY + Q is still a closed-form second-order problem (a generalised eigenproblem), so the solver could be extended instead of accepting the approximation.
   - LayerNorm under A (derived): TINY's (α, ω) pairs have an arbitrary joint sign. The bilinear term does not depend on it, but the O(s) mean term changes sign. Choose each neuron's sign so the O(s) term lowers the loss; this costs nothing.
   - D gives TINY on centred statistics only for BatchNorm, whose statistics are over the batch. For a new DAG node's LayerNorm, or new GroupNorm groups with c > 1, the statistics are per sample, so the objective is not TINY's bilinear form. The table shows those rows as solved; their selection is unaddressed.
   - B with gated centring is "exactly TINY" only for smooth activations. With SELU it holds one-sided only (verifier).
   - B, D and A all need S and N recollected with per-sample 1/σ weights or centring. That change to statistics collection is not in any line count.
   - activation_gradient treats BN as the identity and raises RuntimeError for a GrowingLayerNorm (verifier). The first-order prediction for LayerNorm crashes today; it does not merely mispredict.

7. **The s vs s² convention and the line search.**
   - D can keep the s² convention (derived): put s on the new gain and keep s on the outgoing columns. That gives s·ω·σ(s·N) ≈ s². This is consistent with the verifier's L2 check. Without a gain, put s² on the outgoing columns. So "the uniform s/s² convention breaks" is avoidable.
   - LayerNorm under A has an O(s) = O(sqrt(γ)) term, so first_order_improvement in γ is wrong there. The line search only scans s ≥ 0, so the sign choice in item 6 matters.
   - The no-growth guard needs care. line_search includes s = 0 (utils.py:261-310), and find_amplitude_factor uses extended_forward (growing_graph_network.py:812-847). Under E with a cross-channel norm, that s = 0 point is not the current network, so the guard must compare against the plain forward loss.

8. **Optimiser state: a cheaper implementation of A.**
   - Derived: keep the divisor fixed at n₀ as a buffer, x/sqrt(Σx²/n₀ + eps), instead of rescaling gains by sqrt(ρ) and eps by ρ.
   - Parameters and their gradients are then unchanged at install, so the Adam moments stay valid. It works the same for non-affine norms (it is the scale buffer the note already needs), and eps never shrinks.
   - Rescaling instead leaves the gain moments stale by 1/sqrt(ρ) and 1/ρ, and the gains shrink geometrically over repeated growth.
   - Generic, missing: an Adam step of size lr on a parameter installed at s around 1e-3 overwrites the line-searched amplitude.

9. **Repeated growth.**
   - B: a second growth before the anneal ends needs nested gates (one λ per chunk), which is not designed. Nothing in gromo can step λ (verifier).
   - GroupNorm: new_num_groups is not reachable from _grow_post_layer_function. Unequal growth per group with one shared eps breaks exactness (0.048, verifier).
   - Cheaper than B for ResNet and VGG: switch GroupNorm to a fixed group size and use C+D. Quantisation is to c = C/G channels, which is mild at usual group sizes. The default num_groups=1 is the worst choice and deserves a warning.

10. **Growth types and placements the note does not cover.**
    - Depth growth: a new Post-LN block is not the identity even with a zero branch.
    - Width- or depth-dependent constants have the same 1/n root and the same fixed-n₀ fix: muP multipliers, DyT's α₀, and 1/sqrt(L) residual scaling.
    - Weight standardisation (GroupNorm + WS in ResNets) couples on the outgoing layer's fan-in: new zero columns change each row's mean and variance.
    - Head growth under OLMo 2's layer-wide QK-norm: a new head with zero q and k attends uniformly (fine at s = 0, but unstated).
    - New DAG edges into an existing node: their contribution must also be scored through the destination node's norm. I did not check this.

11. **Literature overstatements (verifier).**
    - Net2Net does not copy uniformly (random mapping); drop it from F.
    - Unlu's result is mixed, and exact-copy starts often win. LAG and Unlu study how to select growth strategies; they are not methods that accept a norm gap, and neither concerns norms.
    - Gesmundo and Maile released code that tests preservation, and their RMSNorm has no eps. The eps rescale comes from LEMON App. D.3.
    - MSG also masks outputs (eqs. 12, 19), so gated centring is the note's own construction. The 101B run is evidence for MSG-derived growth, not for a masked-LN ramp at that scale.
    - SPARKLING: 0.45-1.5B active MoE, and the preservation remark comes from one expert-inner appendix comparison.
    - LOIRE's 0.15 depends on the data (0.43 in another check).
    - PGGAN is a depth analogy, not a width precedent.
    - "No paper handles norms for few-neuron growth" should read "cross-channel norms": GradMax App. C handles BatchNorm.

12. **Numbers and evidence to relabel.**
    - The 46x gap: measured in eval mode with track_running_stats=False. That the erasure mechanism explains it quantitatively was not checked.
    - Prototypes: float32, random rather than TINY extensions, no deltas, LayerNorm base rows added by hand.
    - "Base rows from post-delta rows" is moot in the sequential path (the delta goes on the outgoing layer). The DAG path was not checked.
    - All line counts are unverified estimates.

Scripts from the two verification runs (I wrote no new scripts):
- /private/tmp/claude-1188235592/s/874500987710/scratchpad/norm-growth/verify-math/run_all.log
- /private/tmp/claude-1188235592/s/874500987710/scratchpad/norm-growth/verify-math/v05_residual_stream.py
- /private/tmp/claude-1188235592/s/874500987710/scratchpad/norm-growth/verify-math/v06_activation_gradient.py