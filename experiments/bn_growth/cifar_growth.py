"""CIFAR-10 growth comparison for the BatchNorm growth prototype.

Grows a ResNet-18 (pre-activation or post-activation blocks) from narrow layers with TINY (gromo's default
growth) and compares how new channels go through a GrowingBatchNorm:

* ``--variant``: ``baseline`` (118be45b behaviour) or ``V3`` (honest scoring and
  identity init), selected through ``GROMO_BN_GROWTH``;
* ``--scoring``: the mode of the growth computations (statistics and the
  amplitude line search). ``eval`` is gromo's current practice (running
  statistics, see ``compute_statistics`` and ``evaluate_model``); ``train`` uses
  batch statistics in every BatchNorm and restores their buffers afterwards.

Every arm runs the same schedule (epochs, growth events, statistics and scoring
batches), so compute is equal up to the size of what is grown. Per growth event
it records the line-search curve, the scored loss at the chosen amplitude in both
modes, the installed loss in both modes, how much of the amplitude survives
the grown norm on held-out data, both parts of every layer's first-order
improvement, and the BatchNorm gains and fan-out of the new channels (also after
every later epoch). Results go to one JSON file per run, rewritten after every
epoch.

Follow-up arms (``--followup-index``, see ``followup_configurations``):

* ``--zero-width-bn-fix``: keep the running statistics of a zero-width block's
  pre-activation BatchNorm current during training, as running
  ``pre_activation`` on the zero-width path of ``GrowingBlock.forward`` would;
* ``--force-from-run``: replay placement, growing at every event the layer that
  another run (``--force-source-dir``) grew at that event;
* ``--keep-optimizer-state``: carry the optimizer state across growth instead of
  starting a fresh optimizer (see ``carry_optimizer_state``);
* ``--identity-gain-floor``: after an identity-init install, raise the new
  channels' BatchNorm gain to at least the floor and divide their outgoing
  weights by the same factor, which keeps the function (see
  ``apply_identity_gain_floor``); ``--gain-floor-scope regrowth`` applies it only
  to installs into a block that already has channels, ``first`` only to
  installs into an empty block.

Round-4 options, none of which changes training unless named so:

* ``--optimizer adamw`` (with ``--adamw-weight-decay``), and the learning rates
  and SGD weight decay set per follow-up index (these change training);
* ``--stop-after-epoch``: stop after that epoch's growth, keeping the cosine
  schedule over ``--epochs``, so the run is a prefix of the full run;
* ``--line-search-all``: before selection, the line search of every candidate
  layer with only that layer's update active (logging only, see
  ``line_search_all_candidates``);
* ``--protect-regrowth-fanout TAU``: after each growth, restore the old outgoing
  weights of earlier regrowth channels of the grown block whose gain is below
  ``TAU``, so the growth's update of existing weights skips them (changes
  training; see ``grow_once``);
* ``--final-ablation``: after training, the test accuracy with the channels of
  each growth event, and of groups of events, removed (see ``final_ablation``).

Round-4 conditional run B6:

* ``--select-by drop-train`` or ``drop-eval``: grow the layer whose growth, at
  its own best amplitude, lowers the train-mode (installed) or eval-mode loss on
  the scoring batches the most, instead of the layer with the best first-order
  score (changes training; needs ``--line-search-all``; see ``choose_by_drop``);
* ``--held-out-search``: the all-candidate search also measures every
  candidate's losses on a second set of training images, disjoint from the
  scoring images (logging only; ``--select-by drop-*`` turns it on).

Sign rule (follow-up indices 175-250):

* ``--sign-rule``: after the SVD, orient every candidate's new neurons before
  selection. ``svd`` keeps the SVD's signs and only measures them (logging
  only); ``majority-active`` flips each new neuron whose unit-scale
  pre-activation is positive on fewer than half of the statistics batches'
  positions, and ``minority-active`` flips the others, a control (both change
  training; see ``orient_new_neurons``);
* ``--sign-search-all``: with ``--line-search-all``, also run the all-candidate
  search under each other sign rule, on the same network (logging only; see
  ``sign_pattern_searches``).

Pair install (follow-up indices from 251; plan in
``docs/plans/2026-12-pair-install-plan.md`` of the analysis):

* ``--pair-install``: install ``2k`` channels instead of ``k``, with input rows
  ``[B; -B]`` and output columns ``[A, -A]``. Since ``relu(z) - relu(-z) = z``,
  the new block computes exactly the linear map ``A B`` that TINY fitted, where a
  single neuron ``A relu(B x)`` computes about half of it (changes training; see
  ``mirror_new_neurons``). ``--max-added-neurons`` counts pairs, and TINY's
  scores are those of the ``k`` directions;
* ``--pair-control-half``: with ``--pair-install``, output columns ``[A, 0]``:
  the channels of the pairs, but a single-neuron install (a control);
* ``--pair-search-all``: also search single neurons (the SVD's signs, and
  majority-active signs) and pairs (at half the cap and at the cap) on the same
  network at every event (logging only; see ``pair_pattern_searches``);
* ``--pair-records``: log the number of proposed directions, exact slopes and
  curvatures of the loss at amplitude 0, and the state of the new neurons
  through training (logging only; turned on by the other pair options);
* ``--selection-cap``: choose the layer by TINY's score with at most this many
  new directions, whatever the number installed (changes training; see
  ``capped_scores``). A smaller cap lowers the new-neuron part of a score but
  not its existing-weight part, which favours regrowths: arms that install
  different numbers of directions then grow different layers for a reason other
  than the install, unless they share this cap.

Branching runs (follow-up indices from 375; plan in
``docs/plans/2026-12-branching-plan.md`` of the analysis):

* ``--branch-event E``: run the protocol up to growth event ``E``, then train
  several arms from copies of that state, on the same minibatches, until the next
  event would begin, and stop (status ``branched``; see ``run_branches``);
* ``--branch-set``: the arms: ``first`` for an event that opens an empty block,
  ``regrowth`` for one that widens a block, ``placement`` for ``regrowth`` with
  the arms about where to grow. An arm is an install (or its update of the
  existing weights alone, its new neurons alone, or nothing) and what happens to
  the optimizer's state;
* ``--branch-skip``: leave out optional arms (``BRANCH_OPTIONAL``);
* ``--branch-canary``: add an arm that must repeat another one exactly;
* ``--replicate-tag N``: name a repeat of a run, which changes nothing else.

Fixed widths (follow-up indices from 498; plan in
``docs/plans/2026-12-block-choice-plan.md`` of the analysis):

* ``--hidden-widths``: a pre-activation ResNet-18 with these hidden widths, one
  per block in the order of the growing layers, trained from the first epoch and
  never grown. It keeps the schedule and the training images of a growing run,
  whose statistics batches are drawn at every growth epoch and left unused.

Growth procedure (follow-up indices from 519; plan in
``docs/plans/2026-12-growth-procedure-plan.md`` of the analysis):

* ``--growth-amounts``: with ``--force-layers``, how many neurons each event
  installs. Every event installs them: amplitude 0 is searched but not chosen,
  and an event that cannot install that many neurons ends the run with an error
  (changes training). The record of an event then also holds what the control's
  rule would have chosen (see ``grow_once``);
* ``--control-image-order EVERY,LAST``: train on the images, in the order, of a
  run that grows after every ``EVERY`` epochs up to ``LAST``, whatever the dates
  of this run. The statistics batches then come from a random stream of their own.

Late channels (follow-up indices from 562; plan in
``docs/plans/2026-12-late-channels-plan.md`` of the analysis), for a network of
``--hidden-widths``, which has its full widths from the start:

* ``--open-layers`` and ``--open-amounts``: every hidden channel starts closed, its
  output multiplied by 0 before the block's second convolution, so that it changes
  nothing and gets no gradient. Each event opens the next channels of one block, as
  a growth event would add them, without any step of TINY's;
* ``--open-dates FIRST,LAST``: open after each of these epochs, one event per epoch,
  where a growing run grows (after the epoch's test evaluation), and start a fresh
  optimizer each time. Without it, every channel is open before the first epoch;
* ``--open-start``: the outgoing weights of the channels that open: ``zero``, which
  leaves the network's output as it was, or ``default``, PyTorch's initialisation;
* ``--start-from-growing``: start the weights outside the hidden channels as in the
  growing network of the same seed. Without it a few of them differ, because the two
  networks draw different numbers of random values.

Openings are recorded and tracked like growth events (``growth``, ``channels``, the
final ablation), and ``open_channels`` holds the channels open at the end, by block.
``parameters``, ``width`` and the ``*_other`` medians of the channel states include the
closed channels, so only ``*_new`` compares with a growing run. Adam only: weight decay
would shrink channels that are still closed.

Early blocks (follow-up indices from 581; plan in
``docs/plans/2026-12-early-blocks-plan.md`` of the analysis), for the same networks:

* ``--open-epochs E0,E1,...``, instead of ``--open-dates``: when each event of
  ``--open-layers`` happens: 0 for before the first epoch, ``k`` for after epoch ``k``,
  ``never`` for channels that stay closed, which get no record;
* ``--restart-dates FIRST,LAST``: start a fresh Adam after each of these epochs, whether
  or not channels open. It also works without ``--open-layers``. Every epoch then records
  ``optimizer_steps``: how many steps Adam has taken by its end, since it last started.

TINY's widths (follow-up indices from 623; plan in
``docs/plans/2026-12-tiny-widths-plan.md`` of the analysis), for a growing network:

* ``--start-widths`` and ``--target-widths``: start with these hidden widths, every weight
  being that of the first channels of the network of ``--target-widths`` started with
  ``--start-from-growing``. Growth ends at that network's number of hidden parameters;
* ``--first-growth-epoch`` and ``--growths-per-date``: grow only from this epoch on, and
  several times in a row at each date, each time with new statistics and scoring images;
* ``--select-by neurons-equal-cost``: every growth step spends the same number of
  parameters, whichever block it goes to. Every block's new neurons are scored at the
  number of channels that the step buys there, and the best block gets them
  (``equal_cost`` in the record, with what the whole score would have chosen);
* ``--widths-from-index`` with ``--widths-source-dir``: a fixed-width network with the
  widths that a finished run of this kind grew to (``final_widths`` in its record).

CIFAR-100 (follow-up indices from 689; plan in
``docs/plans/2026-12-cifar100-plan.md`` of the analysis), for networks of ``--hidden-widths``:

* ``--cifar100`` with ``--cifar100-root``: train and test on CIFAR-100, with 100 outputs. The files are
  read only if they are the published ones (MD5), and never downloaded. The record then also holds the
  ``dataset``, and the loss and accuracy on the plain training images at the end (``final_train``). The
  outputs on the test images are saved beside it (``test_outputs`` names the file).

Warm-up (follow-up indices from 782; plan in ``docs/plans/2026-12-warmup-plan.md`` of the analysis), for
networks of ``--hidden-widths`` that open no channels and never restart Adam:

* ``--warmup-epochs N``: in the first ``N`` epochs, step ``n`` of all their steps uses the epoch's learning
  rate times ``n`` over the number of these steps. The last of them, and every later one, uses the epoch's
  rate. Every epoch then records ``lr_used``: the learning rates of its first and of its last step.

Every run also records ``data_order``: a digest of the training images' random
stream at the start of each epoch. Two runs with equal digests, seeds and batch
settings train on the same images in the same order.

Every growth record also holds the channel state of every tracked event right
after the growth (``channels_after_growth``).

Example (smoke test)::

    PYTHONPATH=src python experiments/bn_growth/cifar_growth.py --smoke \\
        --data-root dataset --output-dir /tmp/bn-growth
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import hashlib
import itertools
import json
import math
import os
import pickle
import platform
import signal
import socket
import subprocess
import sys
import tarfile
import time
import types
import urllib.request
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR10_MD5 = "c58f30108f718f92721af3b95e74349a"
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
#: MD5 of the files of CIFAR-100 (``cifar-100-python``), and mean and deviation of its training images, by channel.
CIFAR100_MD5 = {"train": "16019d7e3df5f24257cddd939b257f8d", "test": "f0ef6b0ae62326f3e7ffdfab6717acfc"}
CIFAR100_MEAN = (0.5071, 0.4865, 0.4409)
CIFAR100_STD = (0.2673, 0.2564, 0.2762)
CIFAR10_CLASSES, CIFAR100_CLASSES = 10, 100
DEFAULT_AMPLITUDES = tuple([0.0] + [2.0**k for k in range(-8, 11)])
ARMS = (("baseline", "eval"), ("V3", "eval"), ("baseline", "train"), ("V3", "train"))
GRID_MODELS = ("resnet18", "resnet18post")
MODELS = ("resnet18", "resnet18post", "vgg11")
GRID_OPTIMIZERS = ("sgd", "adam")
OPTIMIZERS = ("sgd", "adam", "adamw")
#: Defaults of the optimizer settings that round 4 varies; a run name records
#: every value that differs from them.
DEFAULT_SGD_LR = 0.05
DEFAULT_ADAM_LR = 1e-3
DEFAULT_WEIGHT_DECAY = 5e-4
GRID_SEEDS = (0, 1, 2)
#: Sign rules for new neurons (``--sign-rule``, see ``orient_new_neurons``).
SIGN_RULES = ("svd", "majority-active", "minority-active")
#: Amplitudes of the pair-install runs: 0 and steps of sqrt(2) in s, so 2 in the
#: step t = s^2 (the default grid steps by 4 in t).
PAIR_AMPLITUDES = tuple([0.0] + [2.0 ** (j / 2) for j in range(-16, 21)])
PAIR_AMPLITUDES_ARGUMENT = ",".join(repr(amplitude) for amplitude in PAIR_AMPLITUDES)
#: Patterns searched by ``--pair-search-all`` (see ``pair_pattern_searches``).
PAIR_PATTERNS = ("single-svd", "single-majority", "pairs-half", "pairs-full")
#: Patterns whose searched step the four patterns are compared at (``at_common_step``).
COMMON_STEP_REFERENCES = ("single-svd", "pairs-half")
#: Optimizer steps after an install at which its new neurons' state is logged.
NEURON_STATE_STEPS = (10, 50, 100, 200, 400)
#: Arms of the ResNet-18 + Adam cell in the follow-up grid. With train scoring
#: they form a 2x2 design: honest scoring (V1) x identity init (V2). With eval
#: scoring two arms suffice: V1 normalises new channels with running mean 0 and
#: variance 1, which reproduces the baseline, and honest scoring of an
#: identity-init channel gives back s z, so V2 reproduces V3 (one V2 run checks it).
FOLLOWUP_CELL_ARMS = (
    ("baseline", "eval"), ("V3", "eval"),
    ("baseline", "train"), ("V1", "train"), ("V2", "train"), ("V3", "train"),
)


class BranchArm(NamedTuple):
    """One arm of a branching run (see ``run_branches``)."""

    #: The install it is built from: ``single`` (the default), ``pair``, ``half`` (the pairs' half control),
    #: ``own`` (new neurons alone, at their own amplitude) or ``empty`` (the best block without channels).
    install: str
    #: ``reset`` (a fresh optimizer, the protocol), ``keep`` (its state carried over) or ``frozen`` (no steps).
    mode: str
    #: ``full``, ``dw`` (the update of the existing weights alone), ``neurons`` (the new channels alone) or ``none``.
    action: str = "full"
    #: Learning rate of the new output columns, as a multiple of the others' (None: one parameter group).
    column_lr_scale: float | None = None


#: The arms by ``--branch-set``, in the order they run. The default comes last (see ``run_branches``).
_REGROWTH_ARMS = {
    "full-K": BranchArm("single", "keep"),
    "dw-R": BranchArm("single", "reset", "dw"),
    "dw-K": BranchArm("single", "keep", "dw"),
    "neurons-R": BranchArm("single", "reset", "neurons"),
    "none-R": BranchArm("single", "reset", "none"),
    "none-K": BranchArm("single", "keep", "none"),
    "full-frozen": BranchArm("single", "frozen"),
    "none-frozen": BranchArm("single", "frozen", "none"),
    "full-R": BranchArm("single", "reset"),
}
BRANCH_ARMS: dict[str, dict[str, BranchArm]] = {
    "first": {
        **{f"{install}-{name}": BranchArm(install, mode, column_lr_scale=scale)
           for install in ("pair", "half", "single")
           for name, mode, scale in (("KD32", "keep", 1 / 32), ("K", "keep", None), ("R", "reset", None))
           if (install, name) != ("single", "R")},
        "single-KD1": BranchArm("single", "keep", column_lr_scale=1.0),
        "none-R": BranchArm("single", "reset", "none"),
        "none-K": BranchArm("single", "keep", "none"),
        "single-frozen": BranchArm("single", "frozen"),
        "none-frozen": BranchArm("single", "frozen", "none"),
        "single-R": BranchArm("single", "reset"),
    },
    "regrowth": _REGROWTH_ARMS,
    "placement": {"empty-R": BranchArm("empty", "reset"), "neurons-own-K": BranchArm("own", "keep"), **_REGROWTH_ARMS},
}
#: The arm of ``--branch-canary``: a parameter group of its own at the common rate must equal ``single-K``.
BRANCH_CANARY_ARM = "single-KD1"
#: What ``--branch-skip`` may leave out: arms, and the next event's choice of a block (``next_selection``).
BRANCH_PLACEMENT_PROBE = "placement-probe"
BRANCH_OPTIONAL = ("empty-R", "neurons-own-K", BRANCH_PLACEMENT_PROBE, "single-frozen", "full-frozen", "none-frozen")
#: Optimizer steps after the event at which the arms are measured; the epoch ends are added.
BRANCH_MARKS = (0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 390, 400, 500, 650, 780)
#: Marks with recalibrated BatchNorm statistics at a regrowth, with the epoch ends (at a first growth, all marks).
BRANCH_REGROWTH_RECALIBRATION_MARKS = (0, 10, 50, 390, 780)
BRANCH_PROBE_MODES = {"scoring": ("eval", "train"), "train_probe": ("eval", "train"), "test_probe": ("eval",)}
BRANCH_FROZEN_STEPS = 100
BRANCH_TEST_IMAGES = 2000
#: Arms whose weights are also tried with ``a dW`` added, and the values of ``a``.
BRANCH_VALUE_ARMS = ("none-K", "dw-K")
BRANCH_VALUE_AMPLITUDES = (0.25, 0.5, 1.0)
#: Arms whose next event's choice of a block is computed (``--branch-set placement``).
BRANCH_SELECTION_ARMS = ("none-K", "dw-K", "full-R")
#: Attributes in which a growing layer keeps the activations of a statistics pass.
CACHED_ACTIVATIONS = ("_input", "_pre_activity")


# ---------------------------------------------------------------------------
# Command line and grid
# ---------------------------------------------------------------------------


#: Output channels of the residual blocks, in the order of the growing layers (block 0 of each stage, then block 1).
BLOCK_CHANNELS = (64, 128, 256, 512, 64, 128, 256, 512)
#: Parameters that one hidden channel adds to a block: two 3x3 filters and a BatchNorm gain and bias.
HIDDEN_CHANNEL_PARAMETERS = tuple(
    9 * (inputs + outputs) + 2 for inputs, outputs in zip((64, 64, 128, 256, 64, 128, 256, 512), BLOCK_CHANNELS)
)
#: Follow-up index of stage PB's single-neuron run of seed 0.
STAGE_PB_SINGLE = 315
#: Follow-up indices of the fixed-width networks of seed 0: the widths that the run above grew to, and as many
#: parameters spread over every block.
FIXED_GROWN, FIXED_SPREAD = 498, 508
#: Follow-up index of the spread network of seed 0 whose channels open late, with PyTorch's default start.
LATE_DEFAULT = 574
#: Follow-up indices of seed 0: the spread sequence grown by TINY at the early dates (GT), and the network whose later
#: channels open by epoch 8 (BW).
EARLY_SPREAD, EARLY_WIDENED = 537, 609
#: Hidden widths that stage PB's single-neuron runs grew to (indices 315-324, seeds 0-9), in the same order.
GROWN_WIDTHS = (
    (64, 0, 476, 0, 0, 32, 32, 0),
    (64, 0, 444, 0, 0, 32, 32, 0),
    (64, 0, 453, 0, 0, 32, 32, 0),
    (64, 0, 459, 0, 0, 32, 32, 0),
    (64, 0, 462, 0, 0, 32, 32, 0),
    (64, 32, 374, 0, 0, 32, 32, 0),
    (64, 0, 452, 0, 0, 32, 32, 0),
    (64, 0, 466, 0, 0, 32, 32, 0),
    (64, 0, 437, 0, 0, 32, 32, 0),
    (64, 0, 436, 0, 0, 32, 32, 0),
)

#: Growing layers and new neurons of those runs, event by event, for seeds 0-5
#: (``--force-layers`` and ``--growth-amounts``).
GROWN_SEQUENCES = (
    ("0,0,6,2,5,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2",
     "32,32,32,32,32,32,32,32,32,32,32,32,32,32,27,27,32,21,32,17"),
    ("0,0,6,5,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2",
     "32,32,32,32,32,32,32,32,32,32,32,30,25,32,28,29,25,26,15,10"),
    ("0,0,6,5,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2",
     "32,32,32,32,32,32,32,32,32,32,32,32,31,32,31,32,24,20,16,11"),
    ("0,0,6,5,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2",
     "32,32,32,32,32,32,32,32,32,32,32,32,32,32,32,29,27,20,14,17"),
    ("0,0,6,5,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2",
     "32,32,32,32,32,32,32,32,32,32,32,32,32,32,32,31,24,25,16,14"),
    ("0,0,5,6,1,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2",
     "32,32,32,32,32,32,32,32,32,32,29,22,22,31,24,19,20,20,19,8"),
)
#: Growing layers of the spread sequence, event by event: every block opened in turn, then stages 2 and 3 widened.
SPREAD_LAYERS = (0, 1, 2, 3, 4, 5, 6, 7, 3, 7, 2, 6, 3, 7, 2, 6, 3, 7, 3, 7)
#: How a block's width is shared between its events in that sequence (the numbers of neurons for seed 0).
SPREAD_SHARES = (11, 23, 23, 32, 11, 23, 23, 32, 20, 20, 13, 13, 16, 16, 9, 9, 13, 13, 9, 9)
#: How stage PB's single-neuron runs choose a layer: at most this many directions, and only the largest one may be
#: below the threshold.
CONTROL_SELECTION_CAP = 16
CONTROL_THRESHOLD = 1e-3


#: Outgoing weights of the channels that ``--open-layers`` opens.
OPEN_STARTS = ("zero", "default")
#: ``--select-by`` rules that measure the drop in loss of every block, and that compare blocks at equal parameters.
DROP_RULES = ("drop-train", "drop-eval")
EQUAL_COST_RULES = ("neurons-equal-cost",)
#: Epochs from the first to the last after which TINY's widths grow, and its growth steps after each of them.
TINY_WIDTH_DATES, TINY_WIDTH_STEPS = (3, 8), 4
#: Follow-up indices of seed 0: the network that TINY grows from a thin start (TG), and the fixed-width network whose
#: new parameters are shared evenly over the blocks (R).
TINY_GROWN, EVEN_SPLIT = 623, 643
#: Follow-up indices of the first CIFAR-100 runs with the even split: from the start (R), and grown to it with random
#: channels (RB).
EVEN_SPLIT_FIXED, EVEN_SPLIT_GROWN = 709, 719
#: Epochs of the learning-rate warm-up of the runs that have one.
WARMUP_EPOCHS = 5
#: Seeds of the runs that grow TG's networks again. Seed ``10 + s`` has the start and the final size of seed ``s``.
CAUSE_SEEDS = range(10, 20)
#: Training batches that refresh the BatchNorm statistics before the scores of ``--refreshed-scores``.
CAUSE_REFRESH_BATCHES = 50
#: First seeds of two random streams of their own: the channels that a copied run opens later, and those batches.
COPY_START_STREAM, REFRESH_STREAM = 70_000, 80_000


def hidden_parameters(widths: tuple[int, ...]) -> int:
    """Parameters that hidden widths add to the network whose blocks are all empty."""
    return sum(cost * width for cost, width in zip(HIDDEN_CHANNEL_PARAMETERS, widths, strict=True))


def spread_widths(widths: tuple[int, ...]) -> tuple[int, ...]:
    """The hidden widths of a ResNet-18, scaled down to the parameters of ``widths`` and rounded.

    Every block then has the same share of its full width, its number of output channels.
    """
    scale = hidden_parameters(widths) / hidden_parameters(BLOCK_CHANNELS)
    return tuple(round(scale * channels) for channels in BLOCK_CHANNELS)


def spread_sequence(widths: tuple[int, ...]) -> tuple[str, str]:
    """The spread sequence that ends at ``widths``, as ``--force-layers`` and ``--growth-amounts``.

    Each block's width is shared between its events in proportion to
    ``SPREAD_SHARES``, rounded down; the neurons left over go to the events with
    the largest remainders, the earlier one first if they are equal.
    """
    amounts = [0] * len(SPREAD_LAYERS)
    for block, width in enumerate(widths):
        events = [event for event, layer in enumerate(SPREAD_LAYERS) if layer == block]
        total = sum(SPREAD_SHARES[event] for event in events)
        for event in events:
            amounts[event] = width * SPREAD_SHARES[event] // total
        left = width - sum(amounts[event] for event in events)
        by_remainder = sorted(events, key=lambda event: -(width * SPREAD_SHARES[event] % total))
        for event in by_remainder[:left]:
            amounts[event] += 1
    return ",".join(map(str, SPREAD_LAYERS)), ",".join(map(str, amounts))


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Returns
    -------
    argparse.Namespace
        run configuration
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--grid-index", type=int, default=None,
                        help="index into models x optimizers x seeds x arms; "
                        "overrides --model, --optimizer, --seed, --variant, --scoring")
    parser.add_argument("--grid-models", default=",".join(GRID_MODELS))
    parser.add_argument("--grid-optimizers", default=",".join(GRID_OPTIMIZERS))
    parser.add_argument("--grid-seeds", default=",".join(map(str, GRID_SEEDS)))
    parser.add_argument("--model", choices=MODELS, default="resnet18")
    parser.add_argument("--optimizer", choices=OPTIMIZERS, default="sgd")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variant", choices=("baseline", "V1", "V2", "V3"), default="V3")
    parser.add_argument("--scoring", choices=("eval", "train"), default="eval")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--growth-every", type=int, default=2,
                        help="grow after every this many epochs")
    parser.add_argument("--last-growth-epoch", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--stats-batches", type=int, default=16)
    parser.add_argument("--scoring-batches", type=int, default=8)
    parser.add_argument("--scoring-batch-size", type=int, default=256)
    parser.add_argument("--max-added-neurons", type=int, default=32)
    parser.add_argument("--statistical-threshold", type=float, default=1e-3)
    parser.add_argument("--candidate-normalization", default="legacy_normalization",
                        help="normalization_type of normalize_optimal_updates, or 'none'")
    parser.add_argument("--update-dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--amplitudes", default=None,
                        help="comma-separated amplitude grid (default 0 and 2^-8..2^10)")
    parser.add_argument("--sgd-lr", type=float, default=DEFAULT_SGD_LR)
    parser.add_argument("--adam-lr", type=float, default=DEFAULT_ADAM_LR,
                        help="learning rate of Adam and AdamW")
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY,
                        help="SGD's (coupled) weight decay; Adam has none")
    parser.add_argument("--adamw-weight-decay", type=float, default=None,
                        help="AdamW's decoupled weight decay (required with --optimizer adamw: "
                        "torch's default, 1e-2, is never used silently)")
    parser.add_argument("--data-root", default=os.environ.get("CIFAR10_ROOT", "dataset"))
    parser.add_argument("--download", action="store_true",
                        help="download CIFAR-10 into --data-root if it is missing")
    parser.add_argument("--cifar100", action="store_true",
                        help="train on CIFAR-100 instead of CIFAR-10 (needs --hidden-widths and --cifar100-root)")
    parser.add_argument("--cifar100-root", default=None, metavar="DIR",
                        help="the folder that holds cifar-100-python; only read, and recorded, with --cifar100")
    parser.add_argument("--output-dir", default=None,
                        help="default: $MARGARET_JOB_DIR/results or ./results")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit-train-batches", type=int, default=None)
    parser.add_argument("--limit-test-batches", type=int, default=None)
    parser.add_argument("--min-gpu-memory-gb", type=float, default=0.0,
                        help="exit (code 3, no JSON) on a GPU with less total memory")
    parser.add_argument("--require-gpu", default=None,
                        help="exit (code 3, no JSON) unless the GPU name contains this text")
    parser.add_argument("--eval-batch-size", type=int, default=1000,
                        help="test-set batch size (eval mode only: no effect on training)")
    parser.add_argument("--followup-index", type=int, default=None,
                        help="index into followup_configurations(); overrides every option "
                        "its configuration sets (model, optimizer and its settings, seed, "
                        "variant, scoring, the follow-up arms and the round-4 options), "
                        "but not --force-source-dir")
    parser.add_argument("--zero-width-bn-fix", action="store_true",
                        help="update a zero-width block's pre-activation BatchNorm "
                        "statistics during training")
    parser.add_argument("--force-from-run", default=None,
                        help="name of a finished run whose layer sequence this run replays")
    parser.add_argument("--force-source-dir", default=None,
                        help="directory holding the JSON of --force-from-run")
    parser.add_argument("--force-layers", default=None,
                        help="comma-separated layer indices to grow, one per event "
                        "(events past the list choose freely)")
    parser.add_argument("--keep-optimizer-state", action="store_true",
                        help="carry the optimizer state across growth (default: a fresh "
                        "optimizer after every growth)")
    parser.add_argument("--identity-gain-floor", type=float, default=None,
                        help="raise identity-init channels' BatchNorm gain to at least this "
                        "value, dividing their outgoing weights by the same factor "
                        "(V2 and V3 only)")
    parser.add_argument("--gain-floor-scope", choices=("all", "regrowth", "first"), default="all",
                        help="apply --identity-gain-floor to every install, only to "
                        "installs into a block that already has channels (regrowth), or "
                        "only to installs into an empty block (first)")
    parser.add_argument("--stop-after-epoch", type=int, default=None,
                        help="stop after this epoch (and its growth), keeping the learning-rate "
                        "schedule of --epochs; the run ends with status 'stopped'")
    parser.add_argument("--line-search-all", action="store_true",
                        help="log the line search of every candidate layer before selection")
    parser.add_argument("--protect-regrowth-fanout", type=float, default=None, metavar="TAU",
                        help="after each growth, restore the outgoing weights of earlier "
                        "regrowth channels of the grown block whose gain is below TAU")
    parser.add_argument("--final-ablation", action="store_true",
                        help="after training, evaluate with each growth event's channels removed")
    parser.add_argument("--select-by", choices=("score", *DROP_RULES, *EQUAL_COST_RULES), default="score",
                        help="grow the layer with the best first-order score (TINY), or the one "
                        "whose growth lowers the train-mode (installed) or eval-mode loss on the "
                        "scoring batches the most (needs --line-search-all), or the one whose new neurons score "
                        "best when every layer gets the same number of parameters (needs --start-widths)")
    parser.add_argument("--held-out-search", action="store_true",
                        help="with --line-search-all, also measure every candidate's losses on "
                        "training images disjoint from the scoring images")
    parser.add_argument("--ablation-recalibration-batches", type=int, default=50,
                        help="training batches that re-estimate the BatchNorm statistics "
                        "in the final ablation")
    parser.add_argument("--sign-rule", choices=SIGN_RULES, default=None,
                        help="orient every candidate's new neurons after the SVD: svd keeps "
                        "the SVD's signs (measurement only), majority-active makes each new "
                        "channel's unit-scale pre-activation positive on at least half of the "
                        "statistics batches' positions, minority-active the opposite (a "
                        "control); unset: no measurement")
    parser.add_argument("--sign-search-all", action="store_true",
                        help="with --line-search-all and --sign-rule, also run the "
                        "all-candidate search under each other sign rule (logging only)")
    parser.add_argument("--pair-install", action="store_true",
                        help="install every new neuron as a mirrored pair, rows [B; -B] and columns "
                        "[A, -A], which is exactly linear at install; --max-added-neurons counts pairs")
    parser.add_argument("--pair-control-half", action="store_true",
                        help="with --pair-install, columns [A, 0]: a single-neuron install with the "
                        "channels of the pairs (a control)")
    parser.add_argument("--pair-search-all", action="store_true",
                        help="with --line-search-all and --held-out-search, also search single and "
                        "paired neurons on the same network at every event (logging only)")
    parser.add_argument("--pair-search-cap", type=int, default=32,
                        help="most directions of --pair-search-all's patterns (pairs-half: half of it)")
    parser.add_argument("--pair-records", action="store_true",
                        help="log the proposed directions, exact slopes and curvatures at amplitude 0 "
                        "and the new neurons' state (turned on by the other pair options)")
    parser.add_argument("--selection-cap", type=int, default=None,
                        help="choose the layer by TINY's score with at most this many new directions "
                        "(at most --max-added-neurons, which still sets how many are installed)")
    parser.add_argument("--branch-event", type=int, default=None, metavar="E",
                        help="at growth event E (from 0), train the arms of --branch-set from copies of the "
                        "network up to the next event, then stop")
    parser.add_argument("--branch-set", choices=tuple(BRANCH_ARMS), default=None,
                        help="arms of --branch-event: for an event that opens an empty block (first), for one "
                        "that widens a block (regrowth), or the latter with the placement arms (placement)")
    parser.add_argument("--branch-skip", default="",
                        help=f"comma-separated optional arms to leave out, from {', '.join(BRANCH_OPTIONAL)}")
    parser.add_argument("--branch-canary", action="store_true",
                        help=f"with --branch-set first, also run {BRANCH_CANARY_ARM}, which must repeat single-K; "
                        "no effect with the other sets")
    parser.add_argument("--replicate-tag", type=int, default=None, metavar="N",
                        help="name this run as repeat N of another one (changes nothing else)")
    parser.add_argument("--hidden-widths", default=None, metavar="W0,...,W7",
                        help="train a network with these fixed hidden widths, one per block in the order of the "
                        "growing layers, and never grow it (--model resnet18 only)")
    parser.add_argument("--growth-amounts", default=None, metavar="N0,N1,...",
                        help="with --force-layers: how many neurons each growth event installs, one number per event "
                        "of the run (use --statistical-threshold 0, or an event may have fewer to install)")
    parser.add_argument("--control-image-order", default=None, metavar="EVERY,LAST",
                        help="train on the images, in the order, of a run that grows after every EVERY epochs up to "
                        "LAST, and take the statistics batches from another random stream")
    parser.add_argument("--open-layers", default=None, metavar="L0,L1,...",
                        help="with --hidden-widths: close every hidden channel, and open some of this block at each "
                        "event (needs --open-amounts)")
    parser.add_argument("--open-amounts", default=None, metavar="N0,N1,...",
                        help="how many channels each event of --open-layers opens; they add up to --hidden-widths")
    parser.add_argument("--open-dates", default=None, metavar="FIRST,LAST",
                        help="epochs (from 1) after which the events of --open-layers happen, one per epoch, each with "
                        "a fresh optimizer; without it, all of them happen before the first epoch")
    parser.add_argument("--open-epochs", default=None, metavar="E0,E1,...",
                        help="instead of --open-dates: when each event of --open-layers happens, 0 for before the "
                        "first epoch, k for after epoch k, or 'never'; in order, at most one per epoch after the first")
    parser.add_argument("--open-start", choices=OPEN_STARTS, default=None,
                        help="outgoing weights of the channels that open at --open-dates or --open-epochs")
    parser.add_argument("--restart-dates", default=None, metavar="FIRST,LAST",
                        help="with --hidden-widths or --start-widths: start a fresh Adam after each of these epochs "
                        "(from 1), whether or not channels open or grow, and record its steps")
    parser.add_argument("--start-from-growing", action="store_true",
                        help="with --hidden-widths: start the weights that the growing network of the same seed also "
                        "has from that network's")
    parser.add_argument("--start-widths", default=None, metavar="W0,...,W7",
                        help="with --select-by neurons-equal-cost: hidden widths at the start of a growing network, "
                        "the first channels of the network of --target-widths")
    parser.add_argument("--target-widths", default=None, metavar="W0,...,W7",
                        help="with --start-widths: growth ends at the number of parameters of these hidden widths")
    parser.add_argument("--first-growth-epoch", type=int, default=1,
                        help="with --select-by neurons-equal-cost: do not grow before the end of this epoch (from 1)")
    parser.add_argument("--growths-per-date", type=int, default=1,
                        help="with --select-by neurons-equal-cost: growth steps in a row at each growth date")
    parser.add_argument("--split-statistics", type=int, default=None, metavar="N",
                        help="compute the growth statistics of the same images in batches of N, to save memory; "
                        "rounding may then lead to other choices than without it")
    parser.add_argument("--widths-from-index", type=int, default=None, metavar="INDEX",
                        help="instead of --hidden-widths: the widths that the finished run of this follow-up index "
                        "grew to (needs --widths-source-dir)")
    parser.add_argument("--widths-source-dir", action="append", default=None, metavar="DIR",
                        help="a folder with records of finished runs for --widths-from-index; may be repeated")
    parser.add_argument("--openings-from-source", action="store_true",
                        help="with --widths-from-index: a copy of that run with random channels. The network has its "
                        "final widths, its first channels start as that run's do (--start-widths and --target-widths "
                        "must be its own), and each of its growth steps opens as many channels in the same block after "
                        "the same epoch")
    parser.add_argument("--refreshed-scores", type=int, default=None, metavar="BATCHES",
                        help="with --select-by neurons-equal-cost: before every growth step, also score the blocks on "
                        "a copy of the network whose BatchNorm statistics are re-estimated on this many training "
                        "batches (logging only)")
    parser.add_argument("--warmup-epochs", type=int, default=None, metavar="N",
                        help="raise the learning rate step by step, from almost 0 to its usual value, over the first N "
                        "epochs (only for networks of --hidden-widths that open no channels and never restart Adam)")
    parser.add_argument("--smoke", action="store_true",
                        help="tiny schedule for a quick end-to-end check")
    arguments = parser.parse_args(argv)
    if arguments.grid_index is not None and arguments.followup_index is not None:
        parser.error("--grid-index and --followup-index are exclusive")
    if arguments.grid_index is not None:
        apply_grid_index(arguments)
    if arguments.followup_index is not None:
        apply_followup_index(arguments)
    if arguments.force_from_run is not None and arguments.force_layers is not None:
        parser.error("--force-from-run and --force-layers are exclusive")
    if arguments.select_by in DROP_RULES:
        if not arguments.line_search_all:
            parser.error("--select-by drop-* needs --line-search-all")
        if arguments.force_layers is not None or arguments.force_from_run is not None:
            parser.error("--select-by drop-* excludes --force-layers and --force-from-run")
        if arguments.select_by == "drop-train" and arguments.variant == "V2":
            parser.error("--select-by drop-train: V2's installed train-mode loss is not measured")
        arguments.held_out_search = True
    if arguments.held_out_search and not arguments.line_search_all:
        parser.error("--held-out-search needs --line-search-all")
    if arguments.sign_search_all and (not arguments.line_search_all or arguments.sign_rule is None):
        parser.error("--sign-search-all needs --line-search-all and --sign-rule")
    check_dataset_arguments(parser, arguments)
    check_pair_arguments(parser, arguments)
    check_branch_arguments(parser, arguments)
    check_fixed_width_arguments(parser, arguments)
    check_sequence_arguments(parser, arguments)
    check_opening_arguments(parser, arguments)
    check_restart_arguments(parser, arguments)
    check_warmup_arguments(parser, arguments)
    check_equal_cost_arguments(parser, arguments)
    if arguments.selection_cap is not None:
        if not 1 <= arguments.selection_cap <= arguments.max_added_neurons:
            parser.error("--selection-cap must be between 1 and --max-added-neurons")
        if arguments.select_by != "score":
            parser.error("--selection-cap excludes every other --select-by")
        if arguments.force_layers is not None or arguments.force_from_run is not None:
            parser.error("--selection-cap excludes --force-layers and --force-from-run")
    if arguments.identity_gain_floor is not None:
        if arguments.variant not in ("V2", "V3"):
            parser.error("--identity-gain-floor needs identity init (--variant V2 or V3)")
        if not arguments.identity_gain_floor > 0:
            parser.error("--identity-gain-floor must be positive")
    if arguments.optimizer == "adamw":
        if arguments.adamw_weight_decay is None or arguments.adamw_weight_decay < 0:
            parser.error("--optimizer adamw needs a non-negative --adamw-weight-decay")
    elif arguments.adamw_weight_decay is not None:
        parser.error("--adamw-weight-decay is only for --optimizer adamw")
    if arguments.protect_regrowth_fanout is not None and not arguments.protect_regrowth_fanout > 0:
        parser.error("--protect-regrowth-fanout must be positive")
    if arguments.stop_after_epoch is not None and arguments.stop_after_epoch < 1:
        parser.error("--stop-after-epoch must be at least 1")
    if arguments.smoke:
        arguments.epochs = 3
        arguments.growth_every = 1
        arguments.last_growth_epoch = 2
        if arguments.branch_event is None:
            arguments.stats_batches = 2
            arguments.scoring_batches = 2
        # else: not reduced, because on few images an event may reject an install that the arms need.
        arguments.scoring_batch_size = 64
        arguments.batch_size = 64
        arguments.limit_train_batches = arguments.limit_train_batches or 10
        arguments.limit_test_batches = arguments.limit_test_batches or 4
        installed_cap = arguments.max_added_neurons
        if arguments.pair_records:
            # Keep the installed cap's ratio to the searched one (1/2 or 1).
            arguments.max_added_neurons = max(1, 4 * arguments.max_added_neurons // arguments.pair_search_cap)
            arguments.pair_search_cap = 4
        arguments.max_added_neurons = min(arguments.max_added_neurons, 4)
        if arguments.selection_cap is not None:
            # Keep the selection cap's ratio to the installed one.
            arguments.selection_cap = max(1, arguments.max_added_neurons * arguments.selection_cap // installed_cap)
        if arguments.growth_amounts is not None:
            # The first events of the sequence, at the reduced cap.
            events = len(growth_dates(arguments))
            arguments.force_layers = ",".join(arguments.force_layers.split(",")[:events])
            arguments.growth_amounts = ",".join(
                str(min(amount, arguments.max_added_neurons)) for amount in growth_amounts(arguments)[:events])
        if arguments.control_image_order is not None:
            # The control's dates are the smoke dates too.
            arguments.control_image_order = f"{arguments.growth_every},{arguments.last_growth_epoch}"
        if arguments.open_dates is not None:
            # The first events, at the reduced cap, as with --growth-amounts; the other channels stay closed.
            dates = growth_dates(arguments)
            events = opening_events(arguments)[:len(dates)]
            dates = dates[:len(events)]
            arguments.open_dates = f"{dates[0]},{dates[-1]}"
            arguments.open_layers = ",".join(str(layer) for layer, _amount in events)
            arguments.open_amounts = ",".join(
                str(min(amount, arguments.max_added_neurons)) for _layer, amount in events)
        if arguments.open_epochs is not None:
            # The first later events at the smoke dates, the others never, all at the reduced cap.
            later = iter(growth_dates(arguments))
            schedule = [next(later, None) if date else date for date in opening_schedule(arguments)]
            arguments.open_epochs = ",".join("never" if date is None else str(date) for date in schedule)
            arguments.open_amounts = ",".join(
                str(min(amount, arguments.max_added_neurons)) for _layer, amount in opening_events(arguments))
        if arguments.restart_dates is not None:
            arguments.restart_dates = f"{arguments.growth_every},{arguments.last_growth_epoch}"
        if arguments.warmup_epochs is not None:
            arguments.warmup_epochs = min(arguments.warmup_epochs, arguments.epochs)
        if arguments.stop_after_epoch is not None:
            arguments.stop_after_epoch = min(arguments.stop_after_epoch, arguments.epochs)
        if arguments.branch_event is not None and arguments.branch_set != "first":
            # Two events only: open a block, then branch at its regrowth.
            arguments.branch_event, arguments.force_layers, arguments.selection_cap = 1, "0,0", None
    if arguments.stop_after_epoch is not None and arguments.stop_after_epoch > arguments.epochs:
        parser.error("--stop-after-epoch is after the last epoch")
    return arguments


def check_dataset_arguments(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> None:
    """Refuse CIFAR-100 for a network that grows, or without its folder."""
    if not arguments.cifar100:
        # The job script names the folder for every run; the record of a CIFAR-10 run does not hold it.
        arguments.cifar100_root = None
        return
    if arguments.hidden_widths is None:
        parser.error("--cifar100 needs --hidden-widths: no growing network was tried on it")
    if arguments.cifar100_root is None:
        parser.error("--cifar100 needs --cifar100-root")
    if arguments.download:
        parser.error("--download is for CIFAR-10 only")


def check_pair_arguments(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> None:
    """Refuse the pair options' invalid combinations, and turn on ``pair_records`` with them.

    A sign rule after the mirroring would flip one half of a pair onto the
    other (``2 A relu(B x)``), and before it would only rename the halves, so
    only ``--sign-rule svd``, which measures and flips nothing, is accepted.
    """
    if arguments.pair_control_half and not arguments.pair_install:
        parser.error("--pair-control-half needs --pair-install")
    if arguments.pair_install:
        if arguments.sign_rule not in (None, "svd"):
            parser.error("--pair-install excludes --sign-rule majority-active and minority-active")
        if arguments.sign_search_all:
            parser.error("--pair-install excludes --sign-search-all")
    if arguments.pair_search_all:
        if not arguments.line_search_all or not arguments.held_out_search:
            parser.error("--pair-search-all needs --line-search-all and --held-out-search")
        if arguments.pair_search_cap < 2:
            parser.error("--pair-search-cap must be at least 2")
    if arguments.pair_install or arguments.pair_search_all:
        arguments.pair_records = True
    if arguments.pair_records:
        if arguments.model != "resnet18":
            parser.error("the pair options need --model resnet18 (pre-activation blocks)")
        if arguments.scoring != "eval":
            parser.error("the pair options need --scoring eval")
        if arguments.candidate_normalization not in ("legacy_normalization", "none"):
            parser.error("the pair options need --candidate-normalization legacy_normalization or none")


def branch_skips(arguments: argparse.Namespace) -> set[str]:
    """What ``--branch-skip`` names."""
    return {name for name in arguments.branch_skip.split(",") if name}


def branch_probes_selection(arguments: argparse.Namespace) -> bool:
    """Whether the arms of ``BRANCH_SELECTION_ARMS`` compute the next event's choice of a block."""
    return arguments.branch_set == "placement" and BRANCH_PLACEMENT_PROBE not in branch_skips(arguments)


def check_branch_arguments(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> None:
    """Refuse options that a branching run does not support, and an event it cannot reach."""
    if arguments.replicate_tag is not None and arguments.replicate_tag < 1:
        parser.error("--replicate-tag must be at least 1")
    if (arguments.branch_event is None) != (arguments.branch_set is None):
        parser.error("--branch-event and --branch-set go together")
    if arguments.branch_event is None:
        if arguments.branch_skip or arguments.branch_canary:
            parser.error("--branch-skip and --branch-canary need --branch-event")
        return
    unknown = branch_skips(arguments) - set(BRANCH_OPTIONAL)
    if unknown:
        parser.error(f"--branch-skip: {', '.join(sorted(unknown))} is not optional")
    if arguments.optimizer != "adam" or arguments.scoring != "eval" or not arguments.pair_records:
        parser.error("--branch-event needs --optimizer adam, --scoring eval and --pair-records")
    excluded = {
        "--pair-install": arguments.pair_install, "--keep-optimizer-state": arguments.keep_optimizer_state,
        "--line-search-all": arguments.line_search_all, "--held-out-search": arguments.held_out_search,
        "--select-by drop-*": arguments.select_by != "score", "--sign-rule": arguments.sign_rule is not None,
        "--protect-regrowth-fanout": arguments.protect_regrowth_fanout is not None,
        "--force-from-run": arguments.force_from_run is not None,
        "--stop-after-epoch": arguments.stop_after_epoch is not None,
    }
    present = [option for option, value in excluded.items() if value]
    if present:
        parser.error(f"--branch-event excludes {', '.join(present)}")
    if arguments.selection_cap is not None and arguments.selection_cap > arguments.max_added_neurons // 2:
        parser.error("--branch-event: the pairs install half of --max-added-neurons, below --selection-cap")
    event_epoch = (arguments.branch_event + 1) * arguments.growth_every
    if arguments.branch_event < 0 or event_epoch > arguments.last_growth_epoch:
        parser.error(f"--branch-event {arguments.branch_event}: no such growth event")
    if event_epoch + arguments.growth_every > arguments.epochs:
        parser.error("--branch-event: the arms would train past the last epoch")


def fixed_widths(arguments: argparse.Namespace) -> tuple[int, ...] | None:
    """The widths of ``--hidden-widths``, None for a growing run."""
    return None if arguments.hidden_widths is None else parsed_widths(arguments.hidden_widths)


def parsed_widths(text: str) -> tuple[int, ...]:
    """The hidden widths that an option holds, one per block."""
    return tuple(int(width) for width in text.split(","))


def check_fixed_width_arguments(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> None:
    """Refuse widths that are not a ResNet-18's, and options that only a growing run has."""
    if arguments.hidden_widths is None and arguments.widths_from_index is None:
        return
    if arguments.widths_from_index is not None:
        # The widths are read when the run starts (see ``source_run``).
        if arguments.hidden_widths is not None:
            parser.error("--widths-from-index and --hidden-widths are exclusive")
        widths = BLOCK_CHANNELS
    else:
        try:
            widths = fixed_widths(arguments)
        except ValueError:
            parser.error("--hidden-widths must be integers separated by commas")
    if len(widths) != len(BLOCK_CHANNELS) or min(widths) < 0 or max(widths) == 0:
        parser.error(f"--hidden-widths must be {len(BLOCK_CHANNELS)} widths of at least 0, not all 0")
    if arguments.model != "resnet18":
        parser.error("--hidden-widths needs --model resnet18")
    excluded = {
        "--pair-install": arguments.pair_install, "--pair-search-all": arguments.pair_search_all,
        "--pair-records": arguments.pair_records, "--line-search-all": arguments.line_search_all,
        "--sign-rule": arguments.sign_rule is not None, "--selection-cap": arguments.selection_cap is not None,
        "--keep-optimizer-state": arguments.keep_optimizer_state,
        "--identity-gain-floor": arguments.identity_gain_floor is not None,
        "--protect-regrowth-fanout": arguments.protect_regrowth_fanout is not None,
        "--force-layers": arguments.force_layers is not None,
        "--force-from-run": arguments.force_from_run is not None,
        "--branch-event": arguments.branch_event is not None,
    }
    present = [option for option, value in excluded.items() if value]
    if present:
        parser.error(f"--hidden-widths excludes {', '.join(present)}")


def grows_after(epoch: int, every: int, last: int) -> bool:
    """Whether a run that grows after every ``every`` epochs up to ``last`` grows after ``epoch`` (from 1)."""
    return epoch % every == 0 and epoch <= last


def growth_dates(arguments: argparse.Namespace) -> list[int]:
    """The epochs (from 1) after which the run grows."""
    return [epoch for epoch in range(1, arguments.epochs + 1)
            if epoch >= arguments.first_growth_epoch
            and grows_after(epoch, arguments.growth_every, arguments.last_growth_epoch)]


def equal_cost_amounts(arguments: argparse.Namespace, step: int, widths: Iterable[int]) -> tuple[int, ...]:
    """The channels that growth step ``step`` (from 0) buys in each block of a network with these hidden widths.

    The steps share the parameters between ``--start-widths`` and ``--target-widths`` equally. A step buys whole
    channels, and what is left over goes to the next one: whatever the blocks, all steps up to this one spend less
    than one channel fewer than their share.
    """
    start, target = (hidden_parameters(parsed_widths(text))
                     for text in (arguments.start_widths, arguments.target_widths))
    steps = len(growth_dates(arguments)) * arguments.growths_per_date
    left = (step + 1) * (target - start) // steps - (hidden_parameters(tuple(widths)) - start)
    return tuple(left // cost for cost in HIDDEN_CHANNEL_PARAMETERS)


def check_equal_cost_arguments(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> None:
    """Refuse a start, growth steps and a choice at equal parameters that do not belong together."""
    if min(arguments.first_growth_epoch, arguments.growths_per_date, arguments.split_statistics or 1) < 1:
        parser.error("--first-growth-epoch, --growths-per-date and --split-statistics must be at least 1")
    if arguments.select_by not in EQUAL_COST_RULES:
        # A copy of such a run names its start, which is checked when the run is read (see ``openings_of_run``).
        start = (None, None) if arguments.openings_from_source else (arguments.start_widths, arguments.target_widths)
        if (*start, arguments.first_growth_epoch, arguments.growths_per_date) != (None, None, 1, 1):
            parser.error("--start-widths, --target-widths, --first-growth-epoch and --growths-per-date need "
                         "--select-by neurons-equal-cost")
        if arguments.refreshed_scores is not None:
            parser.error("--refreshed-scores needs --select-by neurons-equal-cost")
        return
    if arguments.refreshed_scores is not None and arguments.refreshed_scores < 1:
        parser.error("--refreshed-scores must be at least 1")
    if arguments.model != "resnet18" or arguments.optimizer != "adam" or arguments.statistical_threshold != 0:
        parser.error("--select-by neurons-equal-cost needs --model resnet18, --optimizer adam and "
                     "--statistical-threshold 0")
    if arguments.start_widths is None or arguments.target_widths is None:
        parser.error("--select-by neurons-equal-cost needs --start-widths and --target-widths")
    try:
        start, target = parsed_widths(arguments.start_widths), parsed_widths(arguments.target_widths)
    except ValueError:
        parser.error("--start-widths and --target-widths must be integers separated by commas")
    if not len(start) == len(target) == len(BLOCK_CHANNELS) or min(start) < 1 or any(
            first > last for first, last in zip(start, target)):
        parser.error(f"--start-widths must be {len(BLOCK_CHANNELS)} widths of at least 1, none above --target-widths")
    excluded = {
        "--smoke": arguments.smoke, "--hidden-widths": arguments.hidden_widths is not None,
        "--widths-from-index": arguments.widths_from_index is not None, "--pair-records": arguments.pair_records,
        "--line-search-all": arguments.line_search_all, "--sign-rule": arguments.sign_rule is not None,
        "--selection-cap": arguments.selection_cap is not None, "--force-layers": arguments.force_layers is not None,
        "--force-from-run": arguments.force_from_run is not None, "--branch-event": arguments.branch_event is not None,
    }
    present = [option for option, value in excluded.items() if value]
    if present:
        parser.error(f"--select-by neurons-equal-cost excludes {', '.join(present)}")
    if not growth_dates(arguments) or min(equal_cost_amounts(arguments, 0, start)) < 1:
        parser.error("--select-by neurons-equal-cost: the first growth step must buy a channel in every block")


def growth_amounts(arguments: argparse.Namespace) -> list[int] | None:
    """The neurons per event of ``--growth-amounts``, None without it."""
    if arguments.growth_amounts is None:
        return None
    return [int(amount) for amount in arguments.growth_amounts.split(",")]


def control_dates(arguments: argparse.Namespace) -> tuple[int, int] | None:
    """Interval and last date of ``--control-image-order``, None without it."""
    if arguments.control_image_order is None:
        return None
    every, last = (int(number) for number in arguments.control_image_order.split(","))
    return every, last


def check_sequence_arguments(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> None:
    """Refuse a sequence that does not fit the run's growth events, and options that would not follow it."""
    if arguments.control_image_order is not None:
        try:
            dates = control_dates(arguments)
        except ValueError:
            parser.error("--control-image-order must be two integers separated by a comma")
        if min(dates) < 1:
            parser.error("--control-image-order must be two positive integers")
        if arguments.hidden_widths is not None or arguments.branch_event is not None:
            parser.error("--control-image-order excludes --hidden-widths and --branch-event")
    if arguments.growth_amounts is None:
        return
    if arguments.force_layers is None:
        parser.error("--growth-amounts needs --force-layers")
    try:
        amounts, layers = growth_amounts(arguments), [int(layer) for layer in arguments.force_layers.split(",")]
    except ValueError:
        parser.error("--growth-amounts and --force-layers must be integers separated by commas")
    if min(amounts) < 1:
        parser.error("--growth-amounts must be at least 1")
    events = len(growth_dates(arguments))
    if not len(amounts) == len(layers) == events:
        parser.error(f"--growth-amounts: {len(amounts)} amounts and {len(layers)} layers for {events} growth events")
    excluded = {
        "--pair-install": arguments.pair_install, "--pair-search-all": arguments.pair_search_all,
        "--line-search-all": arguments.line_search_all, "--branch-event": arguments.branch_event is not None,
    }
    present = [option for option, value in excluded.items() if value]
    if present:
        parser.error(f"--growth-amounts excludes {', '.join(present)}")


def opening_events(arguments: argparse.Namespace) -> list[tuple[int, int]]:
    """Block and number of channels of each event of ``--open-layers``, empty without it."""
    if arguments.open_layers is None:
        return []
    layers, amounts = ([int(number) for number in sequence.split(",")]
                       for sequence in (arguments.open_layers, arguments.open_amounts))
    return list(zip(layers, amounts, strict=True))


def opening_dates(arguments: argparse.Namespace) -> range | None:
    """The epochs (from 1) after which channels open, None if all of them are open from the start."""
    if arguments.open_dates is None:
        return None
    first, last = (int(number) for number in arguments.open_dates.split(","))
    return range(first, last + 1)


def opening_schedule(arguments: argparse.Namespace) -> list[int | None]:
    """When each event of ``--open-layers`` happens: after this epoch, 0 for before the first one, None for never."""
    if arguments.open_epochs is not None:
        return [None if date == "never" else int(date) for date in arguments.open_epochs.split(",")]
    dates = opening_dates(arguments)
    return [0] * len(opening_events(arguments)) if dates is None else list(dates)


def restart_dates(arguments: argparse.Namespace) -> range:
    """The epochs (from 1) of ``--restart-dates``, empty without it."""
    if arguments.restart_dates is None:
        return range(0)
    first, last = (int(number) for number in arguments.restart_dates.split(","))
    return range(first, last + 1)


def check_restart_arguments(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> None:
    """Refuse restarts that do not fit the run, or whose steps would not be recorded."""
    if arguments.restart_dates is None:
        return
    if (arguments.hidden_widths is None and arguments.start_widths is None) or arguments.optimizer != "adam":
        parser.error("--restart-dates needs --hidden-widths or --start-widths, and --optimizer adam")
    try:
        dates = restart_dates(arguments)
    except ValueError:
        parser.error("--restart-dates must be two integers separated by a comma")
    if not dates or dates[0] < 1 or dates[-1] >= arguments.epochs:
        parser.error("--restart-dates must be epochs in order, before the last one")


def check_warmup_arguments(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> None:
    """Refuse a warm-up that is longer than the run, or for a kind of run that it was not tried on."""
    if arguments.warmup_epochs is None:
        return
    if arguments.hidden_widths is None or arguments.optimizer != "adam":
        parser.error("--warmup-epochs needs --hidden-widths and --optimizer adam")
    if arguments.open_layers is not None or arguments.start_from_growing or arguments.restart_dates is not None:
        parser.error("--warmup-epochs excludes --open-layers, --start-from-growing and --restart-dates")
    if not 1 <= arguments.warmup_epochs <= arguments.epochs:
        parser.error("--warmup-epochs must be between 1 and --epochs")


def check_opening_schedule(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> None:
    """Refuse ``--open-epochs`` that do not fit the events of ``--open-layers`` or the run."""
    if arguments.open_epochs is None:
        return
    if arguments.open_dates is not None:
        parser.error("--open-epochs excludes --open-dates")
    try:
        schedule = opening_schedule(arguments)
    except ValueError:
        parser.error("--open-epochs must be integers or 'never', separated by commas")
    dates = [date for date in schedule if date is not None]
    later = [date for date in dates if date != 0]
    if (len(schedule) != len(opening_events(arguments)) or schedule[:len(dates)] != sorted(dates)
            or len(set(later)) != len(later) or any(not 1 <= date < arguments.epochs for date in later)):
        parser.error("--open-epochs must be one entry per event, in order ('never' last), at most one per epoch after "
                     "the first, and before the last epoch")


def check_copy_arguments(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> None:
    """Refuse ``--openings-from-source`` without what it copies, or with other openings."""
    needed = {
        "--widths-from-index": arguments.widths_from_index, "--start-widths": arguments.start_widths,
        "--target-widths": arguments.target_widths, "--open-start": arguments.open_start,
    }
    missing = [option for option, value in needed.items() if value is None]
    if missing:
        parser.error(f"--openings-from-source needs {', '.join(missing)}")
    if arguments.optimizer != "adam":
        parser.error("--openings-from-source needs --optimizer adam: weight decay would act on closed channels")
    excluded = {
        "--open-layers": arguments.open_layers is not None, "--open-amounts": arguments.open_amounts is not None,
        "--open-dates": arguments.open_dates is not None, "--open-epochs": arguments.open_epochs is not None,
        "--start-from-growing": arguments.start_from_growing, "--smoke": arguments.smoke,
        "--select-by": arguments.select_by != "score",
    }
    present = [option for option, value in excluded.items() if value]
    if present:
        parser.error(f"--openings-from-source excludes {', '.join(present)}")


def check_opening_arguments(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> None:
    """Refuse openings that do not fill the network's widths, or that do not fit the run."""
    if arguments.openings_from_source:
        # The openings are read when the run starts (see ``openings_of_run``).
        check_copy_arguments(parser, arguments)
        return
    if arguments.start_from_growing and arguments.hidden_widths is None:
        parser.error("--start-from-growing needs --hidden-widths")
    if arguments.open_layers is None:
        if (arguments.open_amounts, arguments.open_dates, arguments.open_epochs, arguments.open_start) != (None,) * 4:
            parser.error("--open-amounts, --open-dates, --open-epochs and --open-start need --open-layers")
        return
    if arguments.hidden_widths is None or arguments.open_amounts is None:
        parser.error("--open-layers needs --hidden-widths and --open-amounts")
    if arguments.optimizer != "adam":
        parser.error("--open-layers needs --optimizer adam: weight decay would act on closed channels")
    try:
        events, dates = opening_events(arguments), opening_dates(arguments)
    except ValueError:
        parser.error("--open-layers and --open-amounts must be as many integers separated by commas, and --open-dates "
                     "two of them")
    if min(layer for layer, _amount in events) < 0 or min(amount for _layer, amount in events) < 1:
        parser.error("--open-layers must be at least 0, and --open-amounts at least 1")
    widths = fixed_widths(arguments)
    opened = [sum(amount for layer, amount in events if layer == block) for block in range(len(widths))]
    if max(layer for layer, _amount in events) >= len(widths) or opened != list(widths):
        parser.error(f"--open-amounts must add up to --hidden-widths, block by block, not to {opened}")
    if (dates is None and arguments.open_epochs is None) != (arguments.open_start is None):
        parser.error("--open-start goes together with --open-dates or --open-epochs")
    check_opening_schedule(parser, arguments)
    if dates is not None and (dates.start < 1 or len(dates) != len(events) or dates[-1] >= arguments.epochs):
        parser.error(f"--open-dates must be {len(events)} epochs, one per event, before the last epoch")


def apply_grid_index(arguments: argparse.Namespace) -> None:
    """Set model, optimizer, seed, variant and scoring from ``--grid-index``.

    The four arms of one (model, optimizer, seed) are consecutive indices.

    Raises
    ------
    IndexError
        if the index is outside the grid
    """
    models = arguments.grid_models.split(",")
    optimizers = arguments.grid_optimizers.split(",")
    seeds = [int(seed) for seed in arguments.grid_seeds.split(",")]
    grid = list(itertools.product(models, optimizers, seeds, ARMS))
    if not 0 <= arguments.grid_index < len(grid):
        raise IndexError(f"grid index {arguments.grid_index} outside 0..{len(grid) - 1}")
    model, optimizer, seed, (variant, scoring) = grid[arguments.grid_index]
    arguments.model, arguments.optimizer, arguments.seed = model, optimizer, seed
    arguments.variant, arguments.scoring = variant, scoring


def followup_configurations() -> list[dict[str, Any]]:
    """The follow-up grid, all on ResNet-18 (pre-activation).

    Indices 0-31 (stage A) need nothing else; 32-37 (stage B, the placement
    replay) read the layer sequences of stage A's eval-scored baseline and V3
    runs, so stage B is submitted with ``--dependency=afterany`` on stage A (a
    replay whose source did not finish fails in seconds).

    * 0-17: the Adam cell, seeds 0-2, every arm of ``FOLLOWUP_CELL_ARMS``;
    * 18: V2 with eval scoring, Adam, seed 0, which should reproduce V3 (index 1);
    * 19-24: the zero-width BatchNorm fix, baseline with eval scoring, Adam then
      SGD, seeds 0-2 (the unfixed Adam partners are in the cell);
    * 25-27: their unfixed SGD partners;
    * 28: the fix with train scoring (Adam, seed 0), a control: it cannot change
      any growth decision or training step, so training losses, layer choices,
      amplitudes and every ``*_train`` field must match index 2 exactly (test
      numbers and the eval-mode growth fields may differ);
    * 29-31: V3 with eval scoring and the fix, Adam, seeds 0-2: the stale
      statistics also shape V3's placement and its identity-init moments
      (partners: indices 1, 7, 13);
    * 32-37: V3 replaying the baseline's layer sequence, then the baseline
      replaying V3's, eval scoring, Adam, seeds 0-2 (no fix).

    Round 3 (indices 38-71, eval scoring, no fix, seeds 0-2 per item) tests why
    identity-init channels added to a grown block die. Its replays read stage
    A's results, so it needs no dependency. "V3's sequence" is the layer
    sequence of the Adam V3 run of the same seed (indices 1, 7, 13), whose
    partners on that sequence are those runs and the baseline replaying it
    (indices 35-37):

    * 38-40: V3 with SGD, free choice (partners: indices 25-27);
    * 41: SGD baseline, seed 0, a control: it repeats index 25 and must
      reproduce it exactly (same run name, so keep the two job directories apart);
    * 42-47: V3, then the baseline, with SGD, replaying V3's sequence (the
      stage-0 lock-in), so that SGD regrows a block that already has
      identity-init channels;
    * 48-53: the baseline, then V3, with Adam and the optimizer state carried
      across growth, free choice (partners: indices 0, 1, 6, 7, 12, 13);
    * 54-59: V3, then the baseline, with the state carried, replaying V3's
      sequence, which removes placement from the comparison;
    * 60-65: V3 with every install's gain raised to at least 1, free choice,
      then replaying V3's sequence;
    * 66-71: V3 with a gain floor of 0.2 on regrowths only (installs into a
      block that already has channels), free choice, then replaying V3's sequence.

    Round 4 (indices 72-174, eval scoring, seeds 0-2 per item; plan in
    ``docs/plans/2026-12-bn-growth-round4-plan.md`` of the analysis). Every run
    logs the line search of every candidate layer. Probes (72-143) stop early;
    "forced" probes grow Stage 0 Block 0 (layer 0) at events 0-3, which is where
    Adam V3 grows at its first six events in every seed, so the reference probes
    repeat earlier runs exactly up to their stop:

    * 72-92 (A0): the baseline, stopped after event 0 (epoch 2), under seven
      optimizer settings: Adam (lr 1e-3), AdamW (lr 1e-3, decoupled decay 0.25,
      the per-step shrink of SGD's lr 0.05 x decay 5e-4 with Nesterov momentum
      0.9), SGD (lr 0.05, decay 5e-4), SGD without decay, Adam at lr 1e-4, SGD at
      lr 0.005 with and without decay. References: indices 0, 6, 12 (Adam) and
      25-27 (SGD) up to event 0;
    * 93-116 (A1): V3, then V3 with every install's gain floored at 1, forced,
      stopped after epoch 8, under Adam, SGD, AdamW 0.25 and SGD without decay.
      References: Adam V3 = indices 1, 7, 13; Adam gf1 = 63-65; SGD V3 = 42-44;
    * 117-134 (A2): Adam, V3 forced, stopped after epoch 8, with a floor on
      first installs only at 0.2, 0.3, 0.5, 0.7 and 1, then a floor of 1 on
      regrowths only;
    * 135-143 (A3): V3 forced, stopped after epoch 8: Adam with the optimizer
      state carried (reference: indices 54-56), the same with regrowth
      protection at 0.05, then SGD with protection at 0.05 (its control is A1's
      SGD V3);
    * 144-149 (B2): Adam V3 replaying V3's sequence for 50 epochs with a floor
      of 1 on first installs only, then on regrowths only, with the final
      ablation (partners: indices 1, 7, 13 and 63-65);
    * 150-152 (B3): SGD V3 replaying Adam V3's sequence with every install's
      gain floored at 1, with the final ablation (partners: indices 42-47);
    * 153-158 (B4, conditional): V3, then the baseline, with SGD at lr 0.005
      (decay 5e-4), free choice, 50 epochs. Stage A found a stage-0 score lead
      at event 0 under this setting (references at lr 0.05: indices 38-40 and 25-27);
    * 159-170 (B6, conditional): Adam, free choice, 50 epochs, growing the layer
      with the largest realised loss drop: V3 then the baseline selecting by the
      train-mode drop (159-164), then by the eval-mode drop (165-170), with the
      held-out search (partners: indices 1, 7, 13 and 0, 6, 12);
    * 171-174 (B6 GPU precheck): seed 0, stopped after epoch 2: V3 then the
      baseline by the train-mode drop, then by the eval-mode drop. Their event-0
      search must equal that of indices 93 (V3) and 72 (baseline).

    Sign rule (indices 175-250, eval scoring, free choice, the zero-width fix on,
    the all-candidate search logged; plan in ``docs/plans/2026-12-sign-rule-plan.md``
    of the analysis). The installs are the baseline and V3 with every install's
    gain floored at 1 (gf1):

    * 175-214 (stage A, probes stopped after epoch 8, 4 events): SGD then Adam;
      for each, the baseline then gf1; seeds 0-9. Each installs the SVD's signs
      (``--sign-rule svd``) and also searches every candidate under the two other
      rules (``--sign-search-all``), so the three sign patterns are compared on
      the same network at every event;
    * 215-250 (stage B, 50 epochs): Adam; the baseline then gf1; for each,
      ``--sign-rule`` svd, majority-active, minority-active; seeds 0-5. TINY's
      score does not depend on the signs, so a seed's rules choose the same layer
      at event 0, and two rules' runs stay bit-identical until the first event
      whose chosen layer one of them flips (installed or rejected), in practice
      event 0's install.

    Pair install (indices from 251; gf1 installs, eval scoring, free choice, the
    zero-width fix on, the ``PAIR_AMPLITUDES`` grid, the all-candidate search
    logged with held-out images up to index 314; plan in
    ``docs/plans/2026-12-pair-install-plan.md`` of the analysis):

    * 251-290 (stage PA, probes stopped after epoch 8, 4 events): SGD then Adam;
      for each, single neurons with the SVD's signs (at most 32 per event), then
      pairs (at most 16, so 32 channels); seeds 0-9. Each also searches the four
      ``PAIR_PATTERNS`` at every event. A seed's two installs share the network,
      the proposals and the pattern searches of event 0, but each scores the
      layers with its own number of directions;
    * 291-314 (first design of stage PB, replaced by 315-374 and not run):
      Adam, 50 epochs; single neurons (at most 32), pairs (16), pairs (32), the
      half control (16); seeds 0-5, with the final ablation;
    * 315-374 (stage PB, 50 epochs): Adam; single neurons (at most 32), pairs
      (16), the half control (16); seeds 0-19, with the final ablation. Every arm
      chooses its layer with 16 directions (``--selection-cap 16``). That is the
      pairs' own cap, so up to epoch 8 the pairs' runs of seeds 0-9 repeat
      281-290. The all-candidate search is off: it is logging that takes more
      than half of a run, and the time pays for the seeds 10-19.

    Growth procedure (indices from 519; Adam, 50 epochs, seeds 0-5; plan in
    ``docs/plans/2026-12-growth-procedure-plan.md`` of the analysis). Three
    changes to stage PB's single neurons, in every combination: G, a sequence of
    layers and amounts that ends at the widths of 508-513 (``spread_sequence``)
    instead of the control's own sequence, replayed; T, an event after every
    epoch up to 20 instead of every second one up to 40; K, Adam's state kept
    across growth:

    * 519-524 G, 525-530 T, 531-536 K, 537-542 GT, 543-548 GK, 549-554 TK,
      555-560 GTK;
    * 561: the control of seed 1 (316) replayed, which must repeat it.

    Late channels (indices 562-580, plan in
    ``docs/plans/2026-12-late-channels-plan.md`` of the analysis), seeds 0-5 per
    item: fixed-width networks whose channels start closed and open at the dates,
    in the blocks and in the numbers of an early growing run, without any TINY step:

    * 562-567 (Z): the control's sequence (partners: 525-530 and 498-503), opened
      with outgoing weights 0;
    * 568-573 (GZ) and 574-579 (GD): the spread sequence (partners: 537-542 and
      508-513), opened with outgoing weights 0, then with PyTorch's default;
    * 580: index 508 with every channel open from the start, which must repeat it.

    Early blocks (indices 581-598, plan in
    ``docs/plans/2026-12-early-blocks-plan.md`` of the analysis), seeds 0-5 per
    item: 574-579 with other opening times and the same restarts of Adam:

    * 581-586 (B): the first channels of every block open from the start;
    * 587-592 (W): each block opens once, at its full width, when 574-579 open it;
    * 593-598 (N): the first channels only, open from the start.

    Early widening (indices 599-622, plan in
    ``docs/plans/2026-12-early-widening-plan.md`` of the analysis): the same start
    and restarts, on the networks of 508-517:

    * 599-608 (ER, seeds 0-9): every channel of 581-586 open from the start;
    * 609-618 (BW, seeds 0-9): the first channels of every block from the start,
      the others of a block at once, when 587-592 open it;
    * 619-622 (B, seeds 6-9): more seeds of 581-586.

    TINY's widths (indices 623-655): see ``tiny_width_configurations``. The cause of
    their gain (indices 656-688): see ``growth_cause_configurations``.

    Returns
    -------
    list[dict[str, Any]]
        one dict of argument values per index
    """
    base = {"model": "resnet18", "zero_width_bn_fix": False, "force_from_run": None,
            "keep_optimizer_state": False, "identity_gain_floor": None,
            "gain_floor_scope": "all",
            # Round-4 keys, at their defaults: every index sets them, so no
            # command-line value of these flags leaks into an index.
            "sgd_lr": DEFAULT_SGD_LR, "adam_lr": DEFAULT_ADAM_LR,
            "weight_decay": DEFAULT_WEIGHT_DECAY, "adamw_weight_decay": None,
            "force_layers": None, "stop_after_epoch": None,
            "protect_regrowth_fanout": None, "line_search_all": False,
            "final_ablation": False, "select_by": "score", "held_out_search": False,
            "sign_rule": None, "sign_search_all": False,
            "pair_install": False, "pair_control_half": False, "pair_search_all": False,
            "pair_records": False, "selection_cap": None,
            "branch_event": None, "branch_set": None, "replicate_tag": None, "hidden_widths": None,
            "growth_amounts": None, "control_image_order": None, "open_layers": None, "open_amounts": None,
            "open_dates": None, "open_start": None, "start_from_growing": False,
            "open_epochs": None, "restart_dates": None, "start_widths": None, "target_widths": None,
            "first_growth_epoch": 1, "growths_per_date": 1, "widths_from_index": None,
            "openings_from_source": False, "refreshed_scores": None, "warmup_epochs": None}
    configurations: list[dict[str, Any]] = []
    for seed in GRID_SEEDS:
        for variant, scoring in FOLLOWUP_CELL_ARMS:
            configurations.append(
                base | {"optimizer": "adam", "seed": seed, "variant": variant, "scoring": scoring}
            )
    configurations.append(
        base | {"optimizer": "adam", "seed": 0, "variant": "V2", "scoring": "eval"}
    )
    for optimizer in ("adam", "sgd"):
        for seed in GRID_SEEDS:
            configurations.append(
                base | {"optimizer": optimizer, "seed": seed, "variant": "baseline",
                        "scoring": "eval", "zero_width_bn_fix": True}
            )
    for seed in GRID_SEEDS:
        configurations.append(
            base | {"optimizer": "sgd", "seed": seed, "variant": "baseline", "scoring": "eval"}
        )
    configurations.append(
        base | {"optimizer": "adam", "seed": 0, "variant": "baseline", "scoring": "train",
                "zero_width_bn_fix": True}
    )
    for seed in GRID_SEEDS:
        configurations.append(
            base | {"optimizer": "adam", "seed": seed, "variant": "V3", "scoring": "eval",
                    "zero_width_bn_fix": True}
        )
    for variant, source_variant in (("V3", "baseline"), ("baseline", "V3")):
        for seed in GRID_SEEDS:
            configurations.append(
                base | {"optimizer": "adam", "seed": seed, "variant": variant, "scoring": "eval",
                        "force_from_run": f"resnet18_adam_{source_variant}_eval_seed{seed}"}
            )
    # Round 3.
    evaluation = base | {"scoring": "eval"}
    for seed in GRID_SEEDS:
        configurations.append(evaluation | {"optimizer": "sgd", "seed": seed, "variant": "V3"})
    configurations.append(evaluation | {"optimizer": "sgd", "seed": 0, "variant": "baseline"})
    for variant in ("V3", "baseline"):
        for seed in GRID_SEEDS:
            configurations.append(
                evaluation | {"optimizer": "sgd", "seed": seed, "variant": variant,
                              "force_from_run": f"resnet18_adam_V3_eval_seed{seed}"}
            )
    for variant in ("baseline", "V3"):
        for seed in GRID_SEEDS:
            configurations.append(
                evaluation | {"optimizer": "adam", "seed": seed, "variant": variant,
                              "keep_optimizer_state": True}
            )
    for variant in ("V3", "baseline"):
        for seed in GRID_SEEDS:
            configurations.append(
                evaluation | {"optimizer": "adam", "seed": seed, "variant": variant,
                              "keep_optimizer_state": True,
                              "force_from_run": f"resnet18_adam_V3_eval_seed{seed}"}
            )
    for floor, scope in ((1.0, "all"), (0.2, "regrowth")):
        for replay in (False, True):
            for seed in GRID_SEEDS:
                configurations.append(
                    evaluation | {"optimizer": "adam", "seed": seed, "variant": "V3",
                                  "identity_gain_floor": floor, "gain_floor_scope": scope,
                                  "force_from_run": f"resnet18_adam_V3_eval_seed{seed}"
                                  if replay else None}
                )
    # Round 4.
    logged = evaluation | {"line_search_all": True}
    forced_probe = logged | {"force_layers": "0,0,0,0", "stop_after_epoch": 8}
    settings = {
        "adam": {"optimizer": "adam"},
        "adamw": {"optimizer": "adamw", "adamw_weight_decay": 0.25},
        "sgd": {"optimizer": "sgd"},
        "sgd_no_decay": {"optimizer": "sgd", "weight_decay": 0.0},
        "adam_lr1e-4": {"optimizer": "adam", "adam_lr": 1e-4},
        "sgd_lr0.005": {"optimizer": "sgd", "sgd_lr": 0.005},
        "sgd_lr0.005_no_decay": {"optimizer": "sgd", "sgd_lr": 0.005, "weight_decay": 0.0},
    }
    for setting in settings.values():
        for seed in GRID_SEEDS:
            configurations.append(
                logged | setting | {"seed": seed, "variant": "baseline", "stop_after_epoch": 2}
            )
    for setting_name in ("adam", "sgd", "adamw", "sgd_no_decay"):
        for floor in (None, 1.0):
            for seed in GRID_SEEDS:
                configurations.append(
                    forced_probe | settings[setting_name]
                    | {"seed": seed, "variant": "V3", "identity_gain_floor": floor}
                )
    for floor, scope in ((0.2, "first"), (0.3, "first"), (0.5, "first"), (0.7, "first"),
                         (1.0, "first"), (1.0, "regrowth")):
        for seed in GRID_SEEDS:
            configurations.append(
                forced_probe | {"optimizer": "adam", "seed": seed, "variant": "V3",
                                "identity_gain_floor": floor, "gain_floor_scope": scope}
            )
    for optimizer, keep, protect in (("adam", True, None), ("adam", True, 0.05),
                                     ("sgd", False, 0.05)):
        for seed in GRID_SEEDS:
            configurations.append(
                forced_probe | {"optimizer": optimizer, "seed": seed, "variant": "V3",
                                "keep_optimizer_state": keep,
                                "protect_regrowth_fanout": protect}
            )
    for scope in ("first", "regrowth"):
        for seed in GRID_SEEDS:
            configurations.append(
                logged | {"optimizer": "adam", "seed": seed, "variant": "V3",
                          "identity_gain_floor": 1.0, "gain_floor_scope": scope,
                          "force_from_run": f"resnet18_adam_V3_eval_seed{seed}",
                          "final_ablation": True}
            )
    for seed in GRID_SEEDS:
        configurations.append(
            logged | {"optimizer": "sgd", "seed": seed, "variant": "V3",
                      "identity_gain_floor": 1.0, "gain_floor_scope": "all",
                      "force_from_run": f"resnet18_adam_V3_eval_seed{seed}",
                      "final_ablation": True}
        )
    for variant in ("V3", "baseline"):
        for seed in GRID_SEEDS:
            configurations.append(
                logged | settings["sgd_lr0.005"] | {"seed": seed, "variant": variant}
            )
    by_drop = logged | {"optimizer": "adam", "held_out_search": True}
    for mode in ("drop-train", "drop-eval"):
        for variant in ("V3", "baseline"):
            for seed in GRID_SEEDS:
                configurations.append(by_drop | {"seed": seed, "variant": variant, "select_by": mode})
    for mode in ("drop-train", "drop-eval"):
        for variant in ("V3", "baseline"):
            configurations.append(
                by_drop | {"seed": 0, "variant": variant, "select_by": mode, "stop_after_epoch": 2}
            )
    # Sign rule.
    signed = logged | {"zero_width_bn_fix": True}
    installs = (("baseline", None), ("V3", 1.0))
    for optimizer in ("sgd", "adam"):
        for variant, floor in installs:
            for seed in range(10):
                configurations.append(
                    signed | {"optimizer": optimizer, "seed": seed, "variant": variant,
                              "identity_gain_floor": floor, "sign_rule": "svd",
                              "sign_search_all": True, "stop_after_epoch": 8}
                )
    for variant, floor in installs:
        for rule in SIGN_RULES:
            for seed in range(6):
                configurations.append(
                    signed | {"optimizer": "adam", "seed": seed, "variant": variant,
                              "identity_gain_floor": floor, "sign_rule": rule}
                )
    # Pair install. The cap and the amplitudes are set here only, so an earlier
    # index still takes them from the command line.
    paired = signed | {"variant": "V3", "identity_gain_floor": 1.0, "held_out_search": True,
                       "pair_records": True, "amplitudes": PAIR_AMPLITUDES_ARGUMENT}
    single = {"max_added_neurons": 32}
    pairs = {"pair_install": True}
    for optimizer in ("sgd", "adam"):
        for install in (single, pairs | {"max_added_neurons": 16}):
            for seed in range(10):
                configurations.append(
                    paired | install | {"optimizer": optimizer, "seed": seed, "pair_search_all": True,
                                        "pair_search_cap": 32, "stop_after_epoch": 8}
                )
    for install in (single, pairs | {"max_added_neurons": 16}, pairs | {"max_added_neurons": 32},
                    pairs | {"max_added_neurons": 16, "pair_control_half": True}):
        for seed in range(6):
            configurations.append(
                paired | install | {"optimizer": "adam", "seed": seed, "final_ablation": True}
            )
    for install in (single, pairs | {"max_added_neurons": 16},
                    pairs | {"max_added_neurons": 16, "pair_control_half": True}):
        for seed in range(20):
            configurations.append(
                paired | install | {"optimizer": "adam", "seed": seed, "final_ablation": True,
                                    "selection_cap": 16, "line_search_all": False, "held_out_search": False}
            )
    # Branching runs: stage PB's single neurons, stopped at a growth event.
    branching = paired | single | {"optimizer": "adam", "final_ablation": True, "selection_cap": 16,
                                   "line_search_all": False, "held_out_search": False}
    events = {event: {"branch_event": event, "branch_set": arms}
              for event, arms in ((0, "first"), (1, "regrowth"), (10, "placement"))}
    for event, seeds in ((0, range(20)), (1, range(20)), (10, range(20)), (0, range(20, 40))):
        configurations += [branching | events[event] | {"seed": seed} for seed in seeds]
    configurations += [branching | events[event] | {"seed": 1, "replicate_tag": 1} for event in events]
    for event in (1, 10):
        configurations += [branching | events[event] | {"seed": seed} for seed in range(20, 40)]
    # Fixed widths, trained without growth: those that stage PB's single-neuron runs grew to, then as many
    # parameters spread over every block. Last, a repeat of the first of those runs.
    fixed = base | {"optimizer": "adam", "variant": "V3", "scoring": "eval", "zero_width_bn_fix": True,
                    "final_ablation": True}
    for widths_of in (tuple, spread_widths):
        configurations += [fixed | {"seed": seed, "hidden_widths": ",".join(map(str, widths_of(widths)))}
                           for seed, widths in enumerate(GROWN_WIDTHS)]
    configurations.append(configurations[STAGE_PB_SINGLE] | {"replicate_tag": 1})
    configurations += procedure_configurations(configurations[STAGE_PB_SINGLE])
    configurations += opening_configurations(configurations)
    configurations += early_block_configurations(configurations)
    configurations += early_widening_configurations(configurations)
    configurations += tiny_width_configurations(configurations)
    configurations += growth_cause_configurations(configurations)
    configurations += cifar100_configurations(configurations)
    configurations += cifar100_control_configurations(configurations)
    configurations += cifar100_warmup_configurations(configurations)
    return configurations


def procedure_configurations(control: dict[str, Any]) -> list[dict[str, Any]]:
    """The growth-procedure runs: three changes to ``control``, in every combination, then a replay of seed 1.

    Returns
    -------
    list[dict[str, Any]]
        one dict of argument values per run, from follow-up index 519
    """
    # The control chooses its layers with a cap that only choosing uses.
    replay = control | {"selection_cap": None, "statistical_threshold": 0.0, "growth_every": 2, "last_growth_epoch": 40}

    def sequence(spread: bool, seed: int) -> dict[str, Any]:
        layers, amounts = spread_sequence(spread_widths(GROWN_WIDTHS[seed])) if spread else GROWN_SEQUENCES[seed]
        return {"seed": seed, "force_layers": layers, "growth_amounts": amounts}

    early_dates = {"growth_every": 1, "last_growth_epoch": 20, "control_image_order": "2,40"}
    # G (spread), T (early), K (state kept), GT, GK, TK, GTK.
    arms = ((True, False, False), (False, True, False), (False, False, True), (True, True, False),
            (True, False, True), (False, True, True), (True, True, True))
    configurations = [replay | sequence(spread, seed) | (early_dates if early else {}) | {"keep_optimizer_state": kept}
                      for spread, early, kept in arms for seed in range(len(GROWN_SEQUENCES))]
    return [*configurations, replay | sequence(False, 1)]


def opening_configurations(configurations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The late-channel runs: fixed-width networks of the grid whose channels open at the early growth dates.

    Returns
    -------
    list[dict[str, Any]]
        one dict of argument values per run, from follow-up index 562: the
        control's sequence with zero start (Z), the spread sequence with zero
        start (GZ), then with default start (GD), seeds 0-5 each. Last, the spread
        network of seed 0 with every channel open from the start, which must
        repeat index 508
    """
    def network(spread: bool, seed: int) -> dict[str, Any]:
        layers, amounts = spread_sequence(spread_widths(GROWN_WIDTHS[seed])) if spread else GROWN_SEQUENCES[seed]
        return configurations[(FIXED_SPREAD if spread else FIXED_GROWN) + seed] | {
            "open_layers": layers, "open_amounts": amounts}

    late = {"open_dates": "1,20", "start_from_growing": True}
    return [*(network(spread, seed) | late | {"open_start": start}
              for spread, start in ((False, "zero"), (True, "zero"), (True, "default"))
              for seed in range(len(GROWN_SEQUENCES))),
            network(True, 0)]


def early_block_configurations(configurations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The early-block runs: the late, default-start runs of the spread sequence with other opening times.

    Returns
    -------
    list[dict[str, Any]]
        one dict of argument values per run, from follow-up index 581: the first
        channels of every block from the start and the later ones as before (B),
        every block at once at its full width (W), then the first channels from
        the start and never the later ones (N), seeds 0-5 each
    """
    blocks, events = len(BLOCK_CHANNELS), len(SPREAD_LAYERS)
    first, later = ["0"] * blocks, [str(date) for date in range(blocks + 1, events + 1)]

    def openings(arm: str, widths: str) -> dict[str, Any]:
        if arm == "W":
            return {"open_layers": ",".join(map(str, range(blocks))), "open_amounts": widths,
                    "open_epochs": ",".join(str(date) for date in range(1, blocks + 1))}
        return {"open_epochs": ",".join(first + (later if arm == "B" else ["never"] * len(later)))}

    late = configurations[LATE_DEFAULT:LATE_DEFAULT + len(GROWN_SEQUENCES)]
    return [run | {"open_dates": None, "restart_dates": f"1,{events}"} | openings(arm, run["hidden_widths"])
            for arm in "BWN" for run in late]


def early_widening_configurations(configurations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The early-widening runs: the start and the restarts of the early-block runs, with other opening times.

    Returns
    -------
    list[dict[str, Any]]
        one dict of argument values per run, from follow-up index 599: the
        spread sequence with every channel open from the start (ER, seeds 0-9),
        then with the later channels of a block open all at once, after the epoch
        after which W opens that block (BW, seeds 0-9), then the runs B of the
        seeds that the early-block runs lack (6-9)
    """
    blocks, events = len(BLOCK_CHANNELS), len(SPREAD_LAYERS)
    seeds, later = range(len(GROWN_WIDTHS)), range(blocks + 1, events + 1)

    def network(arm: str, seed: int) -> dict[str, Any]:
        fixed = configurations[FIXED_SPREAD + seed]
        layers, amounts = spread_sequence(spread_widths(GROWN_WIDTHS[seed]))
        dates = [0] * blocks + (list(later) if arm == "B" else [0] * len(later))
        openings = {"open_layers": layers, "open_amounts": amounts, "open_epochs": ",".join(map(str, dates))}
        if arm == "BW":
            openings = widened_in_turn(first_channels(seed), parsed_widths(fixed["hidden_widths"]))
        return fixed | openings | {
            "open_start": "default", "start_from_growing": True, "restart_dates": f"1,{events}"}

    return [network(arm, seed) for arm, which in (("ER", seeds), ("BW", seeds), ("B", seeds[len(GROWN_SEQUENCES):]))
            for seed in which]


def widened_in_turn(first: tuple[int, ...], widths: tuple[int, ...]) -> dict[str, str]:
    """BW's rule: the ``first`` channels of every block open before the first epoch, and all that block ``b`` (from 0)
    lacks to its width opens after epoch ``b + 1``. A block that lacks nothing has no later opening.
    """
    missing = [width - amount for width, amount in zip(widths, first, strict=True)]
    widened = [block for block, amount in enumerate(missing) if amount]
    events = [*((block, amount, 0) for block, amount in enumerate(first)),
              *((block, missing[block], block + 1) for block in widened)]
    layers, amounts, epochs = (",".join(map(str, numbers)) for numbers in zip(*events, strict=True))
    return {"open_layers": layers, "open_amounts": amounts, "open_epochs": epochs}


def first_channels(seed: int) -> tuple[int, ...]:
    """The channels that the first event of the spread sequence opens in each block: where BW and N start."""
    _layers, amounts = spread_sequence(spread_widths(GROWN_WIDTHS[seed]))
    return tuple(int(amount) for amount in amounts.split(",")[:len(BLOCK_CHANNELS)])


def even_split_widths(start: tuple[int, ...], target: tuple[int, ...]) -> tuple[int, ...]:
    """Hidden widths that share the parameters between ``start`` and ``target`` equally over the blocks, rounded."""
    share = (hidden_parameters(target) - hidden_parameters(start)) / len(start)
    return tuple(width + round(share / cost) for width, cost in zip(start, HIDDEN_CHANNEL_PARAMETERS, strict=True))


def tiny_width_configurations(configurations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The runs in which TINY chooses the widths, and their controls.

    Returns
    -------
    list[dict[str, Any]]
        one dict of argument values per run, from follow-up index 623: the
        network that TINY grows from BW's first channels to E's parameters (TG,
        seeds 0-9), the fixed-width networks with TG's final widths (P) and with
        the same parameters shared evenly over the blocks (R), seeds 0-9 each,
        then the first nine epochs of GT, E and BW of seed 0, which must repeat
        the finished runs 537, 508 and 609
    """
    control, seeds, first_index = configurations[STAGE_PB_SINGLE], range(len(GROWN_WIDTHS)), len(configurations)

    def as_text(widths: tuple[int, ...]) -> str:
        return ",".join(map(str, widths))

    def grown(seed: int) -> dict[str, Any]:
        first_date, last_date = TINY_WIDTH_DATES
        return control | {
            "seed": seed, "selection_cap": None, "pair_records": False, "statistical_threshold": 0.0,
            "growth_every": 1, "first_growth_epoch": first_date, "last_growth_epoch": last_date,
            "growths_per_date": TINY_WIDTH_STEPS, "control_image_order": "2,40",
            "restart_dates": f"1,{len(SPREAD_LAYERS)}", "select_by": "neurons-equal-cost",
            "start_widths": as_text(first_channels(seed)), "target_widths": as_text(spread_widths(GROWN_WIDTHS[seed]))}

    fixed = [configurations[FIXED_SPREAD + seed] for seed in seeds]
    return [*(grown(seed) for seed in seeds),
            *(fixed[seed] | {"hidden_widths": None, "widths_from_index": first_index + seed} for seed in seeds),
            *(fixed[seed] | {"hidden_widths": as_text(even_split_widths(
                first_channels(seed), spread_widths(GROWN_WIDTHS[seed])))} for seed in seeds),
            *(configurations[index] | {"stop_after_epoch": TINY_WIDTH_DATES[1] + 1}
              for index in (EARLY_SPREAD, FIXED_SPREAD, EARLY_WIDENED))]


def growth_cause_configurations(configurations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The runs that ask whether TINY's growth step, or growing as such, makes TG better.

    Returns
    -------
    list[dict[str, Any]]
        one dict of argument values per run, from follow-up index 656, for ``CAUSE_SEEDS`` each: TG again, with the
        scores after a refresh of the BatchNorm statistics logged at every growth step (TG2); the copy of each of these
        runs with random channels (Q); their final widths from the start (P2). Then the first nine epochs of TG of
        seed 0, with these scores, and of BW, which must repeat the finished runs 623 and 609, and of the copy of TG
        of seed 0
    """
    first_index, seeds, known = len(configurations), CAUSE_SEEDS, len(GROWN_WIDTHS)
    refreshed = {"refreshed_scores": CAUSE_REFRESH_BATCHES}

    def copied(seed: int, source_index: int) -> dict[str, Any]:
        grown = configurations[TINY_GROWN + seed % known]
        return configurations[FIXED_SPREAD + seed % known] | {
            "seed": seed, "hidden_widths": None, "widths_from_index": source_index, "openings_from_source": True,
            "open_start": "default",
            **{name: grown[name] for name in ("start_widths", "target_widths", "restart_dates")}}

    short = {"stop_after_epoch": TINY_WIDTH_DATES[1] + 1}
    return [*(configurations[TINY_GROWN + seed % known] | refreshed | {"seed": seed} for seed in seeds),
            *(copied(seed, first_index + place) for place, seed in enumerate(seeds)),
            *(configurations[FIXED_SPREAD + seed % known] | {
                "seed": seed, "hidden_widths": None, "widths_from_index": first_index + place}
              for place, seed in enumerate(seeds)),
            configurations[TINY_GROWN] | refreshed | short,
            # Index 655 has the name of this run without the tag.
            configurations[EARLY_WIDENED] | short | {"replicate_tag": 2},
            copied(0, TINY_GROWN) | short]


def cifar100_configurations(configurations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The CIFAR-100 runs: two choices of widths, each trained from the start and grown with random channels.

    Returns
    -------
    list[dict[str, Any]]
        one dict of argument values per run, from follow-up index 689: E (508-517), BW (609-618) and R (643-652) on
        CIFAR-100, then RB, which is to R what BW is to E, seeds 0-9 each; the first nine epochs of E and BW of
        seed 0 on CIFAR-10, which must repeat the finished runs 508 and 609; then the four arms for seeds 10-19, with
        the widths of seeds 0-9, which run only if the seeds spread too much
    """
    known = len(GROWN_WIDTHS)

    def network(arm: str, seed: int) -> dict[str, Any]:
        same_widths = seed % known
        widened = configurations[EARLY_WIDENED + same_widths]
        if arm == "BW":
            run = widened
        else:
            run = configurations[(FIXED_SPREAD if arm == "E" else EVEN_SPLIT) + same_widths]
        if arm == "RB":
            run = run | {name: widened[name] for name in ("open_start", "start_from_growing", "restart_dates")}
            run |= widened_in_turn(first_channels(same_widths), parsed_widths(run["hidden_widths"]))
        return run | {"seed": seed, "cifar100": True}

    def stage(seeds: range) -> list[dict[str, Any]]:
        return [network(arm, seed) for arm in ("E", "BW", "R", "RB") for seed in seeds]

    # Indices 654, 655 and 687 have the names of these repeats without a tag, or with tag 2.
    short = {"stop_after_epoch": TINY_WIDTH_DATES[1] + 1, "replicate_tag": 3}
    return [*stage(range(known)), *(configurations[index] | short for index in (FIXED_SPREAD, EARLY_WIDENED)),
            *stage(range(known, 2 * known))]


def cifar100_control_configurations(configurations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The control of the CIFAR-100 runs: does RB gain because it grows, or by its copied tensors and restarts?

    Returns
    -------
    list[dict[str, Any]]
        one dict of argument values per run, from follow-up index 771: RB (719-728) with every channel open from the
        start (RR, seeds 0-9), then the first nine epochs of RB of seed 0, which must repeat the finished run 719
    """
    def always_open(grown: dict[str, Any]) -> dict[str, Any]:
        return grown | {"open_epochs": ",".join("0" for _block in grown["open_layers"].split(","))}

    return [*(always_open(configurations[EVEN_SPLIT_GROWN + seed]) for seed in range(len(GROWN_WIDTHS))),
            configurations[EVEN_SPLIT_GROWN] | {"stop_after_epoch": TINY_WIDTH_DATES[1] + 1}]


def cifar100_warmup_configurations(configurations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The warm-up runs on CIFAR-100: does a gentle start do for the even split what growing does?

    Returns
    -------
    list[dict[str, Any]]
        one dict of argument values per run, from follow-up index 782: R (709-718) with a learning-rate warm-up (RW,
        seeds 0-9), then the first nine epochs of R of seed 0, which must repeat the finished run 709
    """
    return [*(configurations[EVEN_SPLIT_FIXED + seed] | {"warmup_epochs": WARMUP_EPOCHS}
              for seed in range(len(GROWN_WIDTHS))),
            configurations[EVEN_SPLIT_FIXED] | {"stop_after_epoch": TINY_WIDTH_DATES[1] + 1}]


def apply_followup_index(arguments: argparse.Namespace) -> None:
    """Set the run's configuration from ``--followup-index``.

    Raises
    ------
    IndexError
        if the index is outside the follow-up grid
    """
    configurations = followup_configurations()
    if not 0 <= arguments.followup_index < len(configurations):
        raise IndexError(
            f"follow-up index {arguments.followup_index} outside 0..{len(configurations) - 1}"
        )
    for key, value in configurations[arguments.followup_index].items():
        setattr(arguments, key, value)


def run_name(arguments: argparse.Namespace) -> str:
    """Name of the run, used for its JSON file."""
    name = (
        f"{arguments.model}_{arguments.optimizer}_{arguments.variant}_"
        f"{arguments.scoring}_seed{arguments.seed}"
    )
    if arguments.cifar100:
        name += "_cifar100"
    # Optimizer settings that differ from the defaults (round 4).
    learning_rate, default_rate = (
        (arguments.sgd_lr, DEFAULT_SGD_LR) if arguments.optimizer == "sgd"
        else (arguments.adam_lr, DEFAULT_ADAM_LR)
    )
    if learning_rate != default_rate:
        name += f"_lr{learning_rate:g}"
    if arguments.optimizer == "sgd" and arguments.weight_decay != DEFAULT_WEIGHT_DECAY:
        name += f"_wd{arguments.weight_decay:g}"
    if arguments.optimizer == "adamw":
        name += f"_wd{arguments.adamw_weight_decay:g}"
    if arguments.zero_width_bn_fix:
        name += "_zwfix"
    if arguments.keep_optimizer_state:
        name += "_keepopt"
    if arguments.identity_gain_floor is not None:
        prefix = {"all": "gf", "regrowth": "rgf", "first": "fgf"}[arguments.gain_floor_scope]
        name += f"_{prefix}{arguments.identity_gain_floor:g}"
    if arguments.protect_regrowth_fanout is not None:
        name += f"_prot{arguments.protect_regrowth_fanout:g}"
    if arguments.sign_rule is not None:
        name += f"_sign-{arguments.sign_rule}"
    if arguments.sign_search_all:
        name += "_signsearch"
    if arguments.pair_records:
        kind = "pairhalf" if arguments.pair_control_half else "pair" if arguments.pair_install else "single"
        name += f"_{kind}-k{arguments.max_added_neurons}"
        if arguments.amplitudes == PAIR_AMPLITUDES_ARGUMENT:
            name += "_sqrt2"
    if arguments.selection_cap is not None:
        name += f"_selcap{arguments.selection_cap}"
    if arguments.pair_search_all:
        name += "_pairsearch"
    if arguments.force_from_run is not None:
        _model, source_optimizer, source_variant = arguments.force_from_run.split("_")[:3]
        if source_optimizer == arguments.optimizer:
            name += f"_replay-{source_variant}"
        else:
            name += f"_replay-{source_optimizer}-{source_variant}"
    elif arguments.force_layers is not None:
        name += "_forced"
        if arguments.growth_amounts is not None:
            sequence = f"{arguments.force_layers};{arguments.growth_amounts}"
            name += (f"-{hashlib.sha1(sequence.encode()).hexdigest()[:8]}"
                     f"_e{arguments.growth_every}-{arguments.last_growth_epoch}_thr{arguments.statistical_threshold:g}")
    if arguments.control_image_order is not None:
        name += f"_order{'-'.join(map(str, control_dates(arguments)))}"
    if arguments.line_search_all:
        name += "_lsall"
    if arguments.select_by != "score":
        name += f"_sel{arguments.select_by}"
    elif arguments.held_out_search:
        name += "_heldout"
    if arguments.stop_after_epoch is not None:
        name += f"_stop{arguments.stop_after_epoch}"
    if arguments.branch_event is not None:
        name += f"_br{arguments.branch_event}"
    if arguments.hidden_widths is not None:
        name += f"_w{'-'.join(map(str, fixed_widths(arguments)))}"
    if arguments.open_layers is not None:
        sequence = f"{arguments.open_layers};{arguments.open_amounts}"
        name += f"_open-{hashlib.sha1(sequence.encode()).hexdigest()[:8]}"
        if arguments.open_dates is not None:
            name += f"_d{arguments.open_dates.replace(',', '-')}_{arguments.open_start}"
        if arguments.open_epochs is not None:
            name += f"_at-{hashlib.sha1(arguments.open_epochs.encode()).hexdigest()[:8]}_{arguments.open_start}"
    if arguments.restart_dates is not None:
        name += f"_restart{arguments.restart_dates.replace(',', '-')}"
    if arguments.start_from_growing:
        name += "_growstart"
    if arguments.start_widths is not None:
        widths, dates = f"{arguments.start_widths};{arguments.target_widths}", growth_dates(arguments)
        name += f"_thin-{hashlib.sha1(widths.encode()).hexdigest()[:8]}"
        if not arguments.openings_from_source:
            name += f"_d{dates[0]}-{dates[-1]}x{arguments.growths_per_date}"
    if arguments.widths_from_index is not None:
        name += f"_widths-of-{arguments.widths_from_index}"
    if arguments.openings_from_source:
        name += f"_openings-too_{arguments.open_start}"
    if arguments.refreshed_scores is not None:
        name += f"_refreshed{arguments.refreshed_scores}"
    if arguments.split_statistics is not None:
        name += f"_split{arguments.split_statistics}"
    if arguments.warmup_epochs is not None:
        name += f"_warmup{arguments.warmup_epochs}"
    if arguments.replicate_tag is not None:
        name += f"_rep{arguments.replicate_tag}"
    return name


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def find_cifar10(data_root: str, download: bool) -> Path:
    """Directory ``cifar-10-batches-py`` under ``data_root`` (downloaded if asked).

    Returns
    -------
    Path
        the directory holding the CIFAR-10 python batches

    Raises
    ------
    FileNotFoundError
        if CIFAR-10 is missing and ``download`` is False
    ValueError
        if the downloaded archive has the wrong checksum
    """
    root = Path(data_root)
    candidates = [root / "cifar-10-batches-py", *root.glob("*/cifar-10-batches-py")]
    for candidate in candidates:
        if (candidate / "data_batch_1").exists() and (candidate / "test_batch").exists():
            return candidate
    if not download:
        raise FileNotFoundError(f"no cifar-10-batches-py under {root}; use --download")
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "cifar-10-python.tar.gz"
    partial = archive.with_suffix(".partial")
    print(f"downloading {CIFAR10_URL} to {archive}", flush=True)
    urllib.request.urlretrieve(CIFAR10_URL, partial)
    digest = hashlib.md5(partial.read_bytes()).hexdigest()
    if digest != CIFAR10_MD5:
        partial.unlink()
        raise ValueError(f"CIFAR-10 archive checksum {digest} != {CIFAR10_MD5}")
    partial.rename(archive)
    with tarfile.open(archive) as handle:
        handle.extractall(root, filter="data")
    return root / "cifar-10-batches-py"


def find_cifar100(data_root: str) -> Path:
    """Directory ``cifar-100-python`` under ``data_root``, with the published training and test files.

    Raises
    ------
    FileNotFoundError
        if a file is missing
    ValueError
        if a file is not the published one
    """
    directory = Path(data_root) / "cifar-100-python"
    for name, expected in CIFAR100_MD5.items():
        digest = hashlib.md5((directory / name).read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"CIFAR-100 file {directory / name}: checksum {digest} != {expected}")
    return directory


def load_cifar100(directory: Path, device: torch.device) -> dict[str, torch.Tensor]:
    """CIFAR-100, with its 100 fine labels, as normalised float tensors on ``device``.

    Returns
    -------
    dict[str, torch.Tensor]
        ``train_x``, ``train_y``, ``test_x``, ``test_y``
    """
    mean, std = (torch.tensor(values, device=device).view(1, 3, 1, 1) for values in (CIFAR100_MEAN, CIFAR100_STD))
    data = {}
    for name in CIFAR100_MD5:
        with open(directory / name, "rb") as handle:
            batch = pickle.load(handle, encoding="bytes")
        images = torch.from_numpy(np.asarray(batch[b"data"])).to(device).view(-1, 3, 32, 32).float() / 255.0
        data[f"{name}_x"] = (images - mean) / std
        data[f"{name}_y"] = torch.from_numpy(np.asarray(batch[b"fine_labels"])).to(device)
    return data


def load_cifar10(directory: Path, device: torch.device) -> dict[str, torch.Tensor]:
    """CIFAR-10 as normalised float tensors on ``device``.

    Returns
    -------
    dict[str, torch.Tensor]
        ``train_x``, ``train_y``, ``test_x``, ``test_y``
    """

    def read(names: list[str]) -> tuple[np.ndarray, np.ndarray]:
        images, labels = [], []
        for name in names:
            with open(directory / name, "rb") as handle:
                batch = pickle.load(handle, encoding="bytes")
            images.append(batch[b"data"])
            labels.extend(batch[b"labels"])
        return np.concatenate(images), np.asarray(labels)

    mean = torch.tensor(CIFAR10_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_STD, device=device).view(1, 3, 1, 1)

    def to_tensor(images: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(images).to(device).view(-1, 3, 32, 32).float() / 255.0
        return (tensor - mean) / std

    train_images, train_labels = read([f"data_batch_{index}" for index in range(1, 6)])
    test_images, test_labels = read(["test_batch"])
    return {
        "train_x": to_tensor(train_images),
        "train_y": torch.from_numpy(train_labels).to(device),
        "test_x": to_tensor(test_images),
        "test_y": torch.from_numpy(test_labels).to(device),
    }


def augment(images: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Random crop (reflect padding 4) and horizontal flip, on the images' device.

    Returns
    -------
    torch.Tensor
        augmented batch
    """
    batch, channels, height, width = images.shape
    device = images.device
    padded = F.pad(images, (4, 4, 4, 4), mode="reflect")
    top = torch.randint(0, 9, (batch,), generator=generator, device=device)
    left = torch.randint(0, 9, (batch,), generator=generator, device=device)
    rows = (top[:, None] + torch.arange(height, device=device)[None])[:, None, :, None]
    columns = (left[:, None] + torch.arange(width, device=device)[None])[:, None, None, :]
    batch_index = torch.arange(batch, device=device)[:, None, None, None]
    channel_index = torch.arange(channels, device=device)[None, :, None, None]
    cropped = padded[batch_index, channel_index, rows, columns]
    flip = torch.rand(batch, generator=generator, device=device) < 0.5
    return torch.where(flip[:, None, None, None], cropped.flip(3), cropped)


def batches_per_epoch(data: Mapping[str, torch.Tensor], batch_size: int, limit: int | None = None) -> int:
    """The number of training batches of an epoch: the last partial batch is dropped."""
    batches = data["train_x"].shape[0] // batch_size
    return batches if limit is None else min(batches, limit)


def training_batches(
    data: dict[str, torch.Tensor],
    batch_size: int,
    generator: torch.Generator,
    limit: int | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """One epoch of shuffled, augmented training batches (last partial batch dropped).

    Yields
    ------
    tuple[torch.Tensor, torch.Tensor]
        images and labels
    """
    number = data["train_x"].shape[0]
    order = torch.randperm(number, generator=generator, device=data["train_x"].device)
    for index in range(batches_per_epoch(data, batch_size, limit)):
        selection = order[index * batch_size : (index + 1) * batch_size]
        yield augment(data["train_x"][selection], generator), data["train_y"][selection]


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def build_model(
    name: str, device: torch.device, widths: tuple[int, ...] | None = None, classes: int = CIFAR10_CLASSES
) -> nn.Module:
    """A growing ResNet-18 (hidden channels 0) or VGG-11 (growable convs at 1/32).

    ``resnet18`` uses pre-activation blocks starting at hidden width 0;
    ``resnet18post`` classical conv-BN-ReLU blocks, which need a positive hidden
    width, starting at 1/8 of the ResNet-18 widths. ``vgg11`` fails at its second growth at 118be45b (a
    statistic keeps its old size), so it is not in the grid.

    ``widths`` sets the hidden width of each block of ``resnet18``, in the order
    of the growing layers, and ``classes`` the number of outputs.

    Returns
    -------
    nn.Module
        the model, with BatchNorm after every growable layer
    """
    if name in ("resnet18", "resnet18post"):
        from gromo.containers.resnet import init_full_resnet_structure

        hidden_channels: tuple[Any, ...] = (0, 0, 0, 0) if name == "resnet18" else (8, 16, 32, 64)
        if widths is not None:
            # From block 0 of every stage, then block 1, to both blocks of each stage.
            hidden_channels = tuple(zip(widths[:4], widths[4:], strict=True))
        return init_full_resnet_structure(
            input_shape=(3, 32, 32),
            out_features=classes,
            device=device,
            small_inputs=True,
            hidden_channels=hidden_channels,
            number_of_blocks_per_stage=2,
            inplanes=64,
            nb_stages=4,
            use_preactivation=name == "resnet18",
            normalization="batch",
        )
    from gromo.containers.vgg import init_full_vgg_structure

    return init_full_vgg_structure(
        input_shape=(3, 32, 32),
        out_features=classes,
        device=device,
        normalization="batch",
        number_of_conv_per_stage=(1, 1, 2, 2, 2),
        nb_stages=5,
        dropout=0.0,
        number_of_fc_layers=1,
        fc_layer_width=512,
        reduction_factor=1 / 32,
    )


@torch.no_grad()
def copy_growing_start(
    model: nn.Module, name: str, device: torch.device, seed: int, classes: int = CIFAR10_CLASSES
) -> list[str]:
    """Start the weights that ``model``, with ``classes`` outputs, shares with the growing network of ``seed`` from
    that network's.

    Leaves the global random stream where building the growing network leaves it.

    Returns
    -------
    list[str]
        names of the tensors that this changed

    Raises
    ------
    RuntimeError
        if a weight of the growing network has no counterpart in ``model``
    """
    torch.manual_seed(seed)
    growing = build_model(name, device, None, classes)
    parameters, changed = dict(model.named_parameters()), []
    for key, start in growing.named_parameters():
        if start.numel() == 0:
            continue  # a hidden weight of a block that is still empty
        if key not in parameters or parameters[key].shape != start.shape:
            raise RuntimeError(f"--start-from-growing: no counterpart of {key}")
        if not torch.equal(parameters[key], start):
            changed.append(key)
        parameters[key].copy_(start)
    return changed


def hidden_widths_of(model: nn.Module) -> list[int]:
    """The hidden width of every block, in the order of the growing layers."""
    return [int(block.hidden_neurons) for block in model._growable_layers]


@torch.no_grad()
def build_thin_start(arguments: argparse.Namespace, device: torch.device) -> tuple[nn.Module, list[str]]:
    """The growing network of ``--start-widths``: the first channels of the network of ``--target-widths``.

    That network is built and started as with ``--start-from-growing``, so the thin one computes what it computes
    while its other channels are closed. The global random stream is left where building that network leaves it.

    Returns
    -------
    tuple[nn.Module, list[str]]
        the thin network, and the names of the tensors that ``copy_growing_start`` changed

    Raises
    ------
    RuntimeError
        if the two networks do not have the same tensors, or the thin one another width than asked for
    """
    start, target = parsed_widths(arguments.start_widths), parsed_widths(arguments.target_widths)
    whole = build_model(arguments.model, device, target)
    changed = copy_growing_start(whole, arguments.model, device, arguments.seed)
    with preserved_random_state(device):
        model = build_model(arguments.model, device, start)
    source, own = dict(whole.named_parameters()), dict(model.named_parameters())
    if source.keys() != own.keys() or hidden_widths_of(model) != list(start):
        raise RuntimeError(f"--start-widths: built {hidden_widths_of(model)}")
    for key, parameter in own.items():
        parameter.copy_(source[key][tuple(slice(size) for size in parameter.shape)])
    return model, changed


def source_run(arguments: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """The record of the finished run of ``--widths-from-index``, and what names it.

    Raises
    ------
    ValueError
        if there is no source folder, not exactly one finished run of that index in them, or it has another seed
    """
    found = []
    for directory in arguments.widths_source_dir or []:
        for path in sorted(Path(directory).glob("*.json")):
            source = json.loads(path.read_text())
            if source["config"].get("followup_index") == arguments.widths_from_index and source["status"] == "done":
                found.append((path, source))
    if len(found) != 1:
        raise ValueError(f"--widths-from-index {arguments.widths_from_index}: {len(found)} finished runs in "
                         f"{arguments.widths_source_dir}")
    path, source = found[0]
    if source["config"]["seed"] != arguments.seed:
        raise ValueError(f"--widths-from-index: {path} has seed {source['config']['seed']}")
    return source, {
        "path": str(path), "run": source["run"], "host": source["environment"]["host"],
        "gromo_sha": source["environment"]["gromo_sha"], "final_parameters": source["final_parameters"]}


def openings_of_run(arguments: argparse.Namespace, source: Mapping[str, Any]) -> dict[str, str]:
    """The start and the growth steps of a finished run as ``--open-layers``, ``--open-amounts`` and ``--open-epochs``.

    The channels of its start open before the first epoch, block by block. Then every growth step is one opening, in
    order; several may follow the same epoch.

    Raises
    ------
    ValueError
        if the run has another start than ``--start-widths`` and ``--target-widths``, or if its growth steps do not
        lead to its final widths in order, before this run's last epoch
    """
    options = ("start_widths", "target_widths")
    if [source["config"][name] for name in options] != [getattr(arguments, name) for name in options]:
        raise ValueError("--openings-from-source: the source run has another start or target")
    start = parsed_widths(arguments.start_widths)
    events = [*((block, width, 0) for block, width in enumerate(start)),
              *((event["layer_index"], event["added_neurons"], event["epoch"]) for event in source["growth"])]
    widths = [sum(amount for block, amount, _date in events if block == other) for other in range(len(start))]
    dates = [date for _block, _amount, date in events]
    if (widths != source["final_widths"] or dates != sorted(dates) or dates[-1] >= arguments.epochs
            or min(amount for _block, amount, _date in events) < 1
            or any(event["rejected"] for event in source["growth"])):
        raise ValueError("--openings-from-source: the growth steps of the source run do not lead to its final widths")
    layers, amounts, epochs = (",".join(map(str, numbers)) for numbers in zip(*events, strict=True))
    return {"open_layers": layers, "open_amounts": amounts, "open_epochs": epochs}


@torch.no_grad()
def build_copy_start(
    arguments: argparse.Namespace, device: torch.device, widths: tuple[int, ...]
) -> tuple[nn.Module, list[str]]:
    """The network of ``--openings-from-source`` at its full widths: its first channels start as the source run's.

    The channels that open later start as those of a new network of these widths, from a random stream of their own, so
    that none can repeat a first channel, which the run's seed draws in a network of other widths. The global random
    stream is left as it was.

    Returns
    -------
    tuple[nn.Module, list[str]]
        the network, and the names of the tensors that ``copy_growing_start`` changed in the source run's start

    Raises
    ------
    RuntimeError
        if the two networks do not have the same tensors
    """
    with preserved_random_state(device):
        torch.manual_seed(COPY_START_STREAM + arguments.seed)
        model = build_model(arguments.model, device, widths)
        torch.manual_seed(arguments.seed)
        thin, changed = build_thin_start(arguments, device)
    own, first = dict(model.named_parameters()), dict(thin.named_parameters())
    if own.keys() != first.keys():
        raise RuntimeError("--openings-from-source: other tensors than the source run's start")
    for key, parameter in first.items():
        own[key][tuple(slice(size) for size in parameter.shape)] = parameter
    return model, changed


def close_channels(model: nn.Module) -> list[torch.Tensor]:
    """Close every hidden channel: multiply it by a gate, 0 for now, before its block's second convolution.

    Returns
    -------
    list[torch.Tensor]
        the gates of each block, in the order of the growing layers
    """
    def gated(gate: torch.Tensor) -> Callable[[nn.Module, tuple[torch.Tensor, ...]], tuple[torch.Tensor, ...]]:
        return lambda _layer, inputs: (inputs[0] * gate, *inputs[1:])

    gates = []
    for block in model._growable_layers:
        weight = block.second_layer.weight
        gates.append(torch.zeros(1, block.hidden_neurons, 1, 1, device=weight.device, dtype=weight.dtype))
        block.second_layer.register_forward_pre_hook(gated(gates[-1]))
    return gates


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def batch_norms(model: nn.Module) -> list[nn.modules.batchnorm._BatchNorm]:
    """Every BatchNorm module of the model."""
    return [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


def install_zero_width_bn_fix(model: nn.Module) -> int:
    """Keep the pre-activation BatchNorm statistics of zero-width blocks current.

    At 118be45b a block with no hidden channel skips ``pre_activation`` in
    training (``GrowingBlock.forward``), so its BatchNorm keeps running mean 0 and
    variance 1 until the block is grown, and eval-mode growth scores the block's
    first growth on unnormalised inputs. A forward pre-hook runs
    ``pre_activation`` on the zero-width path in training mode, which updates the
    running statistics exactly as calling it in ``forward`` would; its output is
    discarded (the block outputs zeros either way).

    Returns
    -------
    int
        number of blocks given the hook
    """
    from gromo.containers.growing_block import GrowingBlock

    def refresh(block: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        if block.training and block.hidden_neurons == 0 and not block.first_layer.store_input:
            with torch.no_grad():
                block.pre_activation(inputs[0])

    blocks = [
        module for module in model.modules()
        if isinstance(module, GrowingBlock) and batch_norms(module.pre_activation)
    ]
    for block in blocks:
        block.register_forward_pre_hook(refresh)
    return len(blocks)


def float_or_none(value: Any) -> float | None:
    """``float(value)``, or None for None."""
    return None if value is None else float(value)


def channel_state(
    second_layer: nn.Module, start: int, end: int, pair_count: int | None = None
) -> dict[str, Any] | None:
    """BatchNorm gain and fan-out of channels ``[start, end)`` against the others.

    The channels are those of the BatchNorm between ``second_layer`` and its
    previous module. ``gain`` is ``|gamma|``, the channel's output scale in
    training mode; ``eval_gain`` is ``|gamma| / sqrt(running_var + eps)``, its
    scale per unit of input in eval mode; ``fan_out`` is the norm of the
    channel's outgoing weights in ``second_layer``; ``bias`` is ``beta``. Each is
    the median over the new channels and over the other channels of the norm.

    With ``pair_count`` the new channels are that many mirrored pairs, first
    halves then second halves (``--pair-install``). Their ``beta`` have opposite
    signs at install, so a median over both halves of ``bias`` or
    ``bias_over_gain`` is minus the smallest magnitude, and one half of every
    off-centre pair counts as dead; the half control's second halves have no
    fan-out. ``bias_new``, ``bias_over_gain_new``, ``dead_fraction_new`` and
    ``fan_out_new`` are then None, replaced by medians over the pairs of the
    halves' mean ``|beta|`` and ``|beta| / |gamma|``, by the shares of pairs with
    exactly one dead half and with two, and by each half's own median fan-out
    (``pair_fan_out``, first then second). The ``other`` medians still mix the
    halves of earlier pairs.

    Returns
    -------
    dict[str, Any] | None
        medians, or None when there is no affine norm or the shapes disagree
    """
    norm = second_layer.previous_module._leading_growing_batch_norm()
    if norm is None or norm.weight is None:
        return None
    width = int(norm.weight.shape[0])
    weight = second_layer.weight.detach()
    if weight.shape[1] != width or not 0 <= start < end <= width:
        return None
    with torch.no_grad():
        gain = norm.weight.detach().double().abs()
        quantities: dict[str, torch.Tensor] = {
            "gain": gain,
            "fan_out": weight.transpose(0, 1).reshape(width, -1).double().norm(dim=1),
        }
        if norm.running_var is not None:
            quantities["eval_gain"] = gain / torch.sqrt(norm.running_var.detach().double() + norm.eps)
        if norm.bias is not None:
            quantities["bias"] = norm.bias.detach().double()
        ratio = None
        if norm.bias is not None:
            # beta / |gamma| per channel: below -3 the ReLU after the norm almost
            # never fires (the normalised input is rarely above 3).
            ratio = norm.bias.detach().double() / gain
            quantities["bias_over_gain"] = ratio
        new = torch.zeros(width, dtype=torch.bool, device=gain.device)
        new[start:end] = True
        state: dict[str, Any] = {"width": width, "start": start, "end": end}
        for key, values in quantities.items():
            state[f"{key}_new"] = values[new].median().item()
            state[f"{key}_other"] = values[~new].median().item() if (~new).any() else None
        if ratio is not None:
            dead = ratio < -3
            state["dead_fraction_new"] = dead[new].double().mean().item()
            state["dead_fraction_other"] = dead[~new].double().mean().item() if (~new).any() else None
        if pair_count is not None and ratio is not None:
            halves = (slice(start, start + pair_count), slice(start + pair_count, end))
            bias = quantities["bias"].abs()
            dead_halves = sum(dead[half].long() for half in halves)
            state.update(
                bias_new=None, bias_over_gain_new=None, dead_fraction_new=None, fan_out_new=None,
                pairs=pair_count,
                pair_fan_out=[quantities["fan_out"][half].median().item() for half in halves],
                pair_abs_bias=((bias[halves[0]] + bias[halves[1]]) / 2).median().item(),
                pair_abs_bias_over_gain=((ratio[halves[0]].abs() + ratio[halves[1]].abs()) / 2).median().item(),
                pair_one_half_dead_fraction=(dead_halves == 1).double().mean().item(),
                pair_both_halves_dead_fraction=(dead_halves == 2).double().mean().item(),
            )
    return state


@contextlib.contextmanager
def growth_mode(model: nn.Module, mode: str) -> Iterator[None]:
    """Mode of the growth computations.

    ``eval``: the whole model in eval mode (running statistics). ``train``: the
    model in eval mode except the BatchNorms, which use batch statistics; their
    buffers are restored on exit, so no running statistic changes. Never wrap a
    structural change (``apply_change``) in it.

    Yields
    ------
    None
    """
    was_training = model.training
    model.eval()
    saved: list[tuple[nn.Module, dict[str, torch.Tensor]]] = []
    if mode == "train":
        for norm in batch_norms(model):
            saved.append(
                (norm, {k: v.detach().clone() for k, v in norm._buffers.items() if v is not None})
            )
            norm.train()
    try:
        yield
    finally:
        with torch.no_grad():
            for norm, buffers in saved:
                for key, value in buffers.items():
                    norm._buffers[key].copy_(value)
        model.train(was_training)


@torch.no_grad()
def mean_loss(
    model: nn.Module,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    extended: bool,
) -> float:
    """Mean cross-entropy over fixed batches, in the current mode.

    Returns
    -------
    float
        mean loss (NaN if it is not finite)
    """
    total, count = 0.0, 0
    for inputs, labels in batches:
        outputs = model.extended_forward(inputs) if extended else model(inputs)
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        total += F.cross_entropy(outputs, labels, reduction="sum").item()
        count += labels.shape[0]
    value = total / count
    return value if math.isfinite(value) else float("nan")


@torch.no_grad()
def evaluate(
    model: nn.Module, data: dict[str, torch.Tensor], limit: int | None, batch_size: int = 1000
) -> tuple[float, float]:
    """Test loss and accuracy in eval mode.

    Returns
    -------
    tuple[float, float]
        mean loss, accuracy
    """
    model.eval()
    total, correct, count = 0.0, 0, 0
    number = data["test_x"].shape[0]
    batches = math.ceil(number / batch_size)
    if limit is not None:
        batches = min(batches, limit)
    for index in range(batches):
        inputs = data["test_x"][index * batch_size : (index + 1) * batch_size]
        labels = data["test_y"][index * batch_size : (index + 1) * batch_size]
        outputs = model(inputs)
        total += F.cross_entropy(outputs, labels, reduction="sum").item()
        correct += (outputs.argmax(1) == labels).sum().item()
        count += labels.shape[0]
    return total / count, correct / count


@torch.no_grad()
def save_test_outputs(model: nn.Module, data: dict[str, torch.Tensor], batch_size: int, path: Path) -> None:
    """Write the network's outputs on the test images, in eval mode and in the images' order, to ``path`` (.npy)."""
    model.eval()
    outputs = torch.cat([model(inputs).cpu() for inputs in data["test_x"].split(batch_size)])
    temporary = path.with_suffix(".tmp")
    with open(temporary, "wb") as handle:
        np.save(handle, outputs.numpy())
    temporary.replace(path)


# ---------------------------------------------------------------------------
# Growth
# ---------------------------------------------------------------------------


def growth_target(layer: nn.Module) -> tuple[nn.Module, nn.Module]:
    """The module whose output grows and the module whose input grows.

    Returns
    -------
    tuple[nn.Module, nn.Module]
        (previous module holding ``extended_output_layer``, second layer)
    """
    second_layer = getattr(layer, "second_layer", layer)
    return second_layer.previous_module, second_layer


def new_channel_survival(
    model: nn.Module,
    previous_module: nn.Module,
    inputs: torch.Tensor,
    added: int,
    amplitude: float,
    row_scale: float,
    mode: str,
) -> dict[str, float | None]:
    """How much of the amplitude survives the grown norm on held-out inputs.

    With ``z_in`` the new channels entering the norm and ``z = z_in / row_scale``
    the unit-scale pre-activation, the survival is ``std(norm output) / (s std(z))``
    per channel: 1 when the norm passes ``s z`` through (identity init), about
    ``1 / (s std(z))`` when it standardises the new channels (baseline).

    Returns
    -------
    dict[str, float | None]
        median, min and max survival over the new channels (None when s = 0 or
        there is no norm)
    """
    norm = previous_module._leading_growing_batch_norm()
    empty = {"median": None, "min": None, "max": None}
    if norm is None or added == 0 or amplitude == 0.0:
        return empty
    captured: dict[str, torch.Tensor] = {}

    def hook(_module: nn.Module, hook_inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        captured["in"] = hook_inputs[0][:, -added:].detach()
        captured["out"] = output[:, -added:].detach()

    handle = norm.register_forward_hook(hook)
    try:
        with growth_mode(model, mode), torch.no_grad():
            model(inputs)
    finally:
        handle.remove()

    def per_channel_std(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.transpose(0, 1).reshape(added, -1).double().std(dim=1)

    unit_std = per_channel_std(captured["in"]) / row_scale
    ratio = per_channel_std(captured["out"]) / (amplitude * unit_std)
    ratio = ratio[torch.isfinite(ratio)]
    if ratio.numel() == 0:
        return empty
    return {
        "median": ratio.median().item(),
        "min": ratio.min().item(),
        "max": ratio.max().item(),
    }


def apply_identity_gain_floor(
    previous_module: nn.Module,
    second_layer: nn.Module,
    start: int,
    end: int,
    floor: float,
) -> dict[str, Any]:
    """Raise the BatchNorm gain of channels ``[start, end)`` to at least ``floor``.

    For a channel whose gain ``|gamma|`` is below the floor, ``gamma`` and
    ``beta`` are multiplied by ``r = floor / |gamma|`` and the channel's outgoing
    weights in ``second_layer`` are divided by ``r``. The norm's output for that
    channel is then ``r`` times what it was, in training and in eval mode (the
    running statistics are unchanged); what follows the norm (ReLU, then
    dropout in gromo's ResNet blocks) commutes with a positive factor, and the
    fan-out undoes it. So the network computes the same
    function, and only how its scale is split between the gain and the fan-out
    changes.

    Returns
    -------
    dict[str, Any]
        the floor, how many channels were raised, and the median, minimum and
        maximum factor ``r`` (1 for channels left alone)

    Raises
    ------
    ValueError
        if the norm is followed by anything but ReLU and dropout, has no affine parameters, a
        gain is zero, or the shapes disagree
    """
    function = previous_module.post_layer_function
    norm = previous_module._leading_growing_batch_norm()
    if norm is None or norm.weight is None or norm.bias is None:
        raise ValueError("gain floor: no affine BatchNorm on the grown layer's output")
    following = list(function)[1:] if isinstance(function, nn.Sequential) else []
    homogeneous = (nn.ReLU, nn.Identity, nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)
    if not all(isinstance(module, homogeneous) for module in following):
        raise ValueError(f"gain floor: the norm is followed by {following}, not by ReLU and dropout")
    weight = second_layer.weight
    if weight.shape[1] != norm.weight.shape[0] or not 0 <= start < end <= norm.weight.shape[0]:
        raise ValueError("gain floor: fan-out and norm widths disagree")
    with torch.no_grad():
        gain = norm.weight[start:end].abs()
        if not bool((gain > 0).all()):
            raise ValueError("gain floor: a new channel has zero gain")
        factor = torch.clamp(floor / gain, min=1.0)
        norm.weight[start:end] *= factor
        norm.bias[start:end] *= factor
        weight[:, start:end] /= factor.view(1, -1, *([1] * (weight.dim() - 2)))
    return {
        "floor": floor,
        "raised": int((factor > 1).sum().item()),
        "factor_median": factor.median().item(),
        "factor_min": factor.min().item(),
        "factor_max": factor.max().item(),
    }


def _snapshot_tensors(modules: list[nn.Module | None]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Every parameter and buffer of ``modules`` (once each) with a clone of its value."""
    snapshot: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for module in modules:
        if module is None:
            continue
        for tensor in itertools.chain(module.parameters(), module.buffers()):
            if id(tensor) not in snapshot:
                snapshot[id(tensor)] = (tensor, tensor.detach().clone())
    return list(snapshot.values())


def _update_scalars(second_layer: nn.Module) -> dict[str, Any]:
    """Clones of the update quantities of ``second_layer`` that are not module tensors.

    ``normalize_optimal_updates`` scales ``parameter_update_decrease`` and
    ``eigenvalues_extension`` in place.
    """
    saved: dict[str, Any] = {}
    for key in ("parameter_update_decrease", "eigenvalues_extension"):
        value = getattr(second_layer, key, None)
        saved[key] = value.detach().clone() if torch.is_tensor(value) else value
    return saved


def _restore_update_scalars(second_layer: nn.Module, saved: dict[str, Any]) -> None:
    """Undo ``_update_scalars``'s quantities in place (the tensors keep their identity)."""
    for key, value in saved.items():
        current = getattr(second_layer, key, None)
        if torch.is_tensor(current) and torch.is_tensor(value):
            with torch.no_grad():
                current.copy_(value)
        else:
            setattr(second_layer, key, value)


def _norm_ratio(after: torch.Tensor, before: torch.Tensor) -> float:
    """``||after|| / ||before||`` in double precision (contiguous, so the memory layout cannot change its rounding)."""
    return (after.detach().contiguous().double().norm() / before.contiguous().double().norm()).item()


@torch.no_grad()
def normalize_candidate(layer: nn.Module, arguments: argparse.Namespace) -> dict[str, float | None]:
    """Normalise a candidate's update with ``--candidate-normalization``.

    Legacy normalisation multiplies the new input rows by ``target /
    std(extended_input_layer)``. For mirrored pairs that kernel has twice the
    columns, so an empty block's target, ``1 / sqrt(fan-in)``, and the standard
    deviation would differ from those of the ``k`` single neurons (about 0.70x at
    width 0). The factor is therefore computed on the pairs' first ``k`` columns,
    TINY's own proposal: a pair's rows get exactly a single neuron's scale, and an
    amplitude means the same for both at equal ``k``. It does not at different
    ``k``: the factor depends on the directions that are kept.

    Returns
    -------
    dict[str, float | None]
        with ``--pair-records``, the factors applied to the new rows (``new``)
        and to the update of the existing weights (``delta``, None without one);
        empty otherwise
    """
    previous_module, second_layer = growth_target(layer)
    extension, omega_layer = previous_module.extended_output_layer, second_layer.extended_input_layer
    delta_layer = getattr(second_layer, "optimal_delta_layer", None)
    pair_count = getattr(omega_layer, "pair_count", None)
    if arguments.pair_records:
        # The first half of the pairs' rows, so the factor is the single neurons' bit for bit.
        rows = extension.weight.detach()[:pair_count].clone()
        delta = None if delta_layer is None else delta_layer.weight.detach().clone()
    if pair_count is not None:
        second_layer.extended_input_layer = second_layer.layer_of_tensor(
            omega_layer.weight.detach()[:, :pair_count].clone()
        )
    try:
        layer.normalize_optimal_updates(normalization_type=arguments.candidate_normalization)
    finally:
        if pair_count is not None:
            second_layer.extended_input_layer = omega_layer
    if not arguments.pair_records:
        return {}
    return {"new": _norm_ratio(extension.weight[:pair_count], rows),
            "delta": None if delta is None else _norm_ratio(delta_layer.weight, delta)}


@contextlib.contextmanager
def candidate_alone(
    model: nn.Module, arguments: argparse.Namespace, index: int
) -> Iterator[tuple[nn.Module, int, dict[str, float | None]]]:
    """Growing layer ``index`` as if it were chosen: normalised, every other layer's update off.

    Every scaling factor is 0 on entry (the caller sets the layer's own), and on
    exit everything the normalisation changed is restored and checked.

    Yields
    ------
    tuple[nn.Module, int, dict[str, float | None]]
        the layer, its number of new channels, and ``normalize_candidate``'s factors

    Raises
    ------
    RuntimeError
        if a restored tensor or the first-order improvement differs from its
        value on entry
    """
    layer = model._growing_layers[index]
    previous_module, second_layer = growth_target(layer)
    improvement = float(layer.first_order_improvement)
    saved_tensors = _snapshot_tensors([
        layer, previous_module, second_layer,
        getattr(second_layer, "optimal_delta_layer", None),
        getattr(second_layer, "extended_input_layer", None),
        getattr(previous_module, "extended_output_layer", None),
    ])
    saved_scalars = _update_scalars(second_layer)
    extension = previous_module.extended_output_layer
    added = 0 if extension is None else int(extension.weight.shape[0])
    factors: dict[str, float | None] = {}
    if arguments.candidate_normalization != "none" and added > 0:
        factors = normalize_candidate(layer, arguments)
    model.set_scaling_factor(0.0)
    try:
        yield layer, added, factors
    finally:
        with torch.no_grad():
            model.set_scaling_factor(0.0)
            for tensor, value in saved_tensors:
                tensor.copy_(value)
            _restore_update_scalars(second_layer, saved_scalars)
    if float(layer.first_order_improvement) != improvement:
        raise RuntimeError(f"line search of layer {index}: first-order improvement changed")
    for tensor, value in saved_tensors:
        if not torch.equal(tensor, value):
            raise RuntimeError(f"line search of layer {index}: a tensor was not restored")


@torch.no_grad()
def line_search_all_candidates(
    model: nn.Module,
    arguments: argparse.Namespace,
    scoring_batches: list[tuple[torch.Tensor, torch.Tensor]],
    amplitudes: tuple[float, ...],
    held_out_batches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> dict[str, Any]:
    """Line search of every candidate layer, each alone, before selection.

    Selection deletes every other layer's update, so the realised loss drop of
    a layer TINY did not choose is otherwise never seen. For each growing
    layer in turn: its update is normalised as the chosen one would be (on the
    layer's own tensors, restored afterwards: the normalisation is not
    idempotent), its scaling factor runs over ``amplitudes`` while every other
    layer's is 0 (an extended forward runs every layer's extension, and a
    factor of 0 removes it exactly), and the loss is recorded in the scoring
    mode; then the train-mode and eval-mode losses at that layer's best
    amplitude. Everything the search changes is restored and checked, so the
    rest of the growth event is unchanged; scaling factors are left at 0,
    which the chosen layer's own line search overwrites.

    The extended forward is what the install gives, except in one case: the
    baseline's extended forward passes the new channels around the BatchNorm,
    while its install batch-normalises them with gain 1 and bias 0, which
    differs in train mode. V1's extended forward normalises them exactly as
    that install does, so ``loss_best_train_installed`` is measured under V1
    for the baseline (and equals ``loss_best_train`` for V1 and V3; V2 has no
    faithful extended forward in train mode and gets None).

    With ``held_out_batches`` (``--held-out-search``), the same quantities that
    ``choose_by_drop`` uses are measured again on those batches, at each
    candidate's best amplitude (chosen on the scoring batches): the losses
    before growth in both modes, the eval-mode loss and the installed train-mode
    loss (``held_out_*`` keys).

    With ``--pair-records`` the record also holds, per layer, the directions its
    new channels come from (``neurons``: half of ``added_neurons`` for pairs) and
    the normalisation factors (``normalization_factors``).

    Returns
    -------
    dict[str, Any]
        per layer (in ``_growing_layers`` order, named in ``layer_names``):
        curve, best amplitude, added neurons, losses at the best amplitude in
        both modes and the installed train-mode loss there; the losses before
        growth in both modes

    Raises
    ------
    RuntimeError
        if a restored tensor or the first-order improvement differs from its
        value before the search
    """
    from gromo.modules.growing_normalisation import BN_GROWTH_ENVIRONMENT_VARIABLE, bn_growth_variant

    started = time.time()
    mode = arguments.scoring
    variant = bn_growth_variant()
    record: dict[str, Any] = {
        "mode": mode, "amplitudes": list(amplitudes), "variant": variant,
        "layer_names": [
            str(getattr(growth_target(layer)[1], "name", type(layer).__name__))
            for layer in model._growing_layers
        ],
    }
    for evaluation_mode in ("eval", "train"):
        with growth_mode(model, evaluation_mode):
            record[f"loss_before_{evaluation_mode}"] = mean_loss(model, scoring_batches, extended=False)
    held_out_best_eval: list[float] = []
    held_out_installed_train: list[float | None] = []
    if held_out_batches is not None:
        for evaluation_mode in ("eval", "train"):
            with growth_mode(model, evaluation_mode):
                record[f"held_out_loss_before_{evaluation_mode}"] = mean_loss(
                    model, held_out_batches, extended=False
                )
    curves, best, added_neurons, best_losses = [], [], [], {"eval": [], "train": []}
    installed_train: list[float | None] = []
    all_factors: list[dict[str, float | None]] = []
    for index in range(len(model._growing_layers)):
        with candidate_alone(model, arguments, index) as (layer, added, factors):
            curve = []
            with growth_mode(model, mode):
                for amplitude in amplitudes:
                    layer.set_scaling_factor(amplitude)
                    curve.append(mean_loss(model, scoring_batches, extended=True))
            finite = [(loss, amplitude) for loss, amplitude in zip(curve, amplitudes) if math.isfinite(loss)]
            best_amplitude = min(finite)[1] if finite else 0.0
            layer.set_scaling_factor(best_amplitude)
            for evaluation_mode in ("eval", "train"):
                with growth_mode(model, evaluation_mode):
                    best_losses[evaluation_mode].append(mean_loss(model, scoring_batches, extended=True))
            if variant == "baseline":
                os.environ[BN_GROWTH_ENVIRONMENT_VARIABLE] = "V1"
                try:
                    with growth_mode(model, "train"):
                        installed_train.append(mean_loss(model, scoring_batches, extended=True))
                finally:
                    os.environ[BN_GROWTH_ENVIRONMENT_VARIABLE] = variant
            elif variant in ("V1", "V3"):
                installed_train.append(best_losses["train"][-1])
            else:
                installed_train.append(None)
            if held_out_batches is not None:
                with growth_mode(model, "eval"):
                    held_out_best_eval.append(mean_loss(model, held_out_batches, extended=True))
                held_out_installed_train.append(installed_train_loss(model, held_out_batches, variant))
        curves.append(curve)
        best.append(best_amplitude)
        added_neurons.append(added)
        all_factors.append(factors)
    record.update(
        curves=curves, best_amplitude=best, added_neurons=added_neurons,
        loss_best_eval=best_losses["eval"], loss_best_train=best_losses["train"],
        loss_best_train_installed=installed_train, seconds=time.time() - started,
    )
    if held_out_batches is not None:
        record.update(
            held_out_images=sum(int(labels.shape[0]) for _inputs, labels in held_out_batches),
            held_out_loss_best_eval=held_out_best_eval,
            held_out_loss_best_train_installed=held_out_installed_train,
        )
    if arguments.pair_records:
        record.update(neurons=[new_neuron_count(layer) for layer in model._growing_layers],
                      normalization_factors=all_factors)
    return record


def installed_train_loss(
    model: nn.Module, batches: list[tuple[torch.Tensor, torch.Tensor]], variant: str
) -> float | None:
    """Train-mode loss of the install at the current scaling factors.

    The baseline's extended forward passes the new channels around the
    BatchNorm, which its install does not, so its installed loss is measured
    under V1, whose extended forward normalises them as that install does (as
    in ``line_search_all_candidates``). V1 and V3 install what their extended
    forward computes. V2 has no faithful extended forward in train mode.

    Returns
    -------
    float | None
        mean train-mode loss, or None for V2
    """
    from gromo.modules.growing_normalisation import BN_GROWTH_ENVIRONMENT_VARIABLE

    if variant == "baseline":
        os.environ[BN_GROWTH_ENVIRONMENT_VARIABLE] = "V1"
        try:
            with growth_mode(model, "train"):
                return mean_loss(model, batches, extended=True)
        finally:
            os.environ[BN_GROWTH_ENVIRONMENT_VARIABLE] = variant
    if variant in ("V1", "V3"):
        with growth_mode(model, "train"):
            return mean_loss(model, batches, extended=True)
    return None


def choose_by_drop(search: dict[str, Any], select_by: str) -> tuple[int | None, dict[str, Any]]:
    """Layer whose growth lowers the loss the most, from the all-candidate search.

    A candidate's drop is its loss before growth minus its loss at its best
    amplitude, on the scoring batches: in eval mode (``drop-eval``) or, for the
    install in train mode (``drop-train``), ``loss_best_train_installed``. Only
    candidates with a best amplitude above 0 are eligible (one at 0 would be
    rejected). The largest drop wins, even if negative; ties go to the lowest
    index, as in TINY's own argmax.

    Returns
    -------
    tuple[int | None, dict[str, Any]]
        the chosen index (None if no candidate is eligible: TINY's choice is
        then kept, and rejected), and the selection record
    """
    mode = "train" if select_by == "drop-train" else "eval"
    after = search["loss_best_train_installed"] if mode == "train" else search["loss_best_eval"]
    before = search[f"loss_before_{mode}"]
    drops = [
        None if loss is None or not math.isfinite(loss) else before - loss for loss in after
    ]
    eligible = [
        index for index, (amplitude, drop) in enumerate(zip(search["best_amplitude"], drops))
        if amplitude > 0 and drop is not None
    ]
    selection: dict[str, Any] = {"mode": mode, "drops": drops, "eligible": eligible}
    if not eligible:
        selection["selected_by"] = "score-fallback"
        return None, selection
    chosen = max(eligible, key=lambda index: (drops[index], -index))
    selection["selected_by"] = select_by
    return chosen, selection


def capped_scores(model: nn.Module, cap: int, threshold: float | None = None) -> torch.Tensor:
    """TINY's score of every growing layer with at most ``cap`` new directions.

    gromo keeps the largest singular values up to the installed cap, so the score
    with a smaller cap is its own ``first_order_improvement`` read with the first
    ``cap`` values: what the same statistics would give with
    ``--max-added-neurons cap``. The existing-weight part does not depend on the
    cap. Nothing is changed on exit.

    With ``threshold``, the scores are those that ``--statistical-threshold
    threshold`` would also give, whatever the proposals' own threshold and cap:
    they are read from all the singular values (which ``collect_spectra`` keeps),
    of which gromo leaves out those below the threshold, but never the largest.

    Raises
    ------
    RuntimeError
        if a layer's singular values are not in decreasing order
    """
    scores = []
    for index, layer in enumerate(model._growing_layers):
        second_layer = growth_target(layer)[1]
        singular_values = second_layer.eigenvalues_extension
        if singular_values is None:
            scores.append(layer.first_order_improvement)
            continue
        kept = singular_values
        if threshold is not None:
            kept = second_layer.growth_spectra["extension"]["singular_values"]
            kept = kept[kept >= min(threshold, kept.max())]
        if bool((kept[1:] > kept[:-1]).any()):
            raise RuntimeError(f"selection cap: the singular values of layer {index} are not sorted")
        second_layer.eigenvalues_extension = kept[:cap]
        try:
            scores.append(layer.first_order_improvement)
        finally:
            second_layer.eigenvalues_extension = singular_values
    return torch.stack(scores)


def collect_growth_statistics(model: nn.Module, batches: Iterable[tuple[torch.Tensor, torch.Tensor]]) -> None:
    """Accumulate the growth statistics of every growing layer over some batches, in the model's current mode."""
    model.init_computation()
    for inputs, labels in batches:
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(inputs), labels, reduction="sum")
        loss.backward()
        model.update_computation()


def equal_cost_choice(model: nn.Module, rule: str, amounts: tuple[int, ...]) -> dict[str, Any]:
    """Every growing layer's score with its own number of new neurons, and the layer that ``rule`` grows.

    ``amounts`` holds the neurons that the same parameters buy in each layer; the proposals must hold at least as
    many. gromo keeps the largest singular values, so a layer's score with fewer neurons is its own score read with
    the first ones, as in ``capped_scores``. Nothing is changed on exit.

    Returns
    -------
    dict[str, Any]
        ``neurons``, the part of the score of the new neurons, and ``score``, the whole one, by layer; ``choices``,
        the best layer by each; ``index``, the layer that ``rule`` grows; and all ``singular_values`` of every layer

    Raises
    ------
    RuntimeError
        if a layer has fewer directions than asked for, unsorted singular values, or a score that is not finite
    """
    neurons, whole, spectra = [], [], []
    for index, (layer, amount) in enumerate(zip(model._growing_layers, amounts, strict=True)):
        second_layer = growth_target(layer)[1]
        proposed = second_layer.eigenvalues_extension
        if proposed is None or len(proposed) < amount:
            raise RuntimeError(f"equal cost: {0 if proposed is None else len(proposed)} neurons proposed for layer "
                               f"{index}, {amount} asked for")
        if bool((proposed[1:] > proposed[:-1]).any()):
            raise RuntimeError(f"equal cost: the singular values of layer {index} are not sorted")
        second_layer.eigenvalues_extension = proposed[:amount]
        try:
            neurons.append(float(second_layer.new_neurons_fo_improvement))
            whole.append(float(layer.first_order_improvement))
        finally:
            second_layer.eigenvalues_extension = proposed
        spectra.append(_compact(second_layer.growth_spectra["extension"]["singular_values"]))
    if not all(map(math.isfinite, (*neurons, *whole))):
        raise RuntimeError(f"equal cost: scores {neurons} and {whole}")
    choices = {name: max(range(len(scores)), key=scores.__getitem__)
               for name, scores in (("neurons", neurons), ("score", whole))}
    return {"rule": rule, "amounts": list(amounts), "neurons": neurons, "score": whole, "choices": choices,
            "index": choices[{"neurons-equal-cost": "neurons"}[rule]], "singular_values": spectra}


def sign_flips(fractions: torch.Tensor, rule: str) -> torch.Tensor:
    """Indices of the new neurons that ``rule`` flips, from their active fractions under the SVD's signs.

    Returns
    -------
    torch.Tensor
        sorted indices (int64)

    Raises
    ------
    ValueError
        if ``rule`` is not one of ``SIGN_RULES``
    """
    if rule == "majority-active":
        flip = fractions < 0.5
    elif rule == "minority-active":
        flip = fractions > 0.5
    elif rule == "svd":
        flip = torch.zeros_like(fractions, dtype=torch.bool)
    else:
        raise ValueError(f"unknown sign rule {rule!r}; expected one of {SIGN_RULES}")
    return flip.nonzero().flatten()


@torch.no_grad()
def negate_new_neurons(extension: nn.Module, omega_layer: nn.Module, indices: torch.Tensor) -> None:
    """Flip new neurons: negate their rows of ``extension`` (weight and bias) and columns of ``omega_layer``.

    Negation is exact in floating point, so flipping the same neurons twice
    restores the tensors bit for bit.
    """
    if indices.numel() == 0:
        return
    rows = indices.to(extension.weight.device)
    extension.weight[rows] = -extension.weight[rows]
    if extension.bias is not None:
        extension.bias[rows] = -extension.bias[rows]
    columns = indices.to(omega_layer.weight.device)
    omega_layer.weight[:, columns] = -omega_layer.weight[:, columns]


def _sign_targets(model: nn.Module) -> list[tuple[nn.Module, nn.Module] | None]:
    """Per growing layer: (``extended_output_layer``, layer holding ``extended_input_layer``), or None.

    Raises
    ------
    RuntimeError
        if a layer has new neurons but no matching ``extended_input_layer``
    """
    targets: list[tuple[nn.Module, nn.Module] | None] = []
    for index, layer in enumerate(model._growing_layers):
        previous_module, second_layer = growth_target(layer)
        extension = previous_module.extended_output_layer
        if extension is None or int(extension.weight.shape[0]) == 0:
            targets.append(None)
            continue
        omega_layer = getattr(second_layer, "extended_input_layer", None)
        added = int(extension.weight.shape[0])
        if omega_layer is None or int(omega_layer.weight.shape[1]) != added:
            raise RuntimeError(f"sign rule: layer {index} has no extended input layer of width {added}")
        targets.append((extension, omega_layer))
    return targets


@torch.no_grad()
def orient_new_neurons(
    model: nn.Module,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    mode: str,
    rule: str,
) -> dict[str, Any]:
    """Measure, and per ``rule`` choose, the sign of every candidate's new neurons.

    The SVD that builds a candidate fixes each new neuron's pair
    ``(alpha_i, omega_i)`` only up to a joint sign: ``(-alpha_i, -omega_i)`` has
    the same first-order improvement, which is all TINY's score sees. The ReLU
    after the new channel tells them apart: ``relu(z) - relu(-z) = z``, so the two
    signs split the neuron's linear gain between them. At one CIFAR-10 growth
    event, the SVD's sign of the top neuron got under 1% of it in 4 of 7 blocks.

    The unit-scale pre-activation ``z_i`` of each new channel (the output of
    ``extended_output_layer``, before the amplitude and the norm) is measured on
    ``batches`` in ``mode``. The measurement is an extended forward with every
    scaling factor at 0, which equals the plain forward (as in
    ``line_search_all_candidates``). The active fraction of a neuron is the
    share of positions (samples times spatial positions) where ``z_i > 0``; the
    centred fraction is the share where ``z_i`` exceeds its mean over the batch's
    positions. The rule then flips neuron ``i`` (``negate_new_neurons``):

    * ``svd``: never (measurement only);
    * ``majority-active``: when its active fraction is below 1/2, so that the
      channel passes the ReLU on at least half of the positions (a tie keeps the
      SVD's sign);
    * ``minority-active``: when its active fraction is above 1/2 (a control).

    "Active" follows the scored extended forward. In eval mode the ReLU after the
    new channel receives ``s z_i`` exactly, for the baseline, V2 and V3, and for
    the baseline in train mode too; for V3 in train mode, approximately (batch
    moments instead of the reference ones). After the install the baseline's
    norm (gain 1, bias 0) batch-normalises the new channel in training, so the
    ReLU there sees ``z_i`` minus its batch mean: the centred fraction, not the
    active fraction, is that channel's activity in training, and a flip turns it
    into one minus itself. Identity-init installs (V3, with or without a gain
    floor) keep the active fraction.

    Flips leave the first-order improvement unchanged, and
    ``_current_extension_moments`` recomputes the channel means from the flipped
    rows. Legacy normalisation is not exactly sign-invariant: it divides by the
    standard deviation of all of ``extended_input_layer``'s entries, which a flip
    of some (not all) of a layer's neurons changes slightly. Scaling factors are
    left at 0: the line searches set them before use.

    Returns
    -------
    dict[str, Any]
        the rule, the mode, and per growing layer (in ``_growing_layers``
        order) the positions measured, the active and centred fractions under
        the SVD's signs, the flipped neurons and the singular values (None for a
        layer without new neurons)

    Raises
    ------
    ValueError
        if ``rule`` is not one of ``SIGN_RULES``
    RuntimeError
        if an extension is not run exactly once per batch, or a layer has no
        matching ``extended_input_layer``
    """
    if rule not in SIGN_RULES:
        raise ValueError(f"unknown sign rule {rule!r}; expected one of {SIGN_RULES}")
    started = time.time()
    targets = _sign_targets(model)

    def zeros(target: tuple[nn.Module, nn.Module] | None) -> torch.Tensor | None:
        if target is None:
            return None
        weight = target[0].weight
        return torch.zeros(weight.shape[0], dtype=torch.float64, device=weight.device)

    counts = [zeros(target) for target in targets]
    centred = [zeros(target) for target in targets]
    positions = [0] * len(targets)
    calls = [0] * len(targets)

    def counter(index: int):
        def hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
            values = output.detach().transpose(0, 1).reshape(output.shape[1], -1)
            counts[index] += (values > 0).sum(dim=1).to(torch.float64)
            centred[index] += (values > values.mean(dim=1, keepdim=True)).sum(dim=1).to(torch.float64)
            positions[index] += int(values.shape[1])
            calls[index] += 1
        return hook

    handles = []
    model.set_scaling_factor(0.0)
    try:
        for index, target in enumerate(targets):
            if target is not None:
                handles.append(target[0].register_forward_hook(counter(index)))
        with growth_mode(model, mode):
            for inputs, _labels in batches:
                model.extended_forward(inputs)
    finally:
        for handle in handles:
            handle.remove()

    layers: list[dict[str, Any] | None] = []
    for index, target in enumerate(targets):
        if target is None:
            layers.append(None)
            continue
        extension, omega_layer = target
        added = int(extension.weight.shape[0])
        if calls[index] != len(batches):
            raise RuntimeError(
                f"sign rule: the extension of layer {index} ran {calls[index]} times "
                f"over {len(batches)} batches"
            )
        fraction = counts[index] / positions[index]
        flipped = sign_flips(fraction, rule)
        negate_new_neurons(extension, omega_layer, flipped)
        second_layer = growth_target(model._growing_layers[index])[1]
        singular_values = getattr(second_layer, "eigenvalues_extension", None)
        if singular_values is not None and int(singular_values.numel()) == added:
            singular_values = singular_values.detach().double().flatten().tolist()
        else:
            singular_values = None
        layers.append({
            "added": added,
            "positions": positions[index],
            "active_fraction_svd": fraction.tolist(),
            "centred_fraction_svd": (centred[index] / positions[index]).tolist(),
            "flipped": flipped.tolist(),
            "singular_values": singular_values,
        })
    return {"rule": rule, "mode": mode, "layers": layers, "seconds": time.time() - started}


@torch.no_grad()
def sign_pattern_searches(
    model: nn.Module,
    arguments: argparse.Namespace,
    scoring_batches: list[tuple[torch.Tensor, torch.Tensor]],
    amplitudes: tuple[float, ...],
    sign_record: dict[str, Any],
) -> dict[str, Any]:
    """The all-candidate search under each sign rule other than the run's (logging only).

    For each other rule, every candidate's new neurons are switched from the
    run's signs to that rule's (the neurons in the symmetric difference of the
    two flip sets are negated), ``line_search_all_candidates`` runs, and the
    same neurons are negated back, which restores the tensors bit for bit. So at
    every event the three sign patterns are compared on the same network, the
    same proposals and the same scoring batches as the run's own search.

    Returns
    -------
    dict[str, Any]
        rule -> that rule's search record (``line_search_all_candidates``'s format)

    Raises
    ------
    RuntimeError
        if a tensor differs from its value before the searches
    """
    targets = _sign_targets(model)
    layers = sign_record["layers"]
    if len(layers) != len(targets) or any((layer is None) != (target is None)
                                          for layer, target in zip(layers, targets)):
        raise RuntimeError("sign searches: the sign record does not match the candidates")
    saved = _snapshot_tensors([module for target in targets if target is not None for module in target])
    searches: dict[str, Any] = {}
    for rule in SIGN_RULES:
        if rule == sign_record["rule"]:
            continue
        toggles = []
        for layer, target in zip(layers, targets):
            if target is None:
                toggles.append(None)
                continue
            fractions = torch.tensor(layer["active_fraction_svd"], dtype=torch.float64)
            wanted = set(sign_flips(fractions, rule).tolist())
            toggle = torch.tensor(sorted(wanted.symmetric_difference(layer["flipped"])), dtype=torch.int64)
            negate_new_neurons(*target, toggle)
            toggles.append(toggle)
        try:
            searches[rule] = line_search_all_candidates(model, arguments, scoring_batches, amplitudes)
        finally:
            for toggle, target in zip(toggles, targets):
                if target is not None:
                    negate_new_neurons(*target, toggle)
    for tensor, value in saved:
        if not torch.equal(tensor, value):
            raise RuntimeError("sign searches: a tensor was not restored")
    return searches


def new_neuron_count(layer: nn.Module) -> int:
    """Directions of a candidate's proposal: its new channels, or half of them for pairs."""
    omega_layer = getattr(growth_target(layer)[1], "extended_input_layer", None)
    if omega_layer is None:
        return 0
    return int(getattr(omega_layer, "pair_count", None) or omega_layer.weight.shape[1])


def require_no_dropout(model: nn.Module) -> None:
    """Refuse a model with an active dropout: it would drop a pair's halves independently.

    Raises
    ------
    ValueError
        if a dropout module has a positive rate
    """
    active = [name for name, module in model.named_modules()
              if isinstance(module, nn.modules.dropout._DropoutNd) and module.p > 0]
    if active:
        raise ValueError(f"--pair-install: dropout breaks the pairs ({active[0]}, {len(active)} modules)")


@torch.no_grad()
def paired_modules(
    previous_module: nn.Module,
    second_layer: nn.Module,
    alpha: torch.Tensor,
    omega: torch.Tensor,
    control_half: bool = False,
) -> tuple[nn.Module, nn.Module]:
    """Extension modules of the mirrored pairs of ``k`` proposed neurons.

    Rows ``[alpha; -alpha]`` and columns ``[omega, -omega]``, or ``[omega, 0]``
    with ``control_half``. The second module carries ``pair_count = k``.

    Returns
    -------
    tuple[nn.Module, nn.Module]
        the ``extended_output_layer`` and the ``extended_input_layer``
    """
    extension = previous_module.layer_of_tensor(torch.cat((alpha, -alpha), dim=0))
    second_half = torch.zeros_like(omega) if control_half else -omega
    omega_layer = second_layer.layer_of_tensor(torch.cat((omega, second_half), dim=1))
    omega_layer.pair_count = int(alpha.shape[0])
    return extension, omega_layer


@torch.no_grad()
def mirror_new_neurons(model: nn.Module, control_half: bool = False) -> list[int | None]:
    """Replace every candidate's ``k`` new neurons by ``k`` mirrored pairs (``2k`` channels).

    TINY factors its best linear map as ``A B`` and installs ``A relu(B x)``, half
    of that map plus an even term. With rows ``[B; -B]`` and columns ``[A, -A]``
    the new channels compute ``A relu(B x) - A relu(-B x) = A B x`` exactly. This
    is not gromo's ``vv_z_negz`` pairing, a zero function with equal rows.

    ``eigenvalues_extension`` keeps the ``k`` singular values, so TINY's scores do
    not change; ``apply_change`` must be given the number of channels, which it
    would otherwise read from there. The moments of the new pre-activations come
    from the rows, so they are ``[m; -m]`` and ``[v; v]`` (checked): the identity
    init then gives the halves equal gains and opposite biases, and the gain
    floor equal factors.

    Returns
    -------
    list[int | None]
        pairs per growing layer (None without new neurons)

    Raises
    ------
    RuntimeError
        if the moments of the mirrored rows are not mirrored
    """
    counts: list[int | None] = []
    for index, (layer, target) in enumerate(zip(model._growing_layers, _sign_targets(model))):
        if target is None:
            counts.append(None)
            continue
        previous_module, second_layer = growth_target(layer)
        extension, omega_layer = target
        single = previous_module._current_extension_moments()
        previous_module.extended_output_layer, second_layer.extended_input_layer = paired_modules(
            previous_module, second_layer, extension.weight.detach(), omega_layer.weight.detach(), control_half
        )
        mirrored = previous_module._current_extension_moments()
        if single is not None:
            scale = torch.sqrt(single["var"] + single["mean"] ** 2).clamp_min(1e-30).repeat(2)
            mean_error = (mirrored["mean"] - torch.cat((single["mean"], -single["mean"]))).abs() / scale
            variance_error = (mirrored["var"] - single["var"].repeat(2)).abs() / scale**2
            error = max(mean_error.max().item(), variance_error.max().item())
            if not error < 1e-9:
                raise RuntimeError(f"pair install: the moments of layer {index} are not mirrored ({error:.1e})")
        counts.append(int(extension.weight.shape[0]))
    return counts


@torch.no_grad()
def installed_pair_symmetry(norm: nn.Module, start: int, pair_count: int) -> dict[str, Any]:
    """Check that the halves of just-installed pairs have mirrored BatchNorm entries.

    Gains and running variances must be equal, biases and running means
    opposite. They come out equal bit for bit wherever the moments do; the
    check tolerates rounding, which a GPU's matrix products may add.

    Returns
    -------
    dict[str, Any]
        whether the mirror is exact, and the largest relative difference

    Raises
    ------
    RuntimeError
        if a difference exceeds 1e-5 of the entry's scale
    """
    bitwise, largest = True, 0.0
    first, second = slice(start, start + pair_count), slice(start + pair_count, start + 2 * pair_count)
    scale = norm.running_var[first].double().sqrt() + norm.running_mean[first].double().abs()
    gain = norm.weight[first].double().abs()
    for values, sign, reference in ((norm.weight, 1, gain), (norm.bias, -1, gain + norm.bias[first].double().abs()),
                                    (norm.running_mean, -1, scale), (norm.running_var, 1, scale**2)):
        bitwise &= torch.equal(values[first], sign * values[second])
        difference = (values[first].double() - sign * values[second].double()).abs()
        largest = max(largest, (difference / reference).max().item())
    if not largest < 1e-5:
        raise RuntimeError(f"pair install: the halves' BatchNorm entries differ by {largest:.1e}")
    return {"bitwise": bitwise, "largest_relative_difference": largest}


@contextlib.contextmanager
def extensions_replaced(
    model: nn.Module, modules: list[tuple[nn.Module, nn.Module] | None]
) -> Iterator[None]:
    """Every candidate's extension modules replaced by ``modules``, then put back.

    Entry ``i`` is growing layer ``i``'s (``extended_output_layer``,
    ``extended_input_layer``). The statistics must have been reset
    (``reset_computation``), so that the input moments of the proposals stay.

    Yields
    ------
    None

    Raises
    ------
    RuntimeError
        if a module put back is not the original one with its original values
    """
    targets = _sign_targets(model)
    saved = _snapshot_tensors([module for target in targets if target is not None for module in target])

    def install(entries: list[tuple[nn.Module, nn.Module] | None]) -> None:
        for layer, entry in zip(model._growing_layers, entries):
            if entry is not None:
                previous_module, second_layer = growth_target(layer)
                previous_module.extended_output_layer, second_layer.extended_input_layer = entry

    install(modules)
    try:
        yield
    finally:
        install(targets)
    restored = _sign_targets(model)
    same = all((a is None and b is None) or (a is not None and b is not None and a[0] is b[0] and a[1] is b[1])
               for a, b in zip(targets, restored))
    if not same or not all(torch.equal(tensor, value) for tensor, value in saved):
        raise RuntimeError("pattern searches: an extension was not restored")


@torch.no_grad()
def current_proposals(model: nn.Module) -> dict[str, list[Any]]:
    """Copies of every candidate's proposal: ``factors`` (rows, columns) and ``singular_values``."""
    targets = _sign_targets(model)
    return {
        "factors": [None if target is None else tuple(module.weight.detach().clone() for module in target)
                    for target in targets],
        "singular_values": [
            None if target is None
            else growth_target(layer)[1].eigenvalues_extension.detach().double().flatten().tolist()
            for layer, target in zip(model._growing_layers, targets)
        ],
    }


def installed_pattern(arguments: argparse.Namespace) -> str | None:
    """The ``PAIR_PATTERNS`` entry that the run itself installs, or None."""
    cap, full = arguments.max_added_neurons, arguments.pair_search_cap
    if arguments.pair_install:
        if arguments.pair_control_half:
            return None
        return {full: "pairs-full", full // 2: "pairs-half"}.get(cap)
    if cap != full:
        return None
    return {None: "single-svd", "svd": "single-svd", "majority-active": "single-majority"}.get(arguments.sign_rule)


def exact_slopes(
    model: nn.Module,
    patterns: dict[str, list[tuple[nn.Module, nn.Module] | None]],
    datasets: dict[str, list[tuple[torch.Tensor, torch.Tensor]]],
    indices: list[int],
) -> dict[str, Any]:
    """Exact slope and curvature of the loss at amplitude 0, in the step ``t = s^2``.

    In eval mode an update adds ``t D`` to its block's output, with ``D`` constant
    in ``t``: ``A relu(B h)`` for new neurons (``h`` the pre-activated block input;
    the norm passes a scored channel through, and the ReLU is positively
    homogeneous), and minus ``optimal_delta_layer`` applied to the second layer's
    input for the update of the existing weights. With ``J`` the Jacobian of the
    logits with respect to the block's output, ``u = J D``, ``p`` the softmax and
    ``y`` the one-hot label, per image::

        dL/dt = (p - y) . u,    d2L/dt2 = p . u^2 - (p . u)^2,

    where the second derivative is autograd's: it takes the later ReLUs' active
    sets as fixed, so it leaves out the kinks a finite step crosses. One forward
    and one backward pass per class give ``J`` for every block at once, so all the
    layers and patterns share them.

    The units are those of the unnormalised proposals. The searched curve's
    ``t`` multiplies the new neurons by the layer's normalisation factor ``new``
    and the existing weights' update by ``delta``.

    Returns
    -------
    dict[str, Any]
        per dataset: images, loss, and lists over ``indices`` of the slopes and
        curvatures of the existing weights' update (``delta``) and, per pattern,
        of the new neurons, with the mixed second derivative (``cross``)

    Raises
    ------
    ValueError
        if a layer is not a pre-activation growing block
    """
    from gromo.containers.growing_block import GrowingBlock

    started = time.time()
    blocks = [model._growing_layers[index] for index in indices]
    for block in blocks:
        if not isinstance(block, GrowingBlock) or not isinstance(
            block.second_layer.post_layer_function, nn.Identity
        ):
            raise ValueError("exact slopes need pre-activation growing blocks")
    captured: list[dict[str, torch.Tensor]] = [{} for _ in blocks]
    handles = []
    for block, store in zip(blocks, captured):
        def keep_block(_module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor,
                       store: dict[str, torch.Tensor] = store) -> None:
            store["input"], store["output"] = inputs[0].detach(), output

        def keep_activity(_module: nn.Module, inputs: tuple[torch.Tensor, ...],
                          store: dict[str, torch.Tensor] = store) -> None:
            store["activity"] = inputs[0].detach()

        handles.append(block.register_forward_hook(keep_block))
        handles.append(block.second_layer.register_forward_pre_hook(keep_activity))

    @torch.no_grad()
    def directions(position: int) -> dict[str, torch.Tensor]:
        block, store = blocks[position], captured[position]
        found = {}
        delta_layer = block.second_layer.optimal_delta_layer
        if delta_layer is not None and "activity" in store:
            found["delta"] = -delta_layer(store["activity"])
        activation = nn.Sequential(*list(block.first_layer.post_layer_function)[1:])
        activation.eval()
        pre_activated = block.pre_activation(store["input"])
        for pattern, modules in patterns.items():
            entry = modules[indices[position]]
            if entry is not None:
                found[pattern] = entry[1](activation(entry[0](pre_activated)))
        return found

    results: dict[str, Any] = {}
    names = ["delta", *patterns]
    try:
        with growth_mode(model, "eval"):
            for dataset, batches in datasets.items():
                images, total = 0, 0.0
                first = [dict.fromkeys(names, 0.0) for _ in blocks]
                second = [dict.fromkeys(names, 0.0) for _ in blocks]
                cross = [dict.fromkeys(patterns, 0.0) for _ in blocks]
                present = [set() for _ in blocks]
                for inputs, labels in batches:
                    for store in captured:
                        store.clear()
                    with torch.enable_grad():
                        logits = model(inputs)
                        class_sums = logits.sum(dim=0).unbind()
                    total += F.cross_entropy(logits.detach().double(), labels, reduction="sum").item()
                    images += int(labels.shape[0])
                    moved = [directions(position) for position in range(len(blocks))]
                    outputs = [store["output"] for store in captured]
                    classes = len(class_sums)
                    changes = [{name: [] for name in found} for found in moved]
                    for column, class_sum in enumerate(class_sums):
                        gradients = torch.autograd.grad(
                            class_sum, outputs, retain_graph=column < classes - 1
                        )
                        for gradient, found, change in zip(gradients, moved, changes):
                            for name, direction in found.items():
                                change[name].append((gradient * direction).flatten(1).sum(1).double())
                    probabilities = logits.detach().double().softmax(1)
                    residual = probabilities - F.one_hot(labels, classes)
                    for position, change in enumerate(changes):
                        moved_logits = {name: torch.stack(values, dim=1) for name, values in change.items()}
                        present[position] |= set(moved_logits)

                        def curvature(one: torch.Tensor, other: torch.Tensor) -> float:
                            mean_one = (probabilities * one).sum(1)
                            mean_other = (probabilities * other).sum(1)
                            return ((probabilities * one * other).sum(1) - mean_one * mean_other).sum().item()

                        for name, change_of_logits in moved_logits.items():
                            first[position][name] += (residual * change_of_logits).sum().item()
                            second[position][name] += curvature(change_of_logits, change_of_logits)
                            if name != "delta" and "delta" in moved_logits:
                                cross[position][name] += curvature(change_of_logits, moved_logits["delta"])

                def per_layer(sums: list[dict[str, float]], name: str) -> list[float | None]:
                    return [sums[position][name] / images if name in present[position] else None
                            for position in range(len(blocks))]

                results[dataset] = {
                    "images": images, "loss": total / images,
                    "delta": {"slope": per_layer(first, "delta"), "curvature": per_layer(second, "delta")},
                    "patterns": {
                        pattern: {"slope": per_layer(first, pattern), "curvature": per_layer(second, pattern),
                                  "cross": per_layer(cross, pattern)}
                        for pattern in patterns
                    },
                }
    finally:
        for handle in handles:
            handle.remove()
    return {"layers": list(indices), "datasets": results, "seconds": time.time() - started}


@torch.no_grad()
def pair_pattern_searches(
    model: nn.Module,
    arguments: argparse.Namespace,
    statistics_batches: list[tuple[torch.Tensor, torch.Tensor]],
    scoring_batches: list[tuple[torch.Tensor, torch.Tensor]],
    held_out_batches: list[tuple[torch.Tensor, torch.Tensor]],
    amplitudes: tuple[float, ...],
    proposals: dict[str, list[Any]],
    own_search: dict[str, Any],
    slope_batches: dict[str, list[tuple[torch.Tensor, torch.Tensor]]],
) -> dict[str, Any]:
    """The all-candidate search of single and of paired neurons on the same network (logging only).

    From the same ``proposals`` (at most ``--pair-search-cap`` directions per
    layer), four patterns: single neurons with the SVD's signs, single neurons
    with majority-active signs, pairs of the top half of the directions
    (``pairs-half``, as many channels as the singles) and pairs of all of them
    (``pairs-full``, as many directions). Each goes through
    ``line_search_all_candidates`` with the held-out batches; the pattern that
    the run installs is ``own_search``, not searched again. Then:

    - ``at_common_step``: each pattern's train-mode and held-out losses at a
      common step, for each reference pattern of ``COMMON_STEP_REFERENCES``: that
      pattern's best amplitude for the layer, and its normalisation factor of the
      new rows. The factor depends on the directions kept, so at the same
      amplitude pairs-half and the singles would take different steps. The best
      amplitudes of the two references differ, so one of them alone would favour
      the pattern it belongs to.
    - ``test_loss_best_eval``: each pattern's eval-mode test loss at its own best
      amplitude (logging only: nothing is chosen on it).
    - ``slopes``: ``exact_slopes`` of all four.

    The extension modules are swapped, since the patterns' shapes differ, and put
    back and checked by ``extensions_replaced``.

    Returns
    -------
    dict[str, Any]
        the cap, the run's own pattern, the proposals' singular values, the
        active fractions behind the majority signs, and per pattern the search,
        the losses at the common steps and the test losses; the slopes
    """
    from gromo.modules.growing_normalisation import bn_growth_variant

    started = time.time()
    cap, own, variant = arguments.pair_search_cap, installed_pattern(arguments), bn_growth_variant()
    targets = _sign_targets(model)

    def modules_of(pattern: str) -> list[tuple[nn.Module, nn.Module] | None]:
        modules: list[tuple[nn.Module, nn.Module] | None] = []
        for layer, factors in zip(model._growing_layers, proposals["factors"]):
            if factors is None:
                modules.append(None)
                continue
            previous_module, second_layer = growth_target(layer)
            alpha, omega = factors
            if pattern.startswith("pairs"):
                limit = cap // 2 if pattern == "pairs-half" else cap
                modules.append(paired_modules(previous_module, second_layer, alpha[:limit], omega[:, :limit]))
            else:
                modules.append((previous_module.layer_of_tensor(alpha.clone()),
                                second_layer.layer_of_tensor(omega.clone())))
        return modules

    patterns = {pattern: targets if pattern == own else modules_of(pattern) for pattern in PAIR_PATTERNS}
    record: dict[str, Any] = {"cap": cap, "own_pattern": own, "singular_values": proposals["singular_values"]}
    if own != "single-majority":
        with extensions_replaced(model, patterns["single-majority"]):
            signs = orient_new_neurons(model, statistics_batches, "eval", "majority-active")
        record["majority_signs"] = [
            None if layer is None else {key: layer[key] for key in ("active_fraction_svd", "flipped")}
            for layer in signs["layers"]
        ]
    searches: dict[str, Any] = {}
    for pattern, modules in patterns.items():
        if pattern == own:
            searches[pattern] = own_search
            continue
        with extensions_replaced(model, modules):
            searches[pattern] = line_search_all_candidates(
                model, arguments, scoring_batches, amplitudes, held_out_batches
            )
    at_common: dict[str, Any] = {
        reference: {"amplitude": searches[reference]["best_amplitude"], "patterns": {}}
        for reference in COMMON_STEP_REFERENCES
    }
    test_losses: dict[str, list[float]] = {}
    layer_indices = range(len(model._growing_layers))
    for pattern, modules in patterns.items():
        with extensions_replaced(model, modules):
            for reference, common in at_common.items():
                losses: dict[str, list[float | None]] = {
                    "loss_train_installed": [], "held_out_loss_eval": [], "held_out_loss_train_installed": []
                }
                for index in layer_indices:
                    with candidate_alone(model, arguments, index) as (layer, _added, factors):
                        target = searches[reference]["normalization_factors"][index].get("new")
                        if target is not None and factors["new"] != target:
                            growth_target(layer)[0].extended_output_layer.weight.mul_(target / factors["new"])
                        layer.set_scaling_factor(common["amplitude"][index])
                        losses["loss_train_installed"].append(installed_train_loss(model, scoring_batches, variant))
                        with growth_mode(model, "eval"):
                            losses["held_out_loss_eval"].append(mean_loss(model, held_out_batches, extended=True))
                        losses["held_out_loss_train_installed"].append(
                            installed_train_loss(model, held_out_batches, variant)
                        )
                common["patterns"][pattern] = losses
            if "test" in slope_batches:
                test_losses[pattern] = []
                for index in layer_indices:
                    with candidate_alone(model, arguments, index) as (layer, _added, _factors), \
                            growth_mode(model, "eval"):
                        layer.set_scaling_factor(searches[pattern]["best_amplitude"][index])
                        test_losses[pattern].append(mean_loss(model, slope_batches["test"], extended=True))
    record.update(
        searches=searches, at_common_step=at_common, test_loss_best_eval=test_losses,
        slopes=exact_slopes(model, patterns, slope_batches, list(range(len(model._growing_layers)))),
        seconds=time.time() - started,
    )
    return record


def _compact(values: torch.Tensor) -> list[float]:
    """Values as floats with 5 significant digits (these lists are logged at every epoch)."""
    return [float(f"{value:.5g}") for value in values.double().tolist()]


@torch.no_grad()
def neuron_state(
    second_layer: nn.Module, normalised: torch.Tensor, start: int, end: int, pair_count: int | None
) -> dict[str, Any]:
    """State of the channels ``[start, end)`` of one growth event, on a probe batch.

    ``normalised`` is the output of their BatchNorm, ``u``. The event's
    contribution to the block's output is ``conv(relu(u), A)``, ``A`` its columns
    of ``second_layer``. ``affine_residual`` is what is left of it after replacing
    ``relu(u)`` by its least-squares fit by an affine function of ``u`` (over the
    images and positions), as a share of the contribution's norm: 0 for a pair at
    install. It is an upper bound of the residual of the best affine function of
    the block's input, and equals the best affine fit in ``u`` while ``A`` acts at
    the kernel's centre only. ``affine_residual_centred`` divides by the norm of
    the contribution minus its mean per output channel. Both are None if the
    fit's eigenvalue solver does not converge: this is logging, called at every
    epoch, and must not end a run. Any other error still does.

    For pairs (first halves, then second halves), per pair: the active fraction
    (``u > 0``) of each half, the fractions of positions where both and neither
    are active, ``rho_in = ||b+ + b-|| / ||b+ - b-||`` over the input rows and
    ``rho_out`` over the output columns (0 at install; ``rho_out`` is 1 for the
    half control), and the asymmetries ``|g+ - g-| / (|g+| + |g-|)`` of the gains
    and ``|b+ + b-| / (|b+| + |b-|)`` of the biases.

    Returns
    -------
    dict[str, Any]
        the quantities above
    """
    channels = end - start
    values = normalised[:, start:end].detach().double()
    active = (values > 0).transpose(0, 1).reshape(channels, -1)
    flat = values.transpose(0, 1).reshape(channels, -1)
    rectified = flat.clamp_min(0.0)
    centred = flat - flat.mean(dim=1, keepdim=True)
    target = rectified - rectified.mean(dim=1, keepdim=True)
    try:
        fit = target @ centred.T @ torch.linalg.pinv(centred @ centred.T, rtol=1e-10, hermitian=True)
    except torch.linalg.LinAlgError:
        fit = None
    columns = second_layer.weight.detach()[:, start:end].double()

    def contribution(activity: torch.Tensor) -> torch.Tensor:
        maps = activity.reshape(channels, values.shape[0], *values.shape[2:]).transpose(0, 1)
        return F.conv2d(maps, columns, stride=second_layer.stride, padding=second_layer.padding,
                        dilation=second_layer.dilation)

    residual = None if fit is None else contribution(target - fit @ centred).norm().item()
    full = contribution(rectified)
    centred_norm = (full - full.mean(dim=(0, 2, 3), keepdim=True)).norm().item()
    state: dict[str, Any] = {
        "affine_residual": residual / full.norm().item() if residual is not None and full.any() else None,
        "affine_residual_centred": residual / centred_norm if residual is not None and centred_norm > 0 else None,
    }
    fraction = active.double().mean(dim=1)
    if pair_count is None:
        state["active"] = _compact(fraction)
        return state
    first, second = slice(0, pair_count), slice(pair_count, channels)
    norm = second_layer.previous_module._leading_growing_batch_norm()
    gain, bias = norm.weight.detach()[start:end].double(), norm.bias.detach()[start:end].double()
    rows = second_layer.previous_module.weight.detach()[start:end].double().flatten(1)
    fan_out = columns.transpose(0, 1).flatten(1)

    def rho(vectors: torch.Tensor) -> torch.Tensor:
        return (vectors[first] + vectors[second]).norm(dim=1) / (vectors[first] - vectors[second]).norm(dim=1)

    state.update(
        active_first=_compact(fraction[first]), active_second=_compact(fraction[second]),
        both_active=_compact((active[first] & active[second]).double().mean(dim=1)),
        neither_active=_compact((~active[first] & ~active[second]).double().mean(dim=1)),
        rho_in=_compact(rho(rows)), rho_out=_compact(rho(fan_out)),
        gain_asymmetry=_compact((gain[first] - gain[second]).abs() / (gain[first].abs() + gain[second].abs())),
        bias_asymmetry=_compact((bias[first] + bias[second]).abs() / (bias[first].abs() + bias[second].abs())),
    )
    return state


@torch.no_grad()
def new_neuron_states(
    model: nn.Module,
    tracked_channels: list[tuple[int, nn.Module, int, int]],
    pair_counts: dict[int, int],
    probe: torch.Tensor,
) -> list[dict[str, Any]]:
    """``neuron_state`` of every tracked event's channels, in eval mode on ``probe``.

    One forward pass; it changes nothing in the model and draws no random
    number, so training is the same with or without it.

    Returns
    -------
    list[dict[str, Any]]
        one dict per entry of ``tracked_channels``
    """
    states: list[dict[str, Any]] = [{"event": event} for event, _layer, _start, _end in tracked_channels]
    by_layer: dict[int, list[int]] = {}
    for position, (_event, layer, _start, _end) in enumerate(tracked_channels):
        by_layer.setdefault(id(layer), []).append(position)

    def measure(positions: list[int]):
        def hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
            for position in positions:
                event, layer, start, end = tracked_channels[position]
                states[position].update(neuron_state(layer, output, start, end, pair_counts.get(event)))
        return hook

    handles = []
    try:
        for positions in by_layer.values():
            norm = tracked_channels[positions[0]][1].previous_module._leading_growing_batch_norm()
            handles.append(norm.register_forward_hook(measure(positions)))
        with growth_mode(model, "eval"):
            model(probe)
    finally:
        for handle in handles:
            handle.remove()
    return states


def grow_once(
    model: nn.Module,
    arguments: argparse.Namespace,
    statistics_batches: list[tuple[torch.Tensor, torch.Tensor]],
    scoring_batches: list[tuple[torch.Tensor, torch.Tensor]],
    probe_inputs: torch.Tensor,
    amplitudes: tuple[float, ...],
    forced_index: int | None = None,
    tracked_channels: list[tuple[int, nn.Module, int, int]] | None = None,
    held_out_batches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    test_batches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    pair_counts: dict[int, int] | None = None,
    neurons_only: bool = False,
    amount: int | None = None,
    amounts: tuple[int, ...] | None = None,
) -> tuple[dict[str, Any], nn.Module]:
    """One TINY growth event, scored and measured.

    ``forced_index`` grows that layer instead of the one with the largest
    first-order improvement (the free choice is still recorded). With
    ``--select-by drop-*``, the layer is chosen by ``choose_by_drop`` from the
    all-candidate search instead (``forced`` stays false; the record's
    ``selection`` holds the drops). ``held_out_batches`` go to the search.
    With ``--selection-cap``, the layer is the best one by ``capped_scores``
    (``capped_selection`` in the record); ``first_order_improvements`` and
    ``free_choice_index`` stay those of the installed cap.

    With ``--sign-rule``, every candidate's new neurons are oriented by
    ``orient_new_neurons`` on the statistics batches right after the statistics,
    before the all-candidate search and selection (``sign_rule`` in the record).
    With ``--sign-search-all`` too, the all-candidate search is repeated under
    each other sign rule after the run's own (``sign_pattern_searches``;
    ``sign_search_all`` in the record).

    With ``--pair-install``, every candidate's new neurons are then mirrored
    (``mirror_new_neurons``), before the scores (which do not change), the searches
    and selection; ``added_neurons`` counts channels and ``neurons`` the pairs.
    With ``--pair-search-all``, ``pair_pattern_searches`` follows the run's own
    all-candidate search (``pair_search_all`` in the record). Its proposals have
    up to ``--pair-search-cap`` directions; when the run installs fewer, they
    are computed first and the run's own afterwards, from the same statistics,
    so the run is the same with and without this logging. With ``--pair-records``,
    the record holds exact slopes at amplitude 0: of every candidate with
    ``--pair-search-all`` (inside it), of the chosen layer otherwise
    (``slopes``), on the statistics, held-out and ``test_batches`` images.

    With ``--protect-regrowth-fanout TAU``, right after ``apply_change`` the
    outgoing weights (conv2 columns) of the channels of earlier regrowth events
    of the grown block (``tracked_channels`` entries of the same layer whose
    range does not start at 0) whose BatchNorm gain is below ``TAU`` are set
    back to their values before the growth. ``apply_change`` changes no other
    existing entry (the norm's and the first layer's existing entries are kept,
    new columns and rows are appended at the end), so this exactly removes the
    growth's update of those channels' fan-out. The installed loss is measured
    after the restore; the loss without it is recorded beside it.

    ``neurons_only`` drops the chosen layer's update of its existing weights
    after the normalisation (``neurons_only`` in the record): the amplitude is
    then the new neurons' own, and only they are installed.

    ``amount`` (``--growth-amounts``) is how many neurons the forced layer gets,
    instead of at most ``--max-added-neurons``. Amplitude 0 stays in the line
    search but is not chosen, so the event always installs. The record then holds
    ``requested_neurons``, ``zero_amplitude_wins`` (whether amplitude 0 had the
    lowest loss), ``directions_below_threshold`` (installed directions whose
    singular value is below the control's threshold; gromo would still keep the
    largest one) and ``control_rule`` (every layer's score and the choice under
    the rule of stage PB's single neurons, whatever the amount).

    ``amounts`` (``--select-by neurons-equal-cost``) is how many neurons each layer
    would get instead: ``equal_cost_choice`` picks the layer (``equal_cost`` in the
    record), which then grows as with ``amount``, from the same statistics. It is
    a free choice, so ``forced`` stays false. In ``first_order_improvements`` and
    ``new_neuron_improvements``, and so in ``free_choice_index``, the other layers
    have as many neurons as the largest of ``amounts``: only ``equal_cost`` compares.

    Returns
    -------
    tuple[dict[str, Any], nn.Module]
        record of the event, and the layer whose input grew (to track the new
        channels later)

    Raises
    ------
    IndexError
        if ``forced_index`` is not a growing layer
    ValueError
        if ``amount`` is given without ``forced_index``, or ``amounts`` with either
    RuntimeError
        if ``amount`` neurons cannot be installed: fewer were proposed, or no
        amplitude above 0 has a finite loss
    """
    from gromo.modules.growing_normalisation import bn_growth_identity_init

    if amount is not None and forced_index is None:
        raise ValueError("a number of neurons needs a forced layer")
    if amounts is not None and forced_index is not None:
        raise ValueError("a choice at equal cost excludes a forced layer")
    forced = forced_index is not None

    dtype = torch.float64 if arguments.update_dtype == "float64" else torch.float32
    mode = arguments.scoring
    record: dict[str, Any] = {}
    started = time.time()

    model.set_growing_layers(scheduling_method="all")
    with growth_mode(model, mode):
        collect_growth_statistics(model, statistics_batches)

        def propose(cap: int, proposing: nn.Module = model) -> None:
            proposing.compute_optimal_updates(
                maximum_added_neurons=cap,
                statistical_threshold=arguments.statistical_threshold,
                dtype=dtype,
                collect_spectra=amount is not None or amounts is not None,
            )

        proposals = None
        if arguments.pair_search_all and arguments.pair_search_cap != arguments.max_added_neurons:
            propose(arguments.pair_search_cap)
            proposals = current_proposals(model)
        if amounts is not None:
            propose(max(amounts))
            record["equal_cost"] = equal_cost_choice(model, arguments.select_by, amounts)
            forced_index = record["equal_cost"]["index"]
            amount = amounts[forced_index]
            # Only the layer that grows needs its proposal again, with its own number of neurons.
            propose(amount, model._growing_layers[forced_index])
        else:
            propose(arguments.max_added_neurons if amount is None else amount)
        if arguments.pair_search_all and proposals is None:
            proposals = current_proposals(model)
        model.reset_computation()
    model.zero_grad(set_to_none=True)
    if arguments.sign_rule is not None:
        # Before the all-candidate search and selection, so both see the chosen signs.
        record["sign_rule"] = orient_new_neurons(model, statistics_batches, mode, arguments.sign_rule)
    if arguments.pair_install:
        mirror_new_neurons(model, arguments.pair_control_half)
    slope_batches: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
    if arguments.pair_records:
        named = {"statistics": statistics_batches, "held_out": held_out_batches, "test": test_batches}
        slope_batches = {name: batches for name, batches in named.items() if batches is not None}

    improvements = [float(layer.first_order_improvement) for layer in model._growing_layers]
    # first_order_improvement = parameter_update_decrease + new_neurons_fo_improvement
    parameter_parts = [
        float_or_none(growth_target(layer)[1].parameter_update_decrease)
        for layer in model._growing_layers
    ]
    neuron_parts = [
        float_or_none(growth_target(layer)[1].new_neurons_fo_improvement)
        for layer in model._growing_layers
    ]
    free_choice = max(range(len(improvements)), key=improvements.__getitem__)
    chosen_by_cap = None
    if arguments.selection_cap is not None and forced_index is None:
        scores = capped_scores(model, arguments.selection_cap)
        # The argmax of select_best_update, so equal scores are settled the same way.
        chosen_by_cap = int(torch.argmax(scores).item())
        record["capped_selection"] = {"cap": arguments.selection_cap, "scores": scores.tolist(),
                                      "index": chosen_by_cap}
    if amount is not None:
        if not 0 <= forced_index < len(model._growing_layers):
            raise IndexError(f"forced layer {forced_index} outside 0..{len(model._growing_layers) - 1}")
        # Before the selection, which deletes the other layers' proposals, and before
        # the normalisation, which rescales the singular values.
        scores = capped_scores(model, CONTROL_SELECTION_CAP, CONTROL_THRESHOLD)
        proposed = growth_target(model._growing_layers[forced_index])[1].eigenvalues_extension
        record.update(
            requested_neurons=amount,
            directions_below_threshold=int((proposed < CONTROL_THRESHOLD).sum()),
            control_rule={"cap": CONTROL_SELECTION_CAP, "threshold": CONTROL_THRESHOLD, "scores": scores.tolist(),
                          "index": int(torch.argmax(scores).item())},
        )
    if arguments.line_search_all:
        record["line_search_all"] = line_search_all_candidates(
            model, arguments, scoring_batches, amplitudes, held_out_batches
        )
        if arguments.sign_search_all:
            record["sign_search_all"] = sign_pattern_searches(
                model, arguments, scoring_batches, amplitudes, record["sign_rule"]
            )
        if arguments.pair_search_all:
            record["pair_search_all"] = pair_pattern_searches(
                model, arguments, statistics_batches, scoring_batches, held_out_batches, amplitudes,
                proposals, record["line_search_all"], slope_batches,
            )
    chosen_by_drop = None
    if arguments.select_by in DROP_RULES and forced_index is None:
        chosen_by_drop, record["selection"] = choose_by_drop(
            record["line_search_all"], arguments.select_by
        )
    if forced_index is not None:
        if not 0 <= forced_index < len(model._growing_layers):
            raise IndexError(f"forced layer {forced_index} outside 0..{len(model._growing_layers) - 1}")
        selected = model.select_update(forced_index)
    elif chosen_by_drop is not None:
        selected = model.select_update(chosen_by_drop)
    elif chosen_by_cap is not None:
        selected = model.select_update(chosen_by_cap)
    else:
        selected = model.select_best_update()
    layer = model.currently_updated_layer
    previous_module, second_layer = growth_target(layer)
    extension = previous_module.extended_output_layer
    added = 0 if extension is None else int(extension.weight.shape[0])
    record.update(
        layer_index=int(selected),
        layer_name=str(getattr(second_layer, "name", type(layer).__name__)),
        forced=forced,
        free_choice_index=int(free_choice),
        first_order_improvements=improvements,
        parameter_update_decreases=parameter_parts,
        new_neuron_improvements=neuron_parts,
        added_neurons=added,
    )
    if amount is not None and added != amount:
        raise RuntimeError(f"growth amounts: {added} neurons proposed for layer {selected}, {amount} asked for")
    pair_count = None
    if arguments.pair_records:
        pair_count = getattr(getattr(second_layer, "extended_input_layer", None), "pair_count", None)
        record["neurons"] = new_neuron_count(layer)
        record["install"] = ("single" if pair_count is None
                             else "pairs-control-half" if arguments.pair_control_half else "pairs")
        if not arguments.pair_search_all:
            installed_modules = [None] * len(model._growing_layers)
            if added > 0:
                installed_modules[int(selected)] = (extension, second_layer.extended_input_layer)
            record["slopes"] = exact_slopes(
                model, {"installed": installed_modules}, slope_batches, [int(selected)]
            )
    if arguments.candidate_normalization != "none" and added > 0:
        factors = normalize_candidate(layer, arguments)
        if arguments.pair_records:
            record["normalization_factors"] = factors
    if neurons_only:
        second_layer.optimal_delta_layer = None
        record["neurons_only"] = True

    with growth_mode(model, mode):
        curve = []
        for amplitude in amplitudes:
            model.set_scaling_factor(amplitude)
            curve.append(mean_loss(model, scoring_batches, extended=True))
    finite = [(loss, amplitude) for loss, amplitude in zip(curve, amplitudes) if math.isfinite(loss)]
    if amount is not None:
        record["zero_amplitude_wins"] = bool(finite) and min(finite)[1] == 0.0
        finite = [(loss, amplitude) for loss, amplitude in finite if amplitude != 0.0]
        if not finite:
            raise RuntimeError("growth amounts: no amplitude above 0 has a finite loss")
    best_amplitude = min(finite)[1] if finite else 0.0
    record.update(amplitudes=list(amplitudes), line_search=curve, amplitude=best_amplitude)

    model.set_scaling_factor(best_amplitude)
    for evaluation_mode in ("eval", "train"):
        with growth_mode(model, evaluation_mode):
            record[f"loss_before_{evaluation_mode}"] = mean_loss(model, scoring_batches, extended=False)
            record[f"loss_scored_{evaluation_mode}"] = mean_loss(model, scoring_batches, extended=True)

    norm = previous_module._leading_growing_batch_norm()
    identity_init = bool(
        norm is not None
        and added > 0
        and bn_growth_identity_init()
        and norm.identity_init_applies(previous_module._current_extension_moments(), added, warn=False)
    )
    row_scale = 1.0 if identity_init else best_amplitude
    record["identity_init"] = identity_init

    record["rejected"] = best_amplitude == 0.0
    if record["rejected"]:
        # s* = 0 would install neurons with zero fan-out (and zero fan-in or zero
        # gain): they never receive a gradient. Count the event as failed instead.
        layer.delete_update()
        model.currently_updated_layer_index = None
        for evaluation_mode in ("eval", "train"):
            record[f"loss_installed_{evaluation_mode}"] = record[f"loss_before_{evaluation_mode}"]
            record[f"gap_{evaluation_mode}"] = None
            record[f"survival_{evaluation_mode}"] = {"median": None, "min": None, "max": None}
        record["gain_floor"] = None
        record["parameters"] = count_parameters(model)
        record["seconds"] = time.time() - started
        return record, second_layer

    floor = arguments.identity_gain_floor
    if floor is not None and not identity_init:
        raise ValueError(f"--identity-gain-floor: identity init does not apply at this event ({added} neurons)")

    tau = arguments.protect_regrowth_fanout
    protected: list[int] = []
    protected_events: list[tuple[int, int, int]] = []
    saved_columns = None
    if tau is not None:
        gain_before = None if norm is None or norm.weight is None else norm.weight.detach().abs()
        for event, tracked_layer, start, end in tracked_channels or []:
            if tracked_layer is not second_layer or start == 0 or gain_before is None:
                continue
            channels = [c for c in range(start, end) if float(gain_before[c]) < tau]
            if channels:
                protected.extend(channels)
                protected_events.append((event, start, end))
        if protected:
            saved_columns = second_layer.weight.detach()[:, protected].clone()

    # The number of channels: gromo would read it from the k singular values,
    # and grow the norm by k where pairs grow the convolutions by 2k.
    model.apply_change(extension_size=added)
    layer.delete_update()
    model.currently_updated_layer_index = None

    if tau is not None:
        protection: dict[str, Any] = {
            "tau": tau, "protected_channels": len(protected),
            "protected_events": [event for event, _start, _end in protected_events],
        }
        if saved_columns is not None:
            protection["channels_before_protection"] = [
                {"event": event,
                 **(channel_state(second_layer, start, end, (pair_counts or {}).get(event)) or {})}
                for event, start, end in protected_events
            ]
            for evaluation_mode in ("eval", "train"):
                with growth_mode(model, evaluation_mode):
                    protection[f"loss_unprotected_{evaluation_mode}"] = mean_loss(
                        model, scoring_batches, extended=False
                    )
            with torch.no_grad():
                weight = second_layer.weight
                after = weight.detach()[:, protected]
                change = (after - saved_columns).transpose(0, 1).reshape(len(protected), -1).double().norm(dim=1)
                size = saved_columns.transpose(0, 1).reshape(len(protected), -1).double().norm(dim=1)
                ratio = change / size.clamp_min(1e-30)
                protection.update(
                    column_change_ratio_median=ratio.median().item(),
                    column_change_ratio_max=ratio.max().item(),
                )
                weight[:, protected] = saved_columns
                if not torch.equal(weight.detach()[:, protected], saved_columns):
                    raise RuntimeError("regrowth protection: the columns were not restored")
            del saved_columns
        record["protection"] = protection

    def measure_survival() -> None:
        for evaluation_mode in ("eval", "train"):
            record[f"survival_{evaluation_mode}"] = new_channel_survival(
                model, previous_module, probe_inputs, added, best_amplitude,
                row_scale if row_scale != 0 else 1.0, evaluation_mode,
            )

    record["gain_floor"] = None
    if floor is not None:
        # Survival of the identity-init install itself (comparable with V3);
        # the floor multiplies the norm's output for a raised channel by its factor.
        measure_survival()
        width = int(norm.weight.shape[0])
        regrowth = width - added > 0
        scope = arguments.gain_floor_scope
        if scope == "all" or (scope == "regrowth" and regrowth) or (scope == "first" and not regrowth):
            record["gain_floor"] = apply_identity_gain_floor(
                previous_module, second_layer, width - added, width, floor
            )
        else:
            record["gain_floor"] = {"floor": floor, "raised": 0, "factor_median": 1.0,
                                    "factor_min": 1.0, "factor_max": 1.0}
        record["gain_floor"].update(scope=arguments.gain_floor_scope, regrowth=regrowth)
    for evaluation_mode in ("eval", "train"):
        with growth_mode(model, evaluation_mode):
            record[f"loss_installed_{evaluation_mode}"] = mean_loss(model, scoring_batches, extended=False)
        record[f"gap_{evaluation_mode}"] = (
            record[f"loss_installed_{evaluation_mode}"] - record[f"loss_scored_{evaluation_mode}"]
        )
    if "line_search_all" in record:
        # How well the search predicts the chosen layer's installed losses (a
        # check of the search, not of the install: protection changes the
        # installed network on purpose).
        search = record["line_search_all"]
        chosen = record["layer_index"]
        installed = search["loss_best_train_installed"][chosen]
        search["chosen_installed_minus_search_eval"] = (
            record["loss_installed_eval"] - search["loss_best_eval"][chosen]
        )
        search["chosen_installed_minus_search_train"] = (
            None if installed is None else record["loss_installed_train"] - installed
        )
    if floor is None:
        measure_survival()
    installed_norm = previous_module._leading_growing_batch_norm()
    if added > 0 and installed_norm is not None and installed_norm.weight is not None:
        width = int(installed_norm.weight.shape[0])
        record["channel_range"] = [width - added, width]
        record["channels_installed"] = channel_state(second_layer, width - added, width, pair_count)
        if pair_count is not None:
            if added != 2 * pair_count or second_layer.weight.shape[1] != width:
                raise RuntimeError(f"pair install: {pair_count} pairs grew {added} channels to width {width}")
            record["pair_symmetry"] = installed_pair_symmetry(installed_norm, width - added, pair_count)
    record["parameters"] = count_parameters(model)
    record["seconds"] = time.time() - started
    return record, second_layer


class Network(NamedTuple):
    """A model with the channels that growth events added to it."""

    model: nn.Module
    #: Event, second layer of the grown block, first and last-plus-one channel.
    tracked_channels: list[tuple[int, nn.Module, int, int]]
    #: Number of pairs per event that installed pairs.
    pair_counts: dict[int, int]


@torch.no_grad()
def open_channels(
    network: Network, gates: list[torch.Tensor], epoch: int, layer_index: int, amount: int, start: str
) -> dict[str, Any]:
    """Open the next ``amount`` channels of a block (see ``close_channels``) and track them.

    ``start`` is one of ``OPEN_STARTS``; ``epoch`` counts from 1, 0 before the first one.

    Returns
    -------
    dict[str, Any]
        the event's record, with what the final ablation reads from a growth record, and the state of the event's
        channels (``channels_installed``) and of every event's (``channels_after_growth``) right after it

    Raises
    ------
    RuntimeError
        if the block has fewer closed channels
    """
    gate, layer = gates[layer_index], network.model._growable_layers[layer_index].second_layer
    first = int(gate.sum().item())
    last = first + amount
    if last > gate.shape[1]:
        raise RuntimeError(f"block {layer_index} has no {amount} closed channels")
    if start == "zero":
        layer.weight[:, first:last] = 0.0
    gate[:, first:last] = 1.0
    event = len(network.tracked_channels)
    network.tracked_channels.append((event, layer, first, last))
    return {"event": event, "epoch": epoch, "layer_index": layer_index, "added_neurons": amount,
            "channel_range": [first, last], "rejected": False,
            "channels_installed": channel_state(layer, first, last),
            "channels_after_growth": [{"event": number, **(channel_state(tracked, start_channel, end_channel) or {})}
                                      for number, tracked, start_channel, end_channel in network.tracked_channels]}


def rebind_safe_forwards(model: nn.Module) -> None:
    """Make the layers of a copied model use the copy's own modules.

    gromo replaces the ``forward`` of a layer that has not grown yet by a function
    that reads the widths and the image size of the growing module that built it.
    ``deepcopy`` does not copy functions, so the copied layer would still read the
    original's module, whose image size is unknown before its first growth event.
    """
    for module in model.modules():
        layer = getattr(module, "layer", None)
        if not isinstance(layer, nn.Module) or "forward" not in vars(layer):
            continue
        names = (f"_{owner.__name__}__make_safe_forward" for owner in type(module).__mro__)
        make_safe_forward = next(getattr(module, name) for name in names if hasattr(module, name))
        layer.forward = types.MethodType(make_safe_forward(), layer)


def copy_network(network: Network) -> Network:
    """A copy that shares no tensor and no module with ``network``.

    One ``deepcopy`` call, so the copied ``tracked_channels`` point at the copied
    layers. The activations that the last statistics pass left in the layers are
    not copied: they are large, may be non-leaf tensors, and are never read again.

    Returns
    -------
    Network
        the copy
    """
    left_out = {
        id(module.__dict__[name]): None
        for module in network.model.modules() for name in CACHED_ACTIVATIONS
        if torch.is_tensor(module.__dict__.get(name))
    }
    copied = Network(*copy.deepcopy(tuple(network), left_out))
    rebind_safe_forwards(copied.model)
    return copied


class GrowthInputs(NamedTuple):
    """What a growth event reads besides the network and the options (see ``grow_once``)."""

    #: Number of the event, and the 0-based epoch it follows.
    event: int
    epoch: int
    statistics: list[tuple[torch.Tensor, torch.Tensor]]
    scoring: list[tuple[torch.Tensor, torch.Tensor]]
    survival_probe: torch.Tensor
    amplitudes: tuple[float, ...]
    forced_index: int | None
    held_out: list[tuple[torch.Tensor, torch.Tensor]] | None
    test: list[tuple[torch.Tensor, torch.Tensor]] | None
    #: Images on which the new neurons' state is logged.
    neuron_probe: torch.Tensor
    #: Test loss and accuracy before the event.
    test_before: tuple[float, float]
    #: New neurons of ``--growth-amounts``.
    amount: int | None = None
    #: New neurons that each layer would get, for a choice at equal cost.
    amounts: tuple[int, ...] | None = None


def refreshed_scores(
    network: Network, arguments: argparse.Namespace, data: dict[str, torch.Tensor], inputs: GrowthInputs
) -> dict[str, Any]:
    """The scores of a growth step if the BatchNorm statistics were re-estimated first, computed on a copy.

    The step itself computes them in eval mode with the running averages, which lag behind the weights. Here, every
    BatchNorm's statistics are first replaced by their average over ``--refreshed-scores`` training batches, drawn from
    a random stream of the step's own. Everything else is the step's: weights, statistics batches, numbers of channels
    and rule. The network, the images and the random streams of the run are left as they are.

    Returns
    -------
    dict[str, Any]
        ``equal_cost_choice``'s record, with the number of ``batches``, and the eval-mode loss before growth on the
        scoring batches (``loss_before_eval``), to compare with the step's own
    """
    device, started = data["train_x"].device, time.time()
    dtype = torch.float64 if arguments.update_dtype == "float64" else torch.float32
    reset_peak_memory(device)
    with preserved_random_state(device):
        model = copy_network(network).model
        recalibrate_batch_norms(model, data, arguments.refreshed_scores, arguments.batch_size,
                                REFRESH_STREAM + 100 * arguments.seed + inputs.event, device)
        model.set_growing_layers(scheduling_method="all")
        with growth_mode(model, arguments.scoring):
            loss_before = mean_loss(model, inputs.scoring, extended=False)
            collect_growth_statistics(model, inputs.statistics)
            model.compute_optimal_updates(
                maximum_added_neurons=max(inputs.amounts), statistical_threshold=arguments.statistical_threshold,
                dtype=dtype, collect_spectra=True)
            found = equal_cost_choice(model, arguments.select_by, inputs.amounts)
    peak = peak_memory_gib(device)
    # The copy is reference cycles, with over 1 GiB of statistics and activations at the real widths.
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return found | {"batches": arguments.refreshed_scores, "loss_before_eval": loss_before,
                    "peak_memory_gib": peak, "seconds": time.time() - started}


def grow_network(
    network: Network,
    arguments: argparse.Namespace,
    data: dict[str, torch.Tensor],
    inputs: GrowthInputs,
    neurons_only: bool = False,
) -> dict[str, Any]:
    """One growth event with its bookkeeping: tracked channels, neuron states and test loss.

    The network is grown in place. ``neuron_steps`` is in the record, empty, if
    the new neurons are to be followed through training.

    Returns
    -------
    dict[str, Any]
        ``grow_once``'s record, completed
    """
    model, tracked_channels, pair_counts = network
    device = data["train_x"].device
    # The statistics and scoring batches are copies, so the training
    # images can leave the GPU while growth needs the memory.
    data["train_x"] = data["train_x"].cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    growth_record, grown_layer = grow_once(
        model, arguments, inputs.statistics, inputs.scoring,
        inputs.survival_probe, inputs.amplitudes, inputs.forced_index, tracked_channels,
        inputs.held_out, inputs.test, pair_counts, neurons_only, inputs.amount, inputs.amounts,
    )
    data["train_x"] = data["train_x"].to(device)
    if "channel_range" in growth_record:
        tracked_channels.append((inputs.event, grown_layer, *growth_record["channel_range"]))
        if growth_record.get("install", "single") != "single":
            pair_counts[inputs.event] = growth_record["neurons"]
    if arguments.pair_records and "channel_range" in growth_record:
        growth_record["neurons_installed"] = new_neuron_states(
            model, tracked_channels[-1:], pair_counts, inputs.neuron_probe
        )[0]
        growth_record["neuron_steps"] = []
    # The state right after growth (after any floor or protection);
    # epoch_record["channels"] is the state just before it.
    growth_record["channels_after_growth"] = [
        {"event": tracked_event,
         **(channel_state(tracked_layer, start, end, pair_counts.get(tracked_event)) or {})}
        for tracked_event, tracked_layer, start, end in tracked_channels
    ]
    growth_record["epoch"] = inputs.epoch + 1
    growth_record["peak_memory_gib"] = peak_memory_gib(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    test_after, accuracy_after = evaluate(
        model, data, arguments.limit_test_batches, arguments.eval_batch_size
    )
    growth_record.update(
        test_loss_before=inputs.test_before[0], test_accuracy_before=inputs.test_before[1],
        test_loss_after=test_after, test_accuracy_after=accuracy_after,
    )
    return growth_record


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


class StepResult(NamedTuple):
    """One optimizer step: the minibatch loss before it, correct predictions, and the labels."""

    loss: float
    correct: int
    labels: torch.Tensor


class EpochTotals:
    """Sums over an epoch's steps."""

    def __init__(self) -> None:
        self.loss, self.correct, self.count = 0.0, 0, 0

    def add(self, result: StepResult) -> None:
        """Count one step."""
        number = result.labels.shape[0]
        self.loss += result.loss * number
        self.correct += result.correct
        self.count += number


def training_steps(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    learning_rate: float,
    epoch: int,
) -> Iterator[StepResult]:
    """One epoch of training, one step at a time.

    Sets the learning rate (times a parameter group's ``lr_scale``, if it has
    one) and training mode first. What runs between two steps must leave the
    model in training mode, as ``growth_mode`` does and ``evaluate`` does not.

    Yields
    ------
    StepResult
        after every optimizer step

    Raises
    ------
    RuntimeError
        if the model is not in training mode at a step
    FloatingPointError
        if a loss is not finite
    """
    for group in optimizer.param_groups:
        group["lr"] = learning_rate * group.get("lr_scale", 1.0)
    model.train()
    for inputs, labels in batches:
        if not model.training:
            raise RuntimeError(f"a training step in eval mode at epoch {epoch + 1}")
        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = F.cross_entropy(outputs, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite training loss at epoch {epoch + 1}")
        loss.backward()
        optimizer.step()
        yield StepResult(loss.item(), (outputs.argmax(1) == labels).sum().item(), labels)


def warmed_up(
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    steps_before: int,
    warmup_steps: int,
    used_rates: list[float],
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """The batches of an epoch, for ``training_steps``, with the learning rate of a warm-up at every step.

    Step ``n`` of the run, counted from 1 with ``steps_before`` steps before this epoch, uses the learning rate that
    ``training_steps`` has set for the epoch times ``n / warmup_steps``, and exactly that rate from step
    ``warmup_steps`` on. ``used_rates`` receives the rate of every step, read after it.

    Yields
    ------
    tuple[torch.Tensor, torch.Tensor]
        images and labels
    """
    rates = [group["lr"] for group in optimizer.param_groups]
    for step, batch in enumerate(batches, start=steps_before + 1):
        for group, rate in zip(optimizer.param_groups, rates, strict=True):
            group["lr"] = rate * min(step / warmup_steps, 1.0)
        yield batch
        used_rates.append(optimizer.param_groups[0]["lr"])


def finish_epoch(
    network: Network,
    data: dict[str, torch.Tensor],
    arguments: argparse.Namespace,
    epoch: int,
    learning_rate: float,
    totals: EpochTotals,
    neuron_probe: torch.Tensor,
) -> dict[str, Any]:
    """Evaluate on the test images and describe the network, at the end of an epoch (0-based).

    Leaves the model in eval mode.

    Returns
    -------
    dict[str, Any]
        the epoch's record
    """
    model, tracked_channels, pair_counts = network
    test_loss, test_accuracy = evaluate(model, data, arguments.limit_test_batches, arguments.eval_batch_size)
    record = {
        "epoch": epoch + 1,
        "lr": learning_rate,
        "train_loss": totals.loss / totals.count,
        "train_accuracy": totals.correct / totals.count,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "parameters": count_parameters(model),
        "channels": [
            {"event": event, **(channel_state(layer, start, end, pair_counts.get(event)) or {})}
            for event, layer, start, end in tracked_channels
        ],
    }
    if arguments.pair_records:
        record["neurons"] = new_neuron_states(model, tracked_channels, pair_counts, neuron_probe)
    return record


def draw_statistics(
    data: dict[str, torch.Tensor], arguments: argparse.Namespace, generator: torch.Generator
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """The training batches of a growth event's statistics, split into smaller ones with ``--split-statistics``."""
    batches = list(itertools.islice(training_batches(data, arguments.batch_size, generator), arguments.stats_batches))
    if arguments.split_statistics is None:
        return batches
    return [part for images, labels in batches
            for part in zip(images.split(arguments.split_statistics), labels.split(arguments.split_statistics))]


def make_optimizer(model: nn.Module, arguments: argparse.Namespace, learning_rate: float) -> torch.optim.Optimizer:
    """A fresh optimizer over the current parameters.

    SGD's coupled weight decay and AdamW's decoupled one apply to every
    parameter, BatchNorm gains and biases included (one parameter group).

    Returns
    -------
    torch.optim.Optimizer
        SGD with Nesterov momentum, Adam, or AdamW
    """
    if arguments.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9,
                               nesterov=True, weight_decay=arguments.weight_decay)
    if arguments.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=learning_rate,
                                 weight_decay=arguments.adamw_weight_decay)
    return torch.optim.Adam(model.parameters(), lr=learning_rate)


def optimizer_steps(optimizer: torch.optim.Optimizer) -> list[int]:
    """The different numbers of steps that Adam has taken on its parameters since it started."""
    return sorted({int(state["step"]) for state in optimizer.state.values()})


def optimizer_state_by_name(
    model: nn.Module, optimizer: torch.optim.Optimizer
) -> dict[str, tuple[tuple[int, ...], dict[str, Any]]]:
    """The optimizer state of every parameter that has one, keyed by parameter name.

    Growth replaces parameters by new tensors under the same names, so the name
    is what links a parameter before and after growth.

    Returns
    -------
    dict[str, tuple[tuple[int, ...], dict[str, Any]]]
        shape of the parameter and its state, per name
    """
    return {
        name: (tuple(parameter.shape), optimizer.state[parameter])
        for name, parameter in model.named_parameters()
        if parameter in optimizer.state and optimizer.state[parameter]
    }


def carry_optimizer_state(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    saved: dict[str, tuple[tuple[int, ...], dict[str, Any]]],
) -> dict[str, int]:
    """Give a fresh optimizer the state saved before growth.

    A parameter of unchanged shape gets its state back. A grown parameter keeps
    its old entries, which growth appends to, in the leading slice of every
    per-entry state tensor. Its new entries start with a zero first moment
    (``exp_avg``, ``momentum_buffer``) and, for Adam, a second moment
    (``exp_avg_sq``) equal to the mean of the tensor's old entries: Adam's step
    count is shared by the whole tensor, so a zero second moment would give new
    entries steps several times the learning rate for hundreds of steps. A
    parameter with no saved state (one that was empty before growth) starts fresh.

    Returns
    -------
    dict[str, int]
        how many parameters were ``kept``, ``extended`` and ``fresh``

    Raises
    ------
    ValueError
        if a parameter shrank or changed its number of dimensions
    """
    counts = {"kept": 0, "extended": 0, "fresh": 0}
    for name, parameter in model.named_parameters():
        entry = saved.get(name)
        if entry is None:
            counts["fresh"] += 1
            continue
        old_shape, old_state = entry
        new_shape = tuple(parameter.shape)
        if new_shape == old_shape:
            optimizer.state[parameter] = {
                key: value.clone() if torch.is_tensor(value) else value
                for key, value in old_state.items()
            }
            counts["kept"] += 1
            continue
        if len(new_shape) != len(old_shape) or any(n < o for n, o in zip(new_shape, old_shape)):
            raise ValueError(f"{name}: cannot carry state from {old_shape} to {new_shape}")
        old_slice = tuple(slice(0, size) for size in old_shape)
        state: dict[str, Any] = {}
        for key, value in old_state.items():
            if torch.is_tensor(value) and tuple(value.shape) == old_shape:
                fill = value.mean().item() if key == "exp_avg_sq" and value.numel() > 0 else 0.0
                extended = torch.full(new_shape, fill, dtype=value.dtype, device=value.device)
                extended[old_slice] = value
                state[key] = extended
            else:
                state[key] = value.clone() if torch.is_tensor(value) else value
        optimizer.state[parameter] = state
        counts["extended"] += 1
    return counts


def cosine_learning_rate(base: float, epoch: int, epochs: int) -> float:
    """Cosine schedule value at the start of ``epoch`` (0-based)."""
    return base * 0.5 * (1.0 + math.cos(math.pi * epoch / epochs))


def finite_or_none(value: Any) -> Any:
    """Replace non-finite floats by None, recursively, so the JSON stays strict."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: finite_or_none(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_or_none(item) for item in value]
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write strict JSON atomically (non-finite floats become null)."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(finite_or_none(payload), indent=1, allow_nan=False))
    temporary.replace(path)


def reset_peak_memory(device: torch.device) -> None:
    """Reset the CUDA peak-memory counter (no-op off CUDA)."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory_gib(device: torch.device) -> float | None:
    """Peak CUDA memory allocated since the last reset, in GiB (None off CUDA)."""
    if device.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated(device) / 2**30


class Terminated(Exception):
    """Raised by the SIGTERM handler (Slurm time limit, cancellation, preemption)."""


class UnfitEvent(Exception):
    """The branch event has no growth of the kind that ``--branch-set`` studies. Known before any arm is trained."""


def raise_terminated(signal_number: int, _frame: Any) -> None:
    """SIGTERM handler: unwind so the run records status ``killed``.

    Raises
    ------
    Terminated
        always
    """
    raise Terminated(f"received signal {signal_number}")


def gpu_driver() -> str | None:
    """Version of the NVIDIA driver, None if ``nvidia-smi`` does not give it."""
    command = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
    try:
        output = subprocess.run(command, capture_output=True, text=True, timeout=60, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return next(iter(output.split()), None)


def environment_record(device: torch.device) -> dict[str, Any]:
    """Hardware and software of the run."""
    import gromo

    cuda = device.type == "cuda"
    return {
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "gromo_file": gromo.__file__,
        "gromo_sha": os.environ.get("MARGARET_SHA"),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if cuda else None,
        "gpu_uuid": str(getattr(torch.cuda.get_device_properties(device), "uuid", None)) if cuda else None,
        "driver": gpu_driver() if cuda else None,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
    }


def resolve_forced_layers(
    arguments: argparse.Namespace,
) -> tuple[list[int] | None, dict[str, Any] | None]:
    """Layer sequence to replay, from ``--force-layers`` or ``--force-from-run``.

    Returns
    -------
    tuple[list[int] | None, dict[str, Any] | None]
        layer index per growth event (None: free choice), and where it came from

    Raises
    ------
    ValueError
        if the source run is missing, unfinished, or ``--force-source-dir`` is unset
    """
    if arguments.force_layers is not None:
        return [int(index) for index in arguments.force_layers.split(",")], {"layers": "command line"}
    if arguments.force_from_run is None:
        return None, None
    if arguments.force_source_dir is None:
        raise ValueError("--force-from-run needs --force-source-dir")
    path = Path(arguments.force_source_dir) / f"{arguments.force_from_run}.json"
    if not path.exists():
        raise ValueError(f"no source run {path}")
    source = json.loads(path.read_text())
    if source.get("status") != "done":
        raise ValueError(f"source run {path} has status {source.get('status')}")
    layers = [int(event["layer_index"]) for event in source["growth"]]
    return layers, {
        "path": str(path),
        "run": source["run"],
        "gpu": source["environment"]["gpu"],
        "gromo_sha": source["environment"]["gromo_sha"],
        "final_accuracy": source["final_test"]["accuracy"],
    }


@torch.no_grad()
def recalibrate_batch_norms(
    model: nn.Module,
    data: dict[str, torch.Tensor],
    batches: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> None:
    """Re-estimate every BatchNorm's running statistics from training batches.

    Each norm's statistics are reset and replaced by their plain average over
    ``batches`` augmented training batches (momentum ``None``), drawn from a
    generator of their own so that every call sees the same batches.
    """
    norms = batch_norms(model)
    momenta = [norm.momentum for norm in norms]
    for norm in norms:
        norm.reset_running_stats()
        norm.momentum = None
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    model.train()
    for inputs, _labels in itertools.islice(training_batches(data, batch_size, generator), batches):
        model(inputs)
    for norm, momentum in zip(norms, momenta):
        norm.momentum = momentum
    model.eval()


@torch.no_grad()
def final_ablation(
    model: nn.Module,
    data: dict[str, torch.Tensor],
    tracked_channels: list[tuple[int, nn.Module, int, int]],
    growth_records: list[dict[str, Any]],
    arguments: argparse.Namespace,
    final_test: dict[str, float],
    device: torch.device,
    pair_counts: dict[int, int] | None = None,
) -> dict[str, Any]:
    """Test accuracy with the channels of growth events removed.

    A tracked event's channels are removed by zeroing their outgoing weights
    (their columns in the second layer, which has no bias), so they no longer
    reach the block's output. Each event alone, then groups: first installs,
    all regrowths, and the regrowths with identity init and no gain raised by a
    floor ("tiny"), with a raised gain ("floored"), or without identity init
    ("baseline"). Each is evaluated twice: with the running statistics as
    trained ("raw"), and after re-estimating every BatchNorm's statistics on
    ``--ablation-recalibration-batches`` training batches ("recalibrated"; the
    reference for it is the intact network recalibrated the same way). Openings of
    ``--open-layers`` count as events without identity init. Zeroed
    weights and all buffers are restored after each, and the intact network
    is evaluated again at the end, which must give ``final_test`` exactly.

    With ``pair_counts`` (event to number of pairs), also ``pair_halves``: each
    pair event with its first halves removed, then its second halves, and all
    pair events with one half of every pair removed: the first, the second, the
    less active and the more active one (on a probe batch of test images; which
    half is the first is the SVD's arbitrary choice).

    Returns
    -------
    dict[str, Any]
        reference accuracies and losses, one entry per event and per group,
        and the final check

    Raises
    ------
    RuntimeError
        if the network after the ablations does not reproduce ``final_test``
    """
    started = time.time()
    saved_buffers = [(buffer, buffer.detach().clone()) for buffer in model.buffers()]

    def restore_buffers() -> None:
        for buffer, value in saved_buffers:
            buffer.copy_(value)

    def evaluate_both() -> dict[str, float]:
        loss, accuracy = evaluate(model, data, None, arguments.eval_batch_size)
        recalibrate_batch_norms(
            model, data, arguments.ablation_recalibration_batches, arguments.batch_size,
            20_000 + arguments.seed, device,
        )
        recalibrated_loss, recalibrated_accuracy = evaluate(model, data, None, arguments.eval_batch_size)
        restore_buffers()
        return {"loss": loss, "accuracy": accuracy, "recalibrated_loss": recalibrated_loss,
                "recalibrated_accuracy": recalibrated_accuracy}

    def ablate(events: list[int]) -> dict[str, Any]:
        members = [entry for entry in tracked_channels if entry[0] in events]
        saved = [(layer, start, end, layer.weight.detach()[:, start:end].clone())
                 for _event, layer, start, end in members]
        for layer, start, end, _value in saved:
            layer.weight[:, start:end] = 0.0
        result = evaluate_both()
        for layer, start, end, value in saved:
            layer.weight[:, start:end] = value
        result["events"] = events
        result["channels"] = sum(end - start for _layer, start, end, _value in saved)
        return result

    record: dict[str, Any] = {
        "recalibration_batches": arguments.ablation_recalibration_batches,
        "reference": evaluate_both(),
    }
    record["events"] = [ablate([event]) for event, _layer, _start, _end in tracked_channels]

    def kind(event: int, start: int) -> str:
        growth = growth_records[event]
        if start == 0:
            return "first"
        if not growth.get("identity_init"):
            return "baseline"
        floor = growth.get("gain_floor")
        return "floored" if floor is not None and floor.get("raised", 0) > 0 else "tiny"

    kinds = {event: kind(event, start) for event, _layer, start, _end in tracked_channels}
    groups = {
        "first_installs": [e for e, k in kinds.items() if k == "first"],
        "regrowths": [e for e, k in kinds.items() if k != "first"],
        "regrowths_tiny": [e for e, k in kinds.items() if k == "tiny"],
        "regrowths_floored": [e for e, k in kinds.items() if k == "floored"],
        "regrowths_baseline": [e for e, k in kinds.items() if k == "baseline"],
    }
    record["groups"] = {}
    for group, events in groups.items():
        if not events:
            continue
        same = next((other for other, result in record["groups"].items() if result["events"] == events), None)
        record["groups"][group] = {"same_as": same, "events": events} if same else ablate(events)
    if pair_counts:
        def ablate_channels(removed: list[tuple[nn.Module, list[int]]]) -> dict[str, Any]:
            saved = [(layer, channels, layer.weight.detach()[:, channels].clone()) for layer, channels in removed]
            for layer, channels, _value in saved:
                layer.weight[:, channels] = 0.0
            result = evaluate_both()
            for layer, channels, value in saved:
                layer.weight[:, channels] = value
            return result | {"channels": sum(len(channels) for _layer, channels, _value in saved)}

        paired = [entry for entry in tracked_channels if entry[0] in pair_counts]
        states = new_neuron_states(model, paired, pair_counts, data["test_x"][: arguments.scoring_batch_size])
        halves: dict[str, list[tuple[nn.Module, list[int]]]] = {
            "first": [], "second": [], "less_active": [], "more_active": []
        }
        for (event, layer, start, _end), state in zip(paired, states):
            count = pair_counts[event]
            pairs = list(zip(range(start, start + count), range(start + count, start + 2 * count)))
            first_less = [f <= s for f, s in zip(state["active_first"], state["active_second"])]
            halves["first"].append((layer, [f for f, _s in pairs]))
            halves["second"].append((layer, [s for _f, s in pairs]))
            halves["less_active"].append((layer, [f if less else s for (f, s), less in zip(pairs, first_less)]))
            halves["more_active"].append((layer, [s if less else f for (f, s), less in zip(pairs, first_less)]))
        record["pair_halves"] = {
            "events": [
                {"event": entry[0], "first": ablate_channels([halves["first"][position]]),
                 "second": ablate_channels([halves["second"][position]])}
                for position, entry in enumerate(paired)
            ],
            "all": {name: ablate_channels(removed) for name, removed in halves.items()},
        }
    check_loss, check_accuracy = evaluate(model, data, None, arguments.eval_batch_size)
    record["check"] = {"loss": check_loss, "accuracy": check_accuracy}
    record["seconds"] = time.time() - started
    if check_loss != final_test["loss"] or check_accuracy != final_test["accuracy"]:
        raise RuntimeError(f"final ablation: the network changed ({record['check']} != {final_test})")
    return record


# ---------------------------------------------------------------------------
# Branching runs
# ---------------------------------------------------------------------------


class UpdateDirection(NamedTuple):
    """TINY's update ``dW`` of the grown block's existing outgoing weights, in double precision."""

    #: The existing weights before the event, ``W_0``.
    start: torch.Tensor
    #: ``dW`` as the default install applies it.
    delta: torch.Tensor
    #: ``dW`` minus its projection on ``W_0``.
    orthogonal: torch.Tensor
    #: ``dW`` solved with train-mode statistics, None if that search chose amplitude 0.
    trained: torch.Tensor | None


class BranchPoint(NamedTuple):
    """What the arms of a branch share. No arm may change any of it (``shared_digests``)."""

    arguments: argparse.Namespace
    data: dict[str, torch.Tensor]
    inputs: GrowthInputs
    base_lr: float
    #: The network just before the event.
    snapshot: Network
    #: Optimizer state just before the event, by parameter name.
    saved_state: dict[str, tuple[tuple[int, ...], dict[str, Any]]]
    #: State of the training generator, after the event's own draws.
    generator_state: torch.Tensor
    #: Fixed batches the arms are measured on: ``scoring``, ``train_probe`` and ``test_probe``.
    probes: dict[str, list[tuple[torch.Tensor, torch.Tensor]]]
    #: Steps after which the arms are measured.
    marks: tuple[int, ...]
    #: Those after which BatchNorm is also recalibrated.
    recalibration_marks: tuple[int, ...]
    #: The networks right after each install (``install_networks`` fills it).
    installed: dict[str, Network]
    #: Name of the second layer of the default install's block, and its width before the event.
    layer: str = ""
    width: int = 0
    direction: UpdateDirection | None = None

    @property
    def device(self) -> torch.device:
        """Where the arms train."""
        return self.data["train_x"].device


def branch_arms(arguments: argparse.Namespace) -> dict[str, BranchArm]:
    """The arms of ``--branch-set``, in the order they run (the default install with a reset last)."""
    skipped = branch_skips(arguments)
    return {name: arm for name, arm in BRANCH_ARMS[arguments.branch_set].items()
            if name not in skipped and (name != BRANCH_CANARY_ARM or arguments.branch_canary)}


def with_options(arguments: argparse.Namespace, **changes: Any) -> argparse.Namespace:
    """A copy of the options with some of them changed."""
    return argparse.Namespace(**(vars(arguments) | changes))


def digest(tensors: Iterable[torch.Tensor]) -> str:
    """SHA-1 of the shapes and bytes of ``tensors``, in order."""
    result = hashlib.sha1()
    for tensor in tensors:
        result.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        result.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def network_digests(network: Network) -> dict[str, str]:
    """Digests of a network's parameters and of its buffers."""
    return {"parameters": digest(network.model.parameters()), "buffers": digest(network.model.buffers())}


def global_random_state(device: torch.device) -> list[torch.Tensor]:
    """States of the global CPU and CUDA generators."""
    states = [torch.get_rng_state()]
    return states + [torch.cuda.get_rng_state(device)] if device.type == "cuda" else states


@contextlib.contextmanager
def preserved_random_state(device: torch.device) -> Iterator[None]:
    """Restore the global generators on exit: growth draws from them when it builds layers.

    Yields
    ------
    None
    """
    states = global_random_state(device)
    try:
        yield
    finally:
        torch.set_rng_state(states[0])
        if device.type == "cuda":
            torch.cuda.set_rng_state(states[1], device)


def shared_digests(
    point: BranchPoint, original: Network, generators: Mapping[str, torch.Generator]
) -> dict[str, str]:
    """Digests of everything the arms share, the original network and every generator included."""
    def batches(pairs: Iterable[tuple[torch.Tensor, torch.Tensor]]) -> str:
        """Digest of a list of batches."""
        return digest(tensor for pair in pairs for tensor in pair)

    networks = {"original": original, "snapshot": point.snapshot,
                **{f"installed_{name}": network for name, network in point.installed.items()}}
    states = {f"generator_{name}": digest([generator.get_state()]) for name, generator in generators.items()}
    direction = point.direction
    saved = (value for _name, (_shape, state) in sorted(point.saved_state.items())
             for _key, value in sorted(state.items()) if torch.is_tensor(value))
    return {
        **{name: digest(itertools.chain(network.model.parameters(), network.model.buffers()))
           for name, network in networks.items()},
        **{f"probe_{name}": batches(probe) for name, probe in point.probes.items()},
        **states,
        "generator_arms": digest([point.generator_state]),
        "generator_global": digest(global_random_state(point.device)),
        "statistics": batches(point.inputs.statistics),
        "survival_probe": digest([point.inputs.survival_probe]),
        "test": digest([point.data["test_x"], point.data["test_y"]]),
        "optimizer_state": digest(saved),
        "direction": digest([] if direction is None else [t for t in direction if t is not None]),
    }


def generator_from(state: torch.Tensor, device: torch.device) -> torch.Generator:
    """A new generator that continues from ``state``."""
    generator = torch.Generator(device=device)
    generator.set_state(state)
    return generator


def release_activations(model: nn.Module) -> None:
    """Drop the activations that the last statistics pass left in a network (the next pass stores new ones)."""
    for module in model.modules():
        for name in CACHED_ACTIVATIONS:
            if torch.is_tensor(module.__dict__.get(name)):
                setattr(module, name, None)


def grow_branch_network(
    point: BranchPoint, forced_index: int | None, neurons_only: bool = False, **options: Any
) -> tuple[Network, dict[str, Any]]:
    """Grow a copy of the snapshot, with some options changed.

    Returns
    -------
    tuple[Network, dict[str, Any]]
        the grown copy and its growth record
    """
    network = copy_network(point.snapshot)
    with preserved_random_state(point.device):
        record = grow_network(network, with_options(point.arguments, **options), point.data,
                              point.inputs._replace(forced_index=forced_index), neurons_only)
    release_activations(network.model)
    return network, record


def best_empty_block(network: Network, record: Mapping[str, Any]) -> int:
    """Index of the best-scored growing layer that has no channel yet, by the scores that chose the default layer.

    Raises
    ------
    ValueError
        if every block already has channels
    """
    scores = (record.get("capped_selection") or {}).get("scores") or record["first_order_improvements"]
    empty = [index for index, layer in enumerate(network.model._growing_layers)
             if growth_target(layer)[1].weight.shape[1] == 0]
    if not empty:
        raise ValueError("no empty block at the branch event")
    return max(empty, key=scores.__getitem__)


def install_networks(
    point: BranchPoint, kinds: list[str], installs: dict[str, Any], save: Callable[[], None]
) -> BranchPoint:
    """Grow the snapshot once per kind of install, the default first, into ``point.installed``.

    ``installs`` receives the growth records. Every install but ``empty`` must
    grow the default's block.

    Returns
    -------
    BranchPoint
        the branch point, with the default's block

    Raises
    ------
    UnfitEvent
        if the default install was rejected, or its block does not fit
        ``--branch-set``
    ValueError
        if another install was rejected or grew another block
    """
    half = max(1, point.arguments.max_added_neurons // 2)
    options: dict[str, dict[str, Any]] = {
        "single": {}, "own": {},
        "pair": {"max_added_neurons": half, "pair_install": True},
        "half": {"max_added_neurons": half, "pair_install": True, "pair_control_half": True},
        "empty": {},
    }
    if {"pair", "half"} & set(kinds):
        require_no_dropout(point.snapshot.model)
    for kind in sorted(kinds, key=lambda name: name != "single"):
        forced_index = point.inputs.forced_index
        if kind == "empty":
            forced_index = best_empty_block(point.installed["single"], installs["single"])
        network, record = grow_branch_network(point, forced_index, kind == "own", **options[kind])
        installs[kind] = record
        if kind == "single":
            save()
            if record["rejected"]:
                raise UnfitEvent("the default install was rejected: nothing to branch on")
            grown = network.tracked_channels[-1][1]
            layer = next(name for name, module in network.model.named_modules() if module is grown)
            width = int(point.snapshot.model.get_submodule(layer).weight.shape[1])
            point = point._replace(layer=layer, width=width)
            if (point.width == 0) != (point.arguments.branch_set == "first"):
                raise UnfitEvent(f"--branch-set {point.arguments.branch_set}: the event grew a block "
                                 f"of width {point.width}")
        elif kind != "empty" and record["layer_index"] != installs["single"]["layer_index"]:
            raise ValueError(f"the {kind} install grew layer {record['layer_index']}")
        elif record["rejected"] and kind in ("pair", "half", "empty"):
            raise ValueError(f"the {kind} install was rejected")
        record["network"] = network_digests(network) | {"existing_columns": existing_columns_digest(point, network)}
        point.installed[kind] = network
        save()
    return point


def existing_layer(point: BranchPoint, network: Network) -> nn.Module:
    """The second layer of the default install's block, in a copy of the network."""
    return network.model.get_submodule(point.layer)


def existing_columns_digest(point: BranchPoint, network: Network) -> str:
    """Digest of the outgoing weights of the channels that the default's block had before the event."""
    return digest([existing_layer(point, network).weight[:, : point.width]])


def cosine(first: torch.Tensor, second: torch.Tensor) -> float | None:
    """Cosine between two tensors, None if one of them is zero."""
    size = first.norm() * second.norm()
    return ((first * second).sum() / size).item() if size > 0 else None


def update_direction(point: BranchPoint, layer_index: int) -> tuple[UpdateDirection, dict[str, Any]]:
    """``dW`` of the default install, and the one TINY solves with train-mode statistics on the same block.

    ``layer_index`` is that block.

    Returns
    -------
    tuple[UpdateDirection, dict[str, Any]]
        the directions, and their sizes and cosines
    """
    def columns(network: Network) -> torch.Tensor:
        return existing_layer(point, network).weight.detach()[:, : point.width].double()

    start = columns(point.snapshot)
    delta = columns(point.installed["single"]) - start
    orthogonal = delta - start * ((delta * start).sum() / start.square().sum())
    network, record = grow_branch_network(point, layer_index, scoring="train", pair_records=False)
    trained = None if record["rejected"] else columns(network) - start
    summary = {
        "norm": delta.norm().item(), "start_norm": start.norm().item(), "cosine_start": cosine(delta, start),
        "trained_norm": None if trained is None else trained.norm().item(),
        "trained_amplitude": record["amplitude"],
        "cosine_trained": None if trained is None else cosine(delta, trained),
    }
    return UpdateDirection(start, delta, orthogonal, trained), summary


def projection(change: torch.Tensor, direction: torch.Tensor) -> float:
    """Share of ``direction`` that ``change`` contains: ``<change, direction> / ||direction||^2``."""
    return ((change * direction).sum() / direction.square().sum()).item()


@torch.no_grad()
def arm_network(point: BranchPoint, arm: BranchArm) -> Network:
    """The network an arm starts from: a copy, spliced from the snapshot and an installed network.

    Growth changes the existing weights only by adding ``dW`` to the grown
    block's outgoing weights, and otherwise appends entries. So ``dw`` is the
    snapshot with the installed network's existing columns, and ``neurons`` the
    installed network with the snapshot's.

    Returns
    -------
    Network
        a network that shares no tensor with the branch point
    """
    if arm.action == "none":
        return copy_network(point.snapshot)
    installed = point.installed[arm.install]
    if arm.action == "full":
        return copy_network(installed)
    receiver, donor = (point.snapshot, installed) if arm.action == "dw" else (installed, point.snapshot)
    network = copy_network(receiver)
    columns = existing_layer(point, donor).weight[:, : point.width]
    existing_layer(point, network).weight[:, : point.width] = columns
    return network


def arm_optimizer(
    point: BranchPoint, arm: BranchArm, network: Network
) -> tuple[torch.optim.Optimizer, dict[str, int] | None]:
    """The optimizer of an arm: fresh (``reset``), or with the state saved before the event (``keep``).

    With ``column_lr_scale``, the outgoing weights of the grown block form their
    own parameter group, whose learning rate is that multiple of the others'.

    Returns
    -------
    tuple[torch.optim.Optimizer, dict[str, int] | None]
        the optimizer, and ``carry_optimizer_state``'s counts

    Raises
    ------
    ValueError
        if a scaled group would hold weights that existed before the event
    """
    learning_rate = cosine_learning_rate(point.base_lr, point.inputs.epoch, point.arguments.epochs)
    if arm.column_lr_scale is None:
        optimizer = make_optimizer(network.model, point.arguments, learning_rate)
    else:
        if point.width != 0:
            raise ValueError("a learning rate for the new columns alone needs a block that was empty")
        columns = existing_layer(point, network).weight
        others = [parameter for parameter in network.model.parameters() if parameter is not columns]
        optimizer = torch.optim.Adam(
            [{"params": others}, {"params": [columns], "lr_scale": arm.column_lr_scale}], lr=learning_rate
        )
    if arm.mode != "keep":
        return optimizer, None
    return optimizer, carry_optimizer_state(network.model, optimizer, point.saved_state)


def probe_losses(
    model: nn.Module,
    probes: Mapping[str, list[tuple[torch.Tensor, torch.Tensor]]],
    modes: Mapping[str, tuple[str, ...]],
) -> dict[str, float]:
    """Mean loss on each probe, in each of its modes. Changes neither the network nor its mode."""
    losses = {}
    for name, batches in probes.items():
        for mode in modes[name]:
            with growth_mode(model, mode):
                losses[f"{name}_{mode}"] = mean_loss(model, batches, extended=False)
    return losses


@torch.no_grad()
def recalibrated_losses(model: nn.Module, point: BranchPoint) -> dict[str, float]:
    """Eval-mode probe losses after re-estimating the BatchNorm statistics, which are then put back."""
    was_training = model.training
    saved = [(buffer, buffer.detach().clone()) for buffer in model.buffers()]
    recalibrate_batch_norms(
        model, point.data, point.arguments.ablation_recalibration_batches, point.arguments.batch_size,
        50_000 + point.arguments.seed, point.device,
    )
    losses = probe_losses(model, point.probes, dict.fromkeys(point.probes, ("eval",)))
    for buffer, value in saved:
        buffer.copy_(value)
    model.train(was_training)
    return losses


@torch.no_grad()
def residual_values(point: BranchPoint, network: Network, loss: float) -> dict[str, float]:
    """What adding ``a dW`` to the current weights would still gain, for each ``a`` of ``BRANCH_VALUE_AMPLITUDES``.

    ``loss`` is the train-mode loss on the train probe with the current weights,
    which are put back.

    Returns
    -------
    dict[str, float]
        ``loss`` minus the loss with ``a dW`` added, by ``a``
    """
    weight = existing_layer(point, network).weight
    saved = weight[:, : point.width].clone()
    gains = {}
    for amplitude in BRANCH_VALUE_AMPLITUDES:
        weight[:, : point.width] = (saved.double() + amplitude * point.direction.delta).to(weight.dtype)
        moved = probe_losses(network.model, {"train_probe": point.probes["train_probe"]}, {"train_probe": ("train",)})
        gains[f"{amplitude:g}"] = loss - moved["train_probe_train"]
    weight[:, : point.width] = saved
    return gains


class ArmMeter:
    """Measures one arm: the new channels against their installed values, the probes, and the share of ``dW``."""

    def __init__(self, point: BranchPoint, name: str, arm: BranchArm, network: Network) -> None:
        self.point, self.arm, self.network = point, arm, network
        self.values = name in BRANCH_VALUE_ARMS
        tracked = network.tracked_channels[-1:]
        #: The channels that the event installed, as one ``tracked_channels`` entry (none for ``dw`` and ``none``).
        self.new = tracked if tracked and tracked[0][0] == point.inputs.event else []
        self.installed = self.new_weights()

    def new_weights(self) -> dict[str, list[torch.Tensor]]:
        """Copies of the new channels' input rows and output columns, per half for pairs."""
        weights: dict[str, list[torch.Tensor]] = {}
        for event, layer, start, end in self.new:
            middle = start + self.network.pair_counts.get(event, end - start)
            halves = [half for half in (slice(start, middle), slice(middle, end)) if half.start < half.stop]
            weights["rows"] = [layer.previous_module.weight.detach()[half].double() for half in halves]
            weights["columns"] = [layer.weight.detach()[:, half].double() for half in halves]
        return weights

    def change(self) -> torch.Tensor:
        """Change of the grown block's existing outgoing weights since the snapshot."""
        weight = existing_layer(self.point, self.network).weight.detach()
        return weight[:, : self.point.width].double() - self.point.direction.start

    def measure(self, step: int) -> dict[str, Any]:
        """Everything logged at a mark. It changes nothing in the network and draws no shared random number.

        Returns
        -------
        dict[str, Any]
            the measurements after ``step`` optimizer steps
        """
        point, model = self.point, self.network.model
        record: dict[str, Any] = {"step": step, "losses": probe_losses(model, point.probes, BRANCH_PROBE_MODES)}
        for event, layer, start, end in self.new:
            record["channels"] = channel_state(layer, start, end, self.network.pair_counts.get(event))
            record["neurons"] = new_neuron_states(model, self.new, self.network.pair_counts,
                                                  point.inputs.neuron_probe)[0]
            record["moved"] = {
                name: [(now - installed).norm().item() for now, installed in zip(weights, self.installed[name])]
                for name, weights in self.new_weights().items()
            }
        if point.direction is not None:
            change, direction = self.change(), point.direction
            record["update"] = {
                "share": projection(change, direction.delta),
                "share_orthogonal": projection(change, direction.orthogonal),
                "size": (change.norm() / direction.delta.norm()).item(),
                "cosine": cosine(change, direction.delta),
                "cosine_trained": None if direction.trained is None else cosine(change, direction.trained),
            }
            if self.values:
                record["residual_values"] = residual_values(point, self.network, record["losses"]["train_probe_train"])
        if self.arm.mode != "frozen" and step in point.recalibration_marks:
            record["recalibrated"] = recalibrated_losses(model, point)
        return record


def next_selection(point: BranchPoint, network: Network, generator: torch.Generator) -> dict[str, Any]:
    """The block that the next growth event would choose, on a copy of the network and with nothing installed.

    ``generator`` is the arm's own, at the point where the protocol draws the
    next event's statistics batches. The only amplitude searched is 0, so the
    event is rejected.

    Returns
    -------
    dict[str, Any]
        the scores, their existing-weight parts and the chosen layer
    """
    arguments = point.arguments
    inputs = point.inputs._replace(
        forced_index=None, amplitudes=(0.0,), test=None,
        statistics=list(itertools.islice(training_batches(point.data, arguments.batch_size, generator),
                                         arguments.stats_batches)),
    )
    copied = copy_network(network)
    with preserved_random_state(point.device):
        record = grow_network(copied, with_options(arguments, pair_records=False), point.data, inputs)
    if not record["rejected"]:
        raise RuntimeError("the placement probe installed something")
    return {key: record[key] for key in ("capped_selection", "layer_index", "first_order_improvements",
                                         "parameter_update_decreases", "new_neuron_improvements") if key in record}


def frozen_steps(point: BranchPoint, network: Network, generator: torch.Generator) -> Iterator[int]:
    """Train-mode forward passes without optimizer steps: only the BatchNorm statistics move.

    Yields
    ------
    int
        number of passes so far
    """
    arguments = point.arguments
    limit = min(BRANCH_FROZEN_STEPS, arguments.limit_train_batches or BRANCH_FROZEN_STEPS)
    network.model.train()
    batches = training_batches(point.data, arguments.batch_size, generator, limit)
    for step, (inputs, _labels) in enumerate(batches, start=1):
        if not network.model.training:
            raise RuntimeError("a frozen arm left training mode")
        with torch.no_grad():
            network.model(inputs)
        yield step


def run_arm(point: BranchPoint, name: str, arm: BranchArm) -> dict[str, Any]:
    """Train one arm from the branch point to where the next growth event would begin.

    Returns
    -------
    dict[str, Any]
        the arm's record: every step's loss, correct predictions, label checksum
        and share of ``dW``; the measurements at the marks; the epoch records
    """
    started, arguments = time.time(), point.arguments
    reset_peak_memory(point.device)
    network = arm_network(point, arm)
    generator = generator_from(point.generator_state, point.device)
    meter = ArmMeter(point, name, arm, network)
    record: dict[str, Any] = {
        **arm._asdict(),
        "installed_channels": [list(entry[2:]) for entry in meter.new],
        "installed_norms": {key: [half.norm().item() for half in halves] for key, halves in meter.installed.items()},
        "start": network_digests(network) | {"existing_columns": existing_columns_digest(point, network)},
        "marks": [meter.measure(0)],
    }
    if arm.mode == "frozen":
        for step in frozen_steps(point, network, generator):
            if step in point.marks:
                record["marks"].append(meter.measure(step))
    else:
        optimizer, record["optimizer_state"] = arm_optimizer(point, arm, network)
        weights = torch.arange(1, arguments.batch_size + 1, device=point.device)
        steps: dict[str, list[Any]] = {"loss": [], "correct": [], "labels": []}
        if point.direction is not None:
            steps["share"] = []
        record.update(steps=steps, epochs=[])
        for epoch in range(point.inputs.epoch + 1, point.inputs.epoch + 1 + arguments.growth_every):
            learning_rate = cosine_learning_rate(point.base_lr, epoch, arguments.epochs)
            totals = EpochTotals()
            batches = training_batches(point.data, arguments.batch_size, generator, arguments.limit_train_batches)
            for result in training_steps(network.model, optimizer, batches, learning_rate, epoch):
                totals.add(result)
                steps["loss"].append(result.loss)
                steps["correct"].append(result.correct)
                steps["labels"].append(int((result.labels * weights).sum().item()))
                if point.direction is not None:
                    steps["share"].append(projection(meter.change(), point.direction.delta))
                if len(steps["loss"]) in point.marks:
                    record["marks"].append(meter.measure(len(steps["loss"])))
            record["epochs"].append(finish_epoch(network, point.data, arguments, epoch, learning_rate, totals,
                                                 point.inputs.neuron_probe))
        if name in BRANCH_SELECTION_ARMS and branch_probes_selection(arguments):
            record["next_selection"] = next_selection(point, network, generator)
    record["end"] = network_digests(network)
    record["seconds"], record["peak_memory_gib"] = time.time() - started, peak_memory_gib(point.device)
    return record


def branch_probes(
    data: dict[str, torch.Tensor], inputs: GrowthInputs, scoring_images: torch.Tensor, arguments: argparse.Namespace
) -> dict[str, list[tuple[torch.Tensor, torch.Tensor]]]:
    """The fixed batches the arms are measured on.

    ``scoring`` are the event's scoring images. ``train_probe`` are as many
    other training images, drawn from a generator of their own; training uses
    them like any other image, so their loss measures fit, not generalisation.
    ``test_probe`` are the first test images.

    Returns
    -------
    dict[str, list[tuple[torch.Tensor, torch.Tensor]]]
        batches by name
    """
    device = data["train_x"].device
    order = torch.randperm(len(data["train_x"]), device=device,
                           generator=torch.Generator(device=device).manual_seed(40_000 + arguments.seed))
    others = order[~torch.isin(order, scoring_images)][: len(scoring_images)]
    number = min(BRANCH_TEST_IMAGES, (arguments.limit_test_batches or BRANCH_TEST_IMAGES) * arguments.eval_batch_size)
    return {
        "scoring": inputs.scoring,
        "train_probe": [(data["train_x"][chunk], data["train_y"][chunk])
                        for chunk in others.split(arguments.scoring_batch_size)],
        "test_probe": list(zip(data["test_x"][:number].split(arguments.eval_batch_size),
                               data["test_y"][:number].split(arguments.eval_batch_size))),
    }


def run_branches(
    original: Network,
    optimizer: torch.optim.Optimizer,
    arguments: argparse.Namespace,
    data: dict[str, torch.Tensor],
    inputs: GrowthInputs,
    scoring_images: torch.Tensor,
    generators: Mapping[str, torch.Generator],
    base_lr: float,
    branch: dict[str, Any],
    save: Callable[[], None],
) -> None:
    """Train every arm of ``--branch-set`` from the state just before a growth event (``--branch-event``).

    Called where the protocol would grow, after the event's random draws. Every
    arm trains a copy, on the minibatches that the protocol would draw, until
    the next event would begin. ``original``, ``optimizer`` and ``generators``
    are never used again and must not change; after every arm, so must nothing
    else the arms share. The default install with a reset runs last, so its
    match with the unbranched run also covers what the earlier arms did.

    ``branch`` receives the record and ``save`` writes it, after every install and arm.

    Raises
    ------
    RuntimeError
        if an arm changed something that the arms share
    """
    device, first = data["train_x"].device, arguments.branch_set == "first"
    steps_per_epoch = min(len(data["train_x"]) // arguments.batch_size,
                          arguments.limit_train_batches or len(data["train_x"]))
    epoch_ends = [steps_per_epoch * number for number in range(1, arguments.growth_every + 1)]
    marks = tuple(sorted({mark for mark in BRANCH_MARKS if mark <= epoch_ends[-1]} | set(epoch_ends)))
    recalibration_marks = marks if first else tuple(
        mark for mark in marks if mark in BRANCH_REGROWTH_RECALIBRATION_MARKS or mark in epoch_ends
    )
    point = BranchPoint(
        arguments, data, inputs, base_lr, snapshot=copy_network(original),
        saved_state=optimizer_state_by_name(original.model, optimizer),
        generator_state=generators["training"].get_state(),
        probes=branch_probes(data, inputs, scoring_images, arguments), marks=marks,
        recalibration_marks=recalibration_marks, installed={},
    )
    arms = branch_arms(arguments)
    images = digest([data["train_x"], data["train_y"]])
    branch.update(
        event=inputs.event, set=arguments.branch_set, epoch=inputs.epoch + 1, epoch_ends=epoch_ends, marks=list(marks),
        recalibration_marks=list(recalibration_marks), arm_order=list(arms), skipped=sorted(branch_skips(arguments)),
        train_images=[images], installs={}, arms={},
    )
    kinds = list(dict.fromkeys(arm.install for arm in arms.values()))
    point = install_networks(point, kinds, branch["installs"], save)
    branch.update(layer=point.layer, width=point.width, snapshot=network_digests(point.snapshot)
                  | {"existing_columns": existing_columns_digest(point, point.snapshot)})
    if point.width > 0:
        direction, branch["update"] = update_direction(point, branch["installs"]["single"]["layer_index"])
        point = point._replace(direction=direction)
    branch["shared"] = shared_digests(point, original, generators)
    save()
    for name, arm in arms.items():
        branch["arms"][name] = run_arm(point, name, arm)
        branch["arms"][name]["shared"] = after = shared_digests(point, original, generators)
        save()
        changed = sorted(key for key, value in after.items() if value != branch["shared"][key])
        if changed:
            raise RuntimeError(f"arm {name} changed what the arms share: {', '.join(changed)}")
        print(f"arm {name}: {branch['arms'][name]['seconds']:.0f}s", flush=True)
        # The copies are reference cycles.
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    branch["train_images"].append(digest([data["train_x"], data["train_y"]]))
    save()
    if branch["train_images"][0] != branch["train_images"][1]:
        raise RuntimeError("the arms changed the training images")


def main(argv: list[str] | None = None) -> int:
    """Run one configuration.

    The run's JSON is written before anything that can fail on the node (data
    loading, the first CUDA kernel), then after every epoch. Its status ends as
    ``done``, ``stopped`` (``--stop-after-epoch``), ``branched``
    (``--branch-event``), ``failed`` (exception) or ``killed`` (SIGTERM: time
    limit, cancellation, preemption); a JSON left at ``running`` means a hard kill.

    Returns
    -------
    int
        exit code
    """
    arguments = parse_arguments(argv)
    os.environ["GROMO_BN_GROWTH"] = arguments.variant
    warnings.filterwarnings("once", category=UserWarning)
    signal.signal(signal.SIGTERM, raise_terminated)
    device = torch.device(arguments.device)
    torch.manual_seed(arguments.seed)
    np.random.seed(arguments.seed)
    # Same algorithms and full fp32 on every GPU model, so the arms of one seed
    # only differ by the arm until the first growth decision.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    amplitudes = (
        tuple(float(value) for value in arguments.amplitudes.split(","))
        if arguments.amplitudes
        else DEFAULT_AMPLITUDES
    )
    output_dir = Path(
        arguments.output_dir
        or Path(os.environ.get("MARGARET_JOB_DIR", ".")) / "results"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    name = run_name(arguments)
    output_path = output_dir / f"{name}.json"
    if device.type == "cuda" and arguments.min_gpu_memory_gb > 0:
        total_gb = torch.cuda.get_device_properties(device).total_memory / 2**30
        if total_gb < arguments.min_gpu_memory_gb:
            print(
                f"{name}: {torch.cuda.get_device_name(device)} has {total_gb:.1f} GiB "
                f"< --min-gpu-memory-gb {arguments.min_gpu_memory_gb}: not running",
                flush=True,
            )
            return 3
    if device.type == "cuda" and arguments.require_gpu is not None:
        gpu_name = torch.cuda.get_device_name(device)
        if arguments.require_gpu not in gpu_name:
            print(f"{name}: {gpu_name} is not a {arguments.require_gpu}: not running", flush=True)
            return 3
    payload: dict[str, Any] = {
        "run": name,
        "config": vars(arguments),
        "environment": environment_record(device),
        "epochs": [],
        "growth": [],
        "data_order": [],
        "status": "running",
    }
    write_json(output_path, payload)
    print(f"{name}: {payload['environment']['gpu']} on {payload['environment']['host']}", flush=True)

    started = time.time()
    try:
        if arguments.widths_from_index is not None:
            source, payload["widths_source"] = source_run(arguments)
            arguments.hidden_widths = ",".join(map(str, source["final_widths"]))
            if arguments.openings_from_source:
                for option, value in openings_of_run(arguments, source).items():
                    setattr(arguments, option, value)
            del source
        widths = fixed_widths(arguments)
        classes = CIFAR100_CLASSES if arguments.cifar100 else CIFAR10_CLASSES
        if arguments.openings_from_source:
            model, payload["started_from_growing"] = build_copy_start(arguments, device, widths)
        elif arguments.start_widths is None:
            model = build_model(arguments.model, device, widths, classes)
        else:
            model, payload["started_from_growing"] = build_thin_start(arguments, device)
        if widths is not None:
            payload["hidden_widths"] = hidden_widths_of(model)
            if payload["hidden_widths"] != list(widths):
                raise RuntimeError(f"--hidden-widths: built {payload['hidden_widths']}")
        if arguments.start_from_growing:
            payload["started_from_growing"] = copy_growing_start(
                model, arguments.model, device, arguments.seed, classes)
        if arguments.pair_install:
            require_no_dropout(model)
        if arguments.zero_width_bn_fix:
            payload["zero_width_bn_fix_blocks"] = install_zero_width_bn_fix(model)
            if payload["zero_width_bn_fix_blocks"] == 0:
                raise ValueError(f"--zero-width-bn-fix: {arguments.model} has no pre-activation BatchNorm")
        forced_layers, payload["force_source"] = resolve_forced_layers(arguments)
        payload["forced_layers"] = forced_layers
        tracked_channels: list[tuple[int, nn.Module, int, int]] = []
        pair_counts: dict[int, int] = {}
        network = Network(model, tracked_channels, pair_counts)
        events, schedule = opening_events(arguments), opening_schedule(arguments)
        gates = close_channels(model) if events else []
        openings: dict[int, list[tuple[int, int]]] = {}
        for date, event in zip(schedule, events, strict=True):
            if date:
                openings.setdefault(date, []).append(event)
        payload["growth"] += [open_channels(network, gates, 0, *event, arguments.open_start or "default")
                              for date, event in zip(schedule, events, strict=True) if date == 0]
        restarts, dates = restart_dates(arguments), growth_dates(arguments)
        steps_since_install: int | None = None
        if arguments.cifar100:
            data = load_cifar100(find_cifar100(arguments.cifar100_root), device)
            payload["dataset"] = {"name": "CIFAR-100", "classes": classes, "md5": CIFAR100_MD5}
        else:
            data = load_cifar10(find_cifar10(arguments.data_root, arguments.download), device)
        # The same test images at every logging step, taken without a random draw.
        neuron_probe = data["test_x"][: arguments.scoring_batch_size]
        generator = torch.Generator(device=device)
        generator.manual_seed(arguments.seed)
        probe_generator = torch.Generator(device=device)
        probe_generator.manual_seed(10_000 + arguments.seed)
        # Its own stream, so the held-out draw changes no other random draw.
        held_out_generator = torch.Generator(device=device)
        held_out_generator.manual_seed(30_000 + arguments.seed)
        amounts, order_dates = growth_amounts(arguments), control_dates(arguments)
        statistics_generator = generator
        if order_dates is not None:
            statistics_generator = torch.Generator(device=device).manual_seed(60_000 + arguments.seed)
        base_lr = arguments.sgd_lr if arguments.optimizer == "sgd" else arguments.adam_lr
        payload["initial_parameters"] = count_parameters(model)
        test_loss, test_accuracy = evaluate(
            model, data, arguments.limit_test_batches, arguments.eval_batch_size
        )
        payload["initial_test"] = {"loss": test_loss, "accuracy": test_accuracy}
        write_json(output_path, payload)
        optimizer = make_optimizer(model, arguments, base_lr)
        for epoch in range(arguments.epochs):
            learning_rate = cosine_learning_rate(base_lr, epoch, arguments.epochs)
            epoch_started = time.time()
            reset_peak_memory(device)
            totals = EpochTotals()
            payload["data_order"].append(digest([generator.get_state()]))
            batches = training_batches(data, arguments.batch_size, generator, arguments.limit_train_batches)
            used_rates: list[float] = []
            if arguments.warmup_epochs is not None:
                steps = batches_per_epoch(data, arguments.batch_size, arguments.limit_train_batches)
                batches = warmed_up(batches, optimizer, epoch * steps, arguments.warmup_epochs * steps, used_rates)
            for result in training_steps(model, optimizer, batches, learning_rate, epoch):
                totals.add(result)
                if steps_since_install is not None:
                    steps_since_install += 1
                    if steps_since_install in NEURON_STATE_STEPS:
                        payload["growth"][-1]["neuron_steps"].append(
                            {"step": steps_since_install,
                             **new_neuron_states(model, tracked_channels[-1:], pair_counts, neuron_probe)[0]}
                        )
            train_peak = peak_memory_gib(device)
            epoch_record = finish_epoch(network, data, arguments, epoch, learning_rate, totals, neuron_probe)
            test_loss, test_accuracy = epoch_record["test_loss"], epoch_record["test_accuracy"]
            epoch_record.update(seconds=time.time() - epoch_started, peak_memory_gib=peak_memory_gib(device),
                                peak_memory_train_gib=train_peak)
            if used_rates:
                epoch_record["lr_used"] = [used_rates[0], used_rates[-1]]
            if restarts:
                epoch_record["optimizer_steps"] = optimizer_steps(optimizer)
            grows = epoch + 1 in dates
            if grows:
                statistics_batches = draw_statistics(data, arguments, statistics_generator)
            if order_dates is not None and grows_after(epoch + 1, *order_dates):
                # A run that grows at these dates draws its statistics batches here. Drawing them, unused,
                # leaves the training images of the next epochs in that run's order.
                for _batch in itertools.islice(training_batches(data, arguments.batch_size, generator),
                                               arguments.stats_batches):
                    pass
            if grows and widths is not None:
                # Drawn all the same: the next epochs' images then come in the order of a growing run's.
                del statistics_batches
            elif grows:
                for step in range(arguments.growths_per_date):
                    if step > 0:
                        # The next step in a row sees new images, and what the last one left.
                        statistics_batches = draw_statistics(data, arguments, statistics_generator)
                        test_before = growth_record["test_loss_after"], growth_record["test_accuracy_after"]
                    else:
                        test_before = test_loss, test_accuracy
                    selection = torch.randperm(
                        data["train_x"].shape[0], generator=probe_generator, device=device
                    )[: arguments.scoring_batches * arguments.scoring_batch_size]
                    scoring_batches = [
                        (data["train_x"][chunk], data["train_y"][chunk])
                        for chunk in selection.split(arguments.scoring_batch_size)
                    ]
                    probe = torch.randperm(
                        data["test_x"].shape[0], generator=probe_generator, device=device
                    )[: arguments.scoring_batch_size]
                    held_out_batches = None
                    if arguments.held_out_search:
                        # Training images disjoint from the scoring images, sliced
                        # while the training images are still on the device.
                        order = torch.randperm(
                            data["train_x"].shape[0], generator=held_out_generator, device=device
                        )
                        held_out = order[~torch.isin(order, selection)][
                            : arguments.scoring_batches * arguments.scoring_batch_size
                        ]
                        if torch.isin(held_out, selection).any():
                            raise RuntimeError("held-out images overlap the scoring images")
                        held_out_batches = [
                            (data["train_x"][chunk], data["train_y"][chunk])
                            for chunk in held_out.split(arguments.scoring_batch_size)
                        ]
                        del order, held_out
                    test_batches = None
                    if arguments.pair_records:
                        limit = arguments.limit_test_batches or len(data["test_x"])
                        test_batches = list(zip(data["test_x"].split(arguments.eval_batch_size),
                                                data["test_y"].split(arguments.eval_batch_size)))[:limit]
                    reset_peak_memory(device)
                    saved_state = (
                        optimizer_state_by_name(model, optimizer)
                        if arguments.keep_optimizer_state else None
                    )
                    event = len(payload["growth"])
                    forced_index = (
                        forced_layers[event]
                        if forced_layers is not None and event < len(forced_layers)
                        else None
                    )
                    growth_inputs = GrowthInputs(
                        event, epoch, statistics_batches, scoring_batches, data["test_x"][probe], amplitudes,
                        forced_index, held_out_batches, test_batches, neuron_probe, test_before,
                        None if amounts is None else amounts[event],
                        None if arguments.start_widths is None
                        else equal_cost_amounts(arguments, event, hidden_widths_of(model)),
                    )
                    del statistics_batches, scoring_batches, held_out_batches, test_batches
                    refreshed = None
                    if arguments.refreshed_scores is not None:
                        # Before the step, which takes the training images off the GPU.
                        refreshed = refreshed_scores(network, arguments, data, growth_inputs)
                        reset_peak_memory(device)
                    if event == arguments.branch_event:
                        # The arms take over: this trajectory ends before the event.
                        payload["epochs"].append(epoch_record)
                        payload["branch"] = {}

                        def save_branch() -> None:
                            payload["seconds"] = time.time() - started
                            write_json(output_path, payload)

                        save_branch()
                        run_branches(
                            network, optimizer, arguments, data, growth_inputs, selection,
                            {"training": generator, "probe": probe_generator, "held_out": held_out_generator},
                            base_lr, payload["branch"], save_branch,
                        )
                        break
                    growth_record = grow_network(network, arguments, data, growth_inputs)
                    if refreshed is not None:
                        growth_record["refreshed"] = refreshed
                    accuracy_after = growth_record["test_accuracy_after"]
                    steps_since_install = 0 if "neuron_steps" in growth_record else None
                    del growth_inputs
                    payload["growth"].append(growth_record)
                    epoch_record["parameters_after_growth"] = growth_record["parameters"]
                    optimizer = make_optimizer(model, arguments, learning_rate)
                    if saved_state is not None:
                        growth_record["optimizer_state"] = carry_optimizer_state(
                            model, optimizer, saved_state
                        )
                        del saved_state
                    gap = growth_record["gap_train"]
                    print(
                        f"epoch {epoch + 1}: grew {growth_record['layer_name']}"
                        f"{' (forced)' if growth_record['forced'] else ''} "
                        f"+{growth_record['added_neurons']} s*={growth_record['amplitude']:.4g} "
                        f"rejected={growth_record['rejected']} "
                        f"gap_train={'-' if gap is None else f'{gap:.4g}'} "
                        f"test {test_before[1]:.4f}->{accuracy_after:.4f}",
                        flush=True,
                    )
            if "branch" in payload:
                break
            if epoch + 1 in openings:
                before = test_loss, test_accuracy
                for block, number in openings[epoch + 1]:
                    opening = open_channels(network, gates, epoch + 1, block, number, arguments.open_start)
                    after = evaluate(model, data, arguments.limit_test_batches, arguments.eval_batch_size)
                    opening |= {"test_loss_before": before[0], "test_accuracy_before": before[1],
                                "test_loss_after": after[0], "test_accuracy_after": after[1]}
                    payload["growth"].append(opening)
                    print(f"epoch {epoch + 1}: opened channels {opening['channel_range']} of block "
                          f"{opening['layer_index']}, test {before[1]:.4f}->{after[1]:.4f}", flush=True)
                    before = after
                optimizer = make_optimizer(model, arguments, learning_rate)
            elif epoch + 1 in restarts:
                optimizer = make_optimizer(model, arguments, learning_rate)
            payload["epochs"].append(epoch_record)
            payload["seconds"] = time.time() - started
            write_json(output_path, payload)
            print(
                f"epoch {epoch + 1}/{arguments.epochs} lr={learning_rate:.4g} "
                f"train={epoch_record['train_loss']:.4f} test_acc={test_accuracy:.4f} "
                f"params={epoch_record['parameters']} ({epoch_record['seconds']:.1f}s)",
                flush=True,
            )
            if arguments.stop_after_epoch is not None and epoch + 1 >= arguments.stop_after_epoch:
                payload["stopped_after_epoch"] = epoch + 1
                break
        if "branch" not in payload:
            final_loss, final_accuracy = evaluate(model, data, None, arguments.eval_batch_size)
            payload["final_test"] = {"loss": final_loss, "accuracy": final_accuracy}
            payload["final_parameters"] = count_parameters(model)
            if arguments.cifar100:
                plain = {"test_x": data["train_x"], "test_y": data["train_y"]}
                train_loss, train_accuracy = evaluate(model, plain, None, arguments.eval_batch_size)
                # "images" is the size of the set that is read, which has no limit here.
                payload["final_train"] = {
                    "loss": train_loss, "accuracy": train_accuracy, "images": len(plain["test_y"])}
                payload["test_outputs"] = f"{name}_test_outputs.npy"
                save_test_outputs(model, data, arguments.eval_batch_size, output_dir / payload["test_outputs"])
            if arguments.start_widths is not None and widths is None:
                payload["final_widths"] = hidden_widths_of(model)
            if gates:
                payload["open_channels"] = [int(gate.sum().item()) for gate in gates]
        payload["rejected_events"] = sum(1 for event in payload["growth"] if event["rejected"])
        if arguments.final_ablation and "stopped_after_epoch" not in payload and "branch" not in payload:
            write_json(output_path, payload)
            try:
                payload["final_ablation"] = final_ablation(
                    model, data, tracked_channels, payload["growth"], arguments,
                    payload["final_test"], device, pair_counts,
                )
            except (RuntimeError, ValueError, torch.cuda.OutOfMemoryError) as error:
                # Training and final_test are complete; keep them and record why
                # the ablation is missing.
                payload["final_ablation"] = {"error": f"{type(error).__name__}: {error}"}
                print(f"final ablation failed: {error}", flush=True)
    except Terminated as error:
        payload["status"] = "killed"
        payload["error"] = str(error)
        payload["seconds"] = time.time() - started
        write_json(output_path, payload)
        print(f"killed {name}: {error}", flush=True)
        return 143
    except UnfitEvent as error:
        payload["status"] = "unfit"
        payload["error"] = str(error)
        payload["seconds"] = time.time() - started
        write_json(output_path, payload)
        print(f"unfit {name}: {error}", flush=True)
        return 0
    except Exception as error:  # record the failure, then re-raise
        payload["status"] = "failed"
        payload["error"] = f"{type(error).__name__}: {error}"
        payload["seconds"] = time.time() - started
        write_json(output_path, payload)
        raise
    # A stopped or branched run is a prefix, never a replay source
    # (resolve_forced_layers accepts status "done" only).
    payload["status"] = ("branched" if "branch" in payload
                         else "stopped" if "stopped_after_epoch" in payload else "done")
    payload["seconds"] = time.time() - started
    write_json(output_path, payload)
    outcome = (f"{len(payload['branch']['arms'])} arms" if "branch" in payload
               else f"test accuracy {final_accuracy:.4f}")
    print(f"{payload['status']} {name}: {outcome}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
