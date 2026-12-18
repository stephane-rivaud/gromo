#!/bin/bash
# Read-only: files changed between the precheck commit (4dba1c21) and the full-run commit (2d4fa3f2)
# in the scratchpad clone of gromo; and whether the harness file differs.
cd /private/tmp/claude-1188235592/s/874500987710/scratchpad/bn-cifar/gromo || exit 1
git diff --stat 4dba1c21a0c3e57af061f5e3003167d37cba9c1b 2d4fa3f27e39e73fd80261afcbcd59ea9dda57cf
echo "harness diff lines: $(git diff 4dba1c21a0c3e57af061f5e3003167d37cba9c1b 2d4fa3f27e39e73fd80261afcbcd59ea9dda57cf -- experiments/bn_growth/cifar_growth.py | wc -l)"
echo "src/gromo diff lines: $(git diff 4dba1c21a0c3e57af061f5e3003167d37cba9c1b 2d4fa3f27e39e73fd80261afcbcd59ea9dda57cf -- src | wc -l)"
