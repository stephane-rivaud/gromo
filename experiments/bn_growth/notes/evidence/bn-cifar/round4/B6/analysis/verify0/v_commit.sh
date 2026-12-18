#!/bin/bash
# Read-only: diff between precheck commit 4dba1c21 and full-run commit 2d4fa3f2.
G=/private/tmp/claude-1188235592/s/874500987710/scratchpad/bn-cifar/gromo
git -C "$G" rev-parse 4dba1c21 2d4fa3f2 89260767
git -C "$G" diff --numstat 4dba1c21 2d4fa3f2
echo "harness lines: $(git -C "$G" diff 4dba1c21 2d4fa3f2 -- experiments/bn_growth/cifar_growth.py | wc -l)"
echo "src lines: $(git -C "$G" diff 4dba1c21 2d4fa3f2 -- src | wc -l)"
echo "files changed:"; git -C "$G" diff --name-only 4dba1c21 2d4fa3f2
echo "unified diff total lines per file:"
for f in $(git -C "$G" diff --name-only 4dba1c21 2d4fa3f2); do echo "$f $(git -C "$G" diff 4dba1c21 2d4fa3f2 -- $f | wc -l)"; done
