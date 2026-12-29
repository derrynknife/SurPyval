#!/bin/bash
# Lean 4.37.1 with Mathlib 4.37.1 from the Nix cache, for a machine that has
# Nix and cannot reach the usual Lean sites.
#     bash research/lean/setup.sh WORK
# puts everything into the folder WORK: about 1.4 GB to fetch, 10 GB on disk,
# some minutes. It must fetch Lean and Mathlib, and not compile them: if
# `nix-build e.nix -A mathlib --dry-run` lists more than one thing that will be
# built, stop.
set -e
work=$(mkdir -p "$1" && cd "$1" && pwd)
url=https://releases.nixos.org/nixpkgs/nixpkgs-27.05pre1151133.c6886d43ba48/nixexprs.tar.xz
cd "$work"
[ -d np ] || { curl -sSL -o np.tar.xz "$url"; mkdir np; tar -xJf np.tar.xz -C np --strip-components=1; rm np.tar.xz; }
cat > e.nix <<'N'
let p = import ./np { config = {}; overlays = []; };
in { lean = p.lean4; mathlib = p.leanPackages.mathlib; }
N
nix-build e.nix -A lean -o lean --max-jobs 0
# The cache has Mathlib packed; unpacking it is the one job done here.
nix-build e.nix -A mathlib -o mathlib --max-jobs 1
echo "ready: LEAN_WORK=$work python3 research/lean/build.py NAME ..."
