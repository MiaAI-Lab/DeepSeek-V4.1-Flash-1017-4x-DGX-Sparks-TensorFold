#!/usr/bin/env bash
# Stage the engine image's build context: zig/Dockerfile, zig/patches, and the two inputs zig/Dockerfile copies
# instead of fetching (zig.tar.xz, xgrammar/). A copy already in the tree wins, so a Spark without a network builds
# from it; otherwise they are fetched here and checked (ZIG_SHA256, and the image's own XGRAMMAR_REF test).
# scripts/prepare.sh calls this before `docker build`; run it by hand to inspect a context.
# Usage: scripts/build-context.sh <directory>
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh

ctx=${1:?usage: scripts/build-context.sh <directory>}
mkdir -p "$ctx/zig"
cp -r zig/patches "$ctx/zig/patches"
cp zig/Dockerfile "$ctx/Dockerfile"

if [[ -f zig.tar.xz ]]; then
  cp zig.tar.xz "$ctx/zig.tar.xz"
else
  log "No zig.tar.xz in the tree: fetching zig-aarch64-linux-$ZIG_VERSION.tar.xz"
  curl -fsSL -o "$ctx/zig.tar.xz" "https://ziglang.org/download/${ZIG_VERSION}/zig-aarch64-linux-${ZIG_VERSION}.tar.xz"
fi
echo "$ZIG_SHA256  $ctx/zig.tar.xz" | sha256sum -c - >/dev/null || die "zig.tar.xz is not the one ZIG_SHA256 names"

if [[ -d xgrammar/.git ]]; then
  cp -a xgrammar "$ctx/xgrammar"
else
  # the tag zig/Dockerfile's XGRAMMAR_REF pins (v0.2.8); the image checks the commit itself
  log "No xgrammar/ in the tree: cloning xgrammar v0.2.8"
  git -c advice.detachedHead=false clone -q --depth 1 --branch v0.2.8 --recurse-submodules --shallow-submodules \
    https://github.com/mlc-ai/xgrammar "$ctx/xgrammar"
fi
