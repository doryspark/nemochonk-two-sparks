#!/usr/bin/env bash
# Build the output-rule library (llguidance 1.7.6 behind a small C interface). Needs Rust, curl and a network connection.
# usage: build_rules.sh [TARGET]     TARGET defaults to this machine. On another computer: aarch64-unknown-linux-gnu
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd); S=$R/lib/llg_c_src; V=$S/vendor
SUM=a519d0a437a6cc433edf3db7df98db11fc860a1f57657b84913d51fc670570ff
T=${1:-$(rustc -vV | awk '/^host:/{print $2}')}
if [ ! -d "$V/llguidance" ]; then
  mkdir -p "$V"; t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
  curl -fsSL -o "$t/c.crate" https://static.crates.io/crates/llguidance/llguidance-1.7.6.crate
  echo "$SUM  $t/c.crate" | sha256sum -c --quiet
  tar -xzf "$t/c.crate" -C "$t"
  # The published package also builds a shared library, which needs a linker for the target. Only the static one is used.
  python3 - "$t/llguidance-1.7.6/Cargo.toml" <<'P'
import re, sys
p = sys.argv[1]; s = open(p).read()
s, n = re.subn(r'crate-type = \[[^\]]*\]', 'crate-type = ["rlib"]', s, count=1)
assert n == 1, 'crate-type not found'
open(p, 'w').write(s)
P
  mv "$t/llguidance-1.7.6" "$V/llguidance"
fi
cd "$S"; cargo build --release --locked --target "$T"
cp "target/$T/release/libnc422_llg.a" "$R/lib/libnc422_llg.a"; ls -l "$R/lib/libnc422_llg.a"
