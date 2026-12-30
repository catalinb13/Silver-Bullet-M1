#!/usr/bin/env bash
# Build and install the one-time CAP_SYS_NICE wrapper used by run-nemochonk-q3.sh.
# Run once (it asks for sudo to apply the file capability); rebuilds of
# target/release/rustingstrata no longer need `sudo setcap`.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
DST="${1:-${NEMO_CAP_WRAPPER:-$HOME/.local/bin/rustingstrata-cap}}"
mkdir -p "$(dirname -- "$DST")"
TMP="$DST.new.$$"
trap 'rm -f "$TMP"' EXIT
cc -O2 -Wall -Wextra -o "$TMP" "$ROOT/tools/nemo-cap-wrapper.c"
chmod 755 "$TMP"
if [[ -n ${SUDO_ASKPASS:-} ]]; then SUDO=(sudo -A); else SUDO=(sudo); fi
"${SUDO[@]}" setcap cap_sys_nice,cap_setpcap=eip "$TMP"
mv -f "$TMP" "$DST"
trap - EXIT
getcap "$DST"
