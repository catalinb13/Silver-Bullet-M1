#!/usr/bin/env bash
# Silver Bullet - M1 engine installer (experimental RustingStrata fork).
# Target: Apple M1 Max running Aurora Linux (aarch64, Vulkan / Borealis AGX).
#
# One line:
#   curl -fsSL https://raw.githubusercontent.com/catalinb13/Silver-Bullet-M1/main/install.sh | bash
#
# What it does: fetches this repo (or uses the checkout this script lives in), builds the release
# binary with Forge when installed, and links `rustingstrata` and `nemo-launcher` into ~/.local/bin. If passwordless
# sudo is available it also installs the optional CAP_SYS_NICE wrapper for high Vulkan priority.
set -euo pipefail

REPO_SLUG="${SILVER_BULLET_REPO_SLUG:-catalinb13/Silver-Bullet-M1}"
REPO_URL="${SILVER_BULLET_REPO_URL:-https://github.com/${REPO_SLUG}.git}"
REF="${SILVER_BULLET_REF:-main}"
PREFIX="${SILVER_BULLET_PREFIX:-$HOME/.local/bin}"
DATA_ROOT="${SILVER_BULLET_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/silver-bullet-m1}"

say() { printf '%s\n' "$*"; }
die() { printf 'install.sh: %s\n' "$*" >&2; exit 1; }

OS="$(uname -s)"
ARCH="$(uname -m)"
[[ "$OS" == Linux ]] || die "this fork targets Linux (Aurora Linux on Apple M1 Max); found $OS $ARCH"
[[ "$ARCH" == aarch64 ]] || say "warning: designed for aarch64 Apple M1 Max on Aurora Linux; building on $ARCH anyway"

# Run from a git checkout when invoked as ./install.sh; otherwise fetch into DATA_ROOT.
LOCAL_ROOT=""
SCRIPT_SOURCE="${BASH_SOURCE[0]:-}"
if [[ -n "$SCRIPT_SOURCE" && -f "$SCRIPT_SOURCE" ]]; then
    candidate="$(cd -- "$(dirname -- "$SCRIPT_SOURCE")" && pwd)"
    if [[ -f "$candidate/Cargo.toml" && -f "$candidate/nemo-launcher" ]]; then
        LOCAL_ROOT="$candidate"
    fi
fi

if [[ -n "$LOCAL_ROOT" ]]; then
    ROOT="$LOCAL_ROOT"
    say "==> Using source checkout: $ROOT"
else
    ROOT="$DATA_ROOT"
    if [[ -d "$ROOT/.git" ]]; then
        say "==> Updating Silver Bullet - M1 in $ROOT"
        git -C "$ROOT" fetch --depth 1 origin "$REF"
        git -C "$ROOT" checkout --quiet FETCH_HEAD
    elif [[ -f "$ROOT/Cargo.toml" ]]; then
        say "==> Using existing source directory: $ROOT"
    elif [[ -e "$ROOT" && -n "$(ls -A "$ROOT" 2>/dev/null || true)" ]]; then
        die "$ROOT exists but is not a Silver Bullet - M1 checkout"
    else
        say "==> Fetching Silver Bullet - M1 ($REF) into $ROOT"
        mkdir -p "$(dirname -- "$ROOT")"
        if command -v git >/dev/null 2>&1; then
            git clone --depth 1 --branch "$REF" "$REPO_URL" "$ROOT"
        elif command -v curl >/dev/null 2>&1 && command -v tar >/dev/null 2>&1; then
            mkdir -p "$ROOT"
            curl -fsSL "https://github.com/${REPO_SLUG}/archive/refs/heads/${REF}.tar.gz" \
                | tar -xz --strip-components=1 -C "$ROOT"
        else
            die "need git (or curl + tar) to fetch the source"
        fi
    fi
fi

command -v python3 >/dev/null 2>&1 || die "python3 is required by nemo-launcher"

# Rust 2024 edition / let-chain syntax: this tree requires rustc >= 1.95.
export PATH="$HOME/.cargo/bin:$PATH"
if ! command -v cargo >/dev/null 2>&1 || ! command -v rustc >/dev/null 2>&1; then
    say "==> Installing Rust toolchain via rustup (minimal profile)"
    command -v curl >/dev/null 2>&1 || die "curl is required to install rustup"
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    export PATH="$HOME/.cargo/bin:$PATH"
fi
need="1.95"
have="$(rustc --version | awk '{print $2}')"
if [[ "$(printf '%s\n%s\n' "$need" "$have" | sort -V | head -n1)" != "$need" ]]; then
    if command -v rustup >/dev/null 2>&1; then
        say "==> Updating Rust toolchain (need >= $need, have $have)"
        rustup update stable
        export PATH="$HOME/.cargo/bin:$PATH"
    else
        die "rustc $have is too old; need >= $need (install rustup or update Rust)"
    fi
fi

say "==> Building release binary (this takes a minute on first run)"
if [[ -x "$HOME/.forge/bin/forge" ]]; then
    (cd "$ROOT" && "$HOME/.forge/bin/forge" build --llvm --release --locked -j2 --bin rustingstrata)
else
    (cd "$ROOT" && cargo build --release --locked -j2 --bin rustingstrata)
fi

BIN="$ROOT/target/release/rustingstrata"
[[ -x "$BIN" ]] || die "build did not produce $BIN"
mkdir -p "$PREFIX"
ln -sfn "$BIN" "$PREFIX/rustingstrata"
ln -sfn "$ROOT/nemo-launcher" "$PREFIX/nemo-launcher"
chmod +x "$ROOT/nemo-launcher" "$ROOT/run-nemochonk-q3.sh" "$ROOT/fetch-models.sh" 2>/dev/null || true

# Optional CAP_SYS_NICE wrapper: enables STRATA_VK_PRIORITY=high. Never block the install on a password prompt.
CAP_DST="$HOME/.local/bin/rustingstrata-cap"
if [[ -x "$CAP_DST" ]] && command -v getcap >/dev/null 2>&1 && getcap "$CAP_DST" 2>/dev/null | grep -q cap_sys_nice; then
    say "==> CAP_SYS_NICE wrapper already installed: $CAP_DST"
elif command -v cc >/dev/null 2>&1 && command -v getcap >/dev/null 2>&1 && [[ -f "$ROOT/tools/install-nemo-cap-wrapper.sh" ]]; then
    if command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
        say "==> Installing CAP_SYS_NICE wrapper"
        "$ROOT/tools/install-nemo-cap-wrapper.sh" || say "warning: CAP wrapper install failed; continuing without high Vulkan priority"
    else
        say "note: optional high Vulkan priority: sudo $ROOT/tools/install-nemo-cap-wrapper.sh"
    fi
fi

say ""
say "Installed Silver Bullet - M1 engine:"
say "  source   : $ROOT"
say "  binary   : $PREFIX/rustingstrata -> $BIN"
say "  launcher : $PREFIX/nemo-launcher -> $ROOT/nemo-launcher"
case ":$PATH:" in
    *":$PREFIX:"*) ;;
    *) say "note: $PREFIX is not in PATH; add it or run $PREFIX/nemo-launcher" ;;
esac
say ""
say "Next: fetch the NemoChonk model and DFlash2 drafter (~52 GB, resumable + SHA-256 verified):"
say "  curl -fsSL https://raw.githubusercontent.com/${REPO_SLUG}/${REF}/fetch-models.sh | bash"
say "  # add --with-mtp for the optional 3.5 GB MTP head: ... | bash -s -- --with-mtp"
say ""
say "Then start serving:"
say "  nemo-launcher start && nemo-launcher status"
say "  # OpenAI-compatible API: http://127.0.0.1:8080/v1 (alias nemochonk-q3)"
say ""
say "Experimental fork; not production ready. Upstream RustingStrata by Vasyl Trefilov; see LICENSE.md."
