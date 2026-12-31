#!/usr/bin/env bash
# Silver Bullet - M1 model fetcher (experimental).
# Downloads the pinned NemoChonk Q3_K_XL model and TensorFold DFlash2 drafter, verifies SHA-256,
# and places them in ${STRATA_MODELS_DIR:-$XDG_DATA_HOME/rusting_strata/models}/nemochonk.
#
# One line:
#   curl -fsSL https://raw.githubusercontent.com/catalinb13/Silver-Bullet-M1/main/fetch-models.sh | bash
#
# Options (with curl | bash -s -- ...):
#   --with-mtp     also fetch the optional 3.5 GB MTP head
#   --dry-run      print URLs and destination paths without downloading
#   --skip-verify  skip SHA-256 checks (not recommended)
#   --force        re-download files that already exist
#   --dir DIR      override models root (default: $STRATA_MODELS_DIR or XDG data dir)
set -euo pipefail

MODELS_ROOT="${STRATA_MODELS_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/rusting_strata/models}"
WITH_MTP="${STRATA_FETCH_MTP:-0}"
DRY_RUN=0
SKIP_VERIFY=0
FORCE=0

usage() {
    cat <<'USAGE'
Usage: fetch-models.sh [--with-mtp] [--dry-run] [--skip-verify] [--force] [--dir DIR]

Downloads (pinned revisions):
  - NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf       (~49.9 GB)
  - TensorFold DFlash2 model.safetensors + config.json    (~1.84 GB)
  - optional mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf (~3.53 GB, --with-mtp)

Default destination: ${STRATA_MODELS_DIR:-$XDG_DATA_HOME/rusting_strata/models}/nemochonk
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --with-mtp) WITH_MTP=1 ;;
        --dry-run) DRY_RUN=1 ;;
        --skip-verify) SKIP_VERIFY=1 ;;
        --force) FORCE=1 ;;
        --dir)
            [[ $# -ge 2 ]] || { echo "fetch-models.sh: --dir needs a path" >&2; exit 2; }
            MODELS_ROOT="$2"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "fetch-models.sh: unknown option $1 (try --help)" >&2; exit 2 ;;
    esac
    shift
done

NEMO_DIR="$MODELS_ROOT/nemochonk"
DRAFT_DIR="$NEMO_DIR/dflash2-nemochonk"

MAIN_NAME="NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf"
MTP_NAME="mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
MAIN_URL="https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/230bd63684ec5070de38c6feecec8ce2767de429/${MAIN_NAME}"
MAIN_SHA="47fc2bff47fa9bfa7298aac15229bb436e843fd4d1340b29928a1d7f48687821"
MTP_URL="https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/230bd63684ec5070de38c6feecec8ce2767de429/${MTP_NAME}"
MTP_SHA="634a6f417421b99bc16e02e1844e55b352406de3adbbd84e4df6fbb536ba69ce"
DRAFT_SLUG="https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2/resolve/58774b4a72a121a0ed1dfdb33de1504649b11a3f"
DRAFT_URL="${DRAFT_SLUG}/model.safetensors"
DRAFT_SHA="7c0a4ac72bc969c3dcef2f78ad68e23997580f71423c361c5f7cb50af8c071e1"
CFG_URL="${DRAFT_SLUG}/config.json"
CFG_SHA="2e7da728c699d63ec70df78eb96647f78b66127209450f143bbd6351e3669045"

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        echo "fetch-models.sh: need sha256sum or shasum to verify downloads" >&2
        return 1
    fi
}

verify_file() {
    local path="$1" want="$2" got
    if (( SKIP_VERIFY )); then
        echo "    checksum skipped (--skip-verify)"
        return 0
    fi
    got="$(sha256_file "$path")"
    if [[ "$got" != "$want" ]]; then
        echo "fetch-models.sh: checksum mismatch for $path" >&2
        echo "  expected $want" >&2
        echo "  got      $got" >&2
        return 1
    fi
}

fetch_file() {
    local label="$1" url="$2" dest="$3" want="$4"
    echo "==> $label"
    echo "    $dest"
    if [[ -f "$dest" ]] && (( ! FORCE )); then
        if verify_file "$dest" "$want"; then
            echo "    already present, checksum ok"
            return 0
        fi
        echo "fetch-models.sh: existing $dest has the wrong checksum; remove it or pass --force" >&2
        return 1
    fi
    if (( DRY_RUN )); then
        echo "    would download: $url"
        return 0
    fi
    mkdir -p "$(dirname -- "$dest")"
    local part="${dest}.part"
    if command -v curl >/dev/null 2>&1; then
        if [[ -s "$part" ]] && (( ! FORCE )); then
            curl -fL --retry 5 --retry-delay 2 --continue-at - --progress-bar -o "$part" "$url"
        else
            rm -f "$part"
            curl -fL --retry 5 --retry-delay 2 --progress-bar -o "$part" "$url"
        fi
    elif command -v wget >/dev/null 2>&1; then
        if [[ -s "$part" ]] && (( ! FORCE )); then
            wget --continue --progress=bar:force -O "$part" "$url"
        else
            rm -f "$part"
            wget --progress=bar:force -O "$part" "$url"
        fi
    else
        echo "fetch-models.sh: need curl or wget to download $url" >&2
        return 1
    fi
    if ! verify_file "$part" "$want"; then
        rm -f "$part"
        return 1
    fi
    mv -f "$part" "$dest"
    echo "    checksum ok"
}

if (( DRY_RUN )); then
    echo "Models root: $MODELS_ROOT"
    echo "Layout:"
    echo "  $NEMO_DIR/$MAIN_NAME"
    echo "  $DRAFT_DIR/model.safetensors"
    echo "  $DRAFT_DIR/config.json"
    (( WITH_MTP )) && echo "  $NEMO_DIR/$MTP_NAME"
fi

fetch_file "NemoChonk Nano 95B-A7B UD-Q3_K_XL target (~49.9 GB)" "$MAIN_URL" "$NEMO_DIR/$MAIN_NAME" "$MAIN_SHA"
fetch_file "TensorFold NemoChonk DFlash2 drafter safetensors (~1.84 GB)" "$DRAFT_URL" "$DRAFT_DIR/model.safetensors" "$DRAFT_SHA"
fetch_file "TensorFold NemoChonk DFlash2 drafter config.json" "$CFG_URL" "$DRAFT_DIR/config.json" "$CFG_SHA"
if (( WITH_MTP )); then
    fetch_file "Optional NemoChonk MTP head Q8_0 (~3.53 GB)" "$MTP_URL" "$NEMO_DIR/$MTP_NAME" "$MTP_SHA"
fi

(( DRY_RUN )) && exit 0

echo
echo "Models ready in $NEMO_DIR"
if [[ ! -f "$DRAFT_DIR/model-dflash-q8_0.gguf" ]]; then
    echo "First 'nemo-launcher start' converts the DFlash2 safetensors checkpoint to"
    echo "  $DRAFT_DIR/model-dflash-q8_0.gguf  (native Rust conversion, one time)."
fi
echo
echo "Start serving:"
echo "  nemo-launcher start"
echo "  nemo-launcher status"
echo "  # OpenAI-compatible API: http://127.0.0.1:8080/v1 (alias nemochonk-q3)"
echo
echo "Experimental fork; not production ready. Models keep their own licenses (Mistral 5 / TensorFold)."
