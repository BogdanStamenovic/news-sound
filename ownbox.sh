#!/usr/bin/env bash
# Full lifecycle for ownbox: setup | update | remove. Run from the checkout.
# The venv (torch, ~5 GB) and weights (~7 GB) must NOT live on the root disk (73 G, nearly
# full), so they go under $NEWS_SOUND_HOME (default /mnt/windows/news-sound) and .venv in
# the checkout is a symlink to it. Idempotent; update never deletes weights, the candidate
# cache or a built kit.
set -euo pipefail
cd "$(dirname "$0")"

HOME_DIR="${NEWS_SOUND_HOME:-/mnt/windows/news-sound}"
MODELS="${NEWS_SOUND_MODELS:-/mnt/windows/hf/news-sound}"
KIT="$HOME/.local/share/morning-brief/sound"
export UV_CACHE_DIR="${UV_CACHE_DIR_NEWS_SOUND:-$HOME_DIR/uv-cache}" UV_LINK_MODE=hardlink

need() { command -v "$1" >/dev/null 2>&1 || { echo "news-sound: missing $1 ($2)" >&2; exit 1; }; }

storage() {
  local mnt; mnt="$(dirname "$HOME_DIR")"
  if [ "$mnt" = /mnt/windows ] && ! mountpoint -q /mnt/windows; then
    echo "news-sound: /mnt/windows is not mounted; mount it or set NEWS_SOUND_HOME to a big non-root disk" >&2
    exit 1
  fi
  mkdir -p "$HOME_DIR" "$MODELS"
}

deps() {
  need uv "python env manager"; need curl "weight download"
  # Python 3.11: torch/transformers audio stack; the box default 3.14 lacks wheels for parts of it.
  [ -x "$HOME_DIR/venv/bin/python" ] || uv venv -q --python 3.11 "$HOME_DIR/venv"
  [ -L .venv ] || { rm -rf .venv; ln -s "$HOME_DIR/venv" .venv; }
  # Non-editable: the venv is shared by every checkout that points at $NEWS_SOUND_HOME, so it
  # must hold a copy of the code rather than a link back into one particular checkout.
  uv pip install -q --python "$HOME_DIR/venv/bin/python" --reinstall-package news-sound '.[ml]'
}

fetch() {  # repo dir files...
  local repo=$1 dir=$2; shift 2
  mkdir -p "$MODELS/$dir"
  for f in "$@"; do
    [ -s "$MODELS/$dir/$f" ] && continue
    echo "news-sound: downloading $repo/$f" >&2
    curl -fsSL -C - -o "$MODELS/$dir/$f.part" "https://huggingface.co/$repo/resolve/main/$f"
    mv "$MODELS/$dir/$f.part" "$MODELS/$dir/$f"
  done
}

models() {
  fetch facebook/musicgen-stereo-melody musicgen-stereo-melody config.json generation_config.json \
    model-00001-of-00002.safetensors model-00002-of-00002.safetensors model.safetensors.index.json \
    preprocessor_config.json special_tokens_map.json spiece.model tokenizer.json tokenizer_config.json
  fetch laion/larger_clap_general larger_clap_general config.json merges.txt preprocessor_config.json \
    pytorch_model.bin special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json
}

case "${1:-}" in
  setup|update)
    storage; deps; models
    .venv/bin/news-sound build --dry-run >/dev/null
    ;;
  remove)
    rm -f .venv
    rm -rf "$HOME_DIR/venv" "$HOME_DIR/uv-cache"
    if [ -t 0 ]; then
      read -r -p "Delete model weights in $MODELS (~7 GB)? [y/N] " a
      [ "$a" = y ] && rm -rf "$MODELS" && echo "deleted weights" >&2
      read -r -p "Delete candidate cache in $HOME_DIR/work? [y/N] " a
      [ "$a" = y ] && rm -rf "$HOME_DIR/work" && echo "deleted cache" >&2
      read -r -p "Delete the built kit in $KIT (morning-brief uses it)? [y/N] " a
      [ "$a" = y ] && rm -rf "$KIT" && echo "deleted kit" >&2
    else
      echo "news-sound: kept weights ($MODELS), cache ($HOME_DIR/work) and kit ($KIT) (non-interactive)" >&2
    fi
    ;;
  *) echo "usage: $0 setup|update|remove" >&2; exit 2 ;;
esac
