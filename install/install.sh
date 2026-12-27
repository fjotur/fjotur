#!/bin/sh
# Installs Fjotur (its command: `fjotur`) on macOS or Linux, then looks at what this machine still needs.
#   curl -LsSf <where this file is published>/install.sh | sh
# FJOTUR_SOURCE: what to install (a wheel's address or path, or a package name); set by the published copy of this file.
# Unpublished and not set, it installs nothing: the name on PyPI is only held, and a copy from the repository is not a release.
# FJOTUR_RELEASE: the release whose signed manifest is checked before anything of it is installed (the published copy
# says which; empty: nothing to check, as for a wheel built here). FJOTUR_CHECKER: the code that checks it.
set -eu

FJOTUR_SOURCE="${FJOTUR_SOURCE:-}"
FJOTUR_RELEASE="${FJOTUR_RELEASE-}"
FJOTUR_CHECKER=''
REPOSITORY="https://github.com/fjotur/fjotur"
if [ -z "$FJOTUR_SOURCE" ]; then
  echo "not installed: this copy of install.sh does not say what to install. Use the one on a release," >&2
  echo "  curl -LsSf $REPOSITORY/releases/latest/download/install.sh | sh" >&2
  echo "or set FJOTUR_SOURCE to a wheel's address or path." >&2
  exit 1
fi

# uv (it installs Python and Fjotur into your home folder; nothing system-wide), this version only, its download checked
# against the sha256 written here. It checks each Python it downloads against the sha256 it carries.
UV_VERSION="0.13.13"
PYTHON_VERSION="3.13.18"
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) UV_TARGET="aarch64-apple-darwin"; UV_SHA256="9e859ab62a9ad9a37ad8f33bb6982fd1529f1d6cd166355b77eb30fec703a5e5" ;;
  Darwin-x86_64) UV_TARGET="x86_64-apple-darwin"; UV_SHA256="3d03adbdd9f943190a6cc21042396d084f5389a2f2fdeea947616ed8f39d90f5" ;;
  Linux-x86_64) UV_TARGET="x86_64-unknown-linux-gnu"; UV_SHA256="f5721ccf97321af0b405ca7d615a830a332848e3dfb293bcd93e95c829ab37a9" ;;
  Linux-aarch64|Linux-arm64) UV_TARGET="aarch64-unknown-linux-gnu"; UV_SHA256="0fde2c32458c8679c6abfd391a99a3c313527d777859ac2331aa9882bff0aa9e" ;;
  *) echo "Fjotur is not made for this system ($(uname -s) $(uname -m))" >&2; exit 1 ;;
esac

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
UV="${XDG_DATA_HOME:-$HOME/.local/share}/fjotur/uv/$UV_VERSION/uv"
if [ ! -x "$UV" ]; then
  echo "downloading uv $UV_VERSION"
  curl -LsSf "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-$UV_TARGET.tar.gz" -o "$WORK/uv.tar.gz"
  if [ "$(sha256 "$WORK/uv.tar.gz")" != "$UV_SHA256" ]; then
    echo "not installed: the uv downloaded is not uv $UV_VERSION as published" >&2
    exit 1
  fi
  tar -xzf "$WORK/uv.tar.gz" -C "$WORK"
  mkdir -p "$(dirname "$UV")"
  mv "$WORK/uv-$UV_TARGET/uv" "$UV"
fi

EXTRAS="whole,front,tray"   # tray: the menu bar icon (nothing to install where there is none)
INDEX=""
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  EXTRAS="$EXTRAS,card"   # an NVIDIA card: the engine on the card, with PyTorch built for it
  # PyTorch built for the CUDA this card's driver runs, from PyTorch's own index (uv reads the driver); everything
  # else from PyPI. A fixed CUDA index falls behind PyPI's newest torch, which on the best match is the CPU build.
  INDEX="--torch-backend auto"
fi

# Another program called fjotur is not replaced: installing over it would take its command away from whoever uses it.
BIN="$("$UV" tool dir --bin)"
if [ -z "$FJOTUR_RELEASE" ]; then   # a release's own installing looks at this itself, knowing where it puts Fjotur
  OTHER="$(command -v fjotur 2>/dev/null || true)"
  [ -z "$OTHER" ] && [ -e "$BIN/fjotur" ] && OTHER="$BIN/fjotur"
  if [ -n "$OTHER" ] && ! "$UV" tool list 2>/dev/null | grep -q '^fjotur '; then
    echo "another program called fjotur is already here ($OTHER), not this one; it is left as it is." >&2
    exit 1
  fi
fi

if [ -n "$FJOTUR_RELEASE" ]; then
  # The release's own files, checked against the manifest its owner signed before any of it is installed: the wheel,
  # and the list of every package it needs by its file's sha256 (one list for each kind of graphics card). The rest is
  # done by the code carried here (install_release.py), on the Python just installed.
  # uv has install_name_tool write the Python's own place into its library, which Fjotur does not use. On a Mac without
  # Apple's developer tools that name only opens a window asking to install them: there it is given one that does nothing.
  QUIET=""
  if [ "$(uname -s)" = Darwin ] && ! xcode-select -p >/dev/null 2>&1; then
    mkdir "$WORK/quiet"
    printf '#!/bin/sh\nexit 0\n' > "$WORK/quiet/install_name_tool"
    chmod 755 "$WORK/quiet/install_name_tool"
    QUIET="$WORK/quiet:"
  fi
  PATH="$QUIET$PATH" "$UV" python install --managed-python "$PYTHON_VERSION"
  PYTHON="$("$UV" python find --managed-python "$PYTHON_VERSION")"
  case "$(uname -s)" in
    Darwin) SETTINGS="$HOME/Library/Application Support/fjotur" ;;
    *) SETTINGS="${XDG_CONFIG_HOME:-$HOME/.config}/fjotur" ;;
  esac
  for FILE in manifest.json manifest.json.sig "${FJOTUR_SOURCE##*/}" pylock.none.toml pylock.cu126.toml pylock.cu132.toml; do
    curl -LsSf "$REPOSITORY/releases/download/$FJOTUR_RELEASE/$FILE" -o "$WORK/$FILE"
  done
  printf '%s' "$FJOTUR_CHECKER" | "$PYTHON" -I -c 'import base64, sys; sys.stdout.buffer.write(base64.b64decode(sys.stdin.read()))' > "$WORK/check.pyz"
  "$PYTHON" -I "$WORK/check.pyz" install --files "$WORK" --seen "$SETTINGS/release-seen.json" --uv "$UV" --bin "$BIN" \
    --envs "${XDG_DATA_HOME:-$HOME/.local/share}/fjotur/envs" --settings-folder "$SETTINGS"
else
  # Not a release (a wheel built here, or the package by its name): installed as it is, nothing checked.
  echo "installing Fjotur ($EXTRAS)"
  case "$FJOTUR_SOURCE" in
    http://*|https://*|/*|./*) SPEC="fjotur[$EXTRAS] @ $FJOTUR_SOURCE" ;;
    *) SPEC="$FJOTUR_SOURCE[$EXTRAS]" ;;
  esac
  # shellcheck disable=SC2086
  "$UV" tool install --force --managed-python --python "$PYTHON_VERSION" $INDEX "$SPEC"
fi
"$UV" tool update-shell >/dev/null 2>&1 || true

"$BIN/fjotur" setup
