#!/bin/bash
# Kinetica installer for macOS. Double-click it, or run it in Terminal:
#
#   bash "Install Kinetica.command"            # everything (about 10 GB of downloads)
#   bash "Install Kinetica.command" --no-fast  # skip the faster GEM-X copies
#
# What it does, all inside ~/Kinetica (nothing system-wide except Apple's
# free Command Line Tools, which macOS asks you to approve):
#   1. Checks for Apple's Command Line Tools (compiler, git, macOS SDK).
#   2. Downloads Kinetica's source (public GitHub repository).
#   3. Installs Miniforge (conda-forge's free installer) and makes one
#      environment with everything Kinetica needs (installers/mac/environment.yml
#      and requirements.txt).
#   4. Builds the Kinetica app.
#   5. Downloads the models: YOLOX (people) and GEM-X (3D body), about 7.5 GB.
#   6. Makes GEM-X's faster ONNX copies (about 10 GB more; skip with --no-fast).
#   7. Puts Kinetica.app in your Applications folder (~/Applications).
#
# Run it again at any time to update: it pulls the latest code, rebuilds,
# and skips anything already done. No account, login or payment is needed.
# Everything it prints is also saved in ~/Kinetica/install.log.

set -eo pipefail

KHOME="${KINETICA_HOME:-$HOME/Kinetica}"
BRANCH="${KINETICA_BRANCH:-claude/m4-native-motion}"
REPO_URL="https://github.com/mk017-hk/Kinetica-Engine.git"
SRC="$KHOME/Kinetica-Engine"
CONDA_DIR="$KHOME/miniforge"
ENV="$KHOME/env"
APP="$HOME/Applications/Kinetica.app"
FAST=1
for a in "$@"; do
    case "$a" in
        --no-fast) FAST=0 ;;
        -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
        *) echo "Unknown option: $a (try --help)"; exit 2 ;;
    esac
done

mkdir -p "$KHOME"
LOG="$KHOME/install.log"
exec > >(tee -a "$LOG") 2>&1
echo
echo "Kinetica installer, $(date)"

step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
note() { printf '   %s\n' "$*"; }
stop() {
    printf '\n\033[31mStopped: %s\033[0m\n' "$*"
    printf 'Nothing was left half-installed that a second run cannot finish.\n'
    printf 'The full log is in %s\n' "$LOG"
    exit 1
}
trap 'stop "a command failed on line $LINENO (the lines above say which)"' ERR

# ------------------------------------------------------------------ checks
step "Checking this Mac"
[ "$(uname -s)" = "Darwin" ] || stop "this installer is for macOS"
ARCH="$(uname -m)"
OSV="$(sw_vers -productVersion)"
note "macOS $OSV on $ARCH, $(sysctl -n hw.ncpu) threads, $(( $(sysctl -n hw.memsize) / 1073741824 )) GB memory"
[ "${OSV%%.*}" -ge 11 ] || stop "Kinetica needs macOS 11 (Big Sur) or newer"
[ "$ARCH" = "x86_64" ] || note "Apple Silicon: supported by the same steps but not yet tested."
FREE_GB=$(df -g "$HOME" | awk 'NR==2 {print $4}')
NEED_GB=$(( FAST ? 30 : 20 ))
note "free disk: ${FREE_GB} GB (needs about ${NEED_GB} GB)"
[ "$FREE_GB" -ge "$NEED_GB" ] || stop "not enough free disk space"

# ------------------------------------------------- Apple's Command Line Tools
step "Apple's Command Line Tools"
if ! xcode-select -p >/dev/null 2>&1 || ! xcrun --show-sdk-path >/dev/null 2>&1; then
    xcode-select --install >/dev/null 2>&1 || true
    echo
    echo "   macOS is now asking to install Apple's Command Line Tools (free, about"
    echo "   1 GB; no Apple ID needed). Click Install, wait until it says it is done,"
    echo "   then run this installer again."
    exit 0
fi
SDK="$(xcrun --show-sdk-path)"
note "found: $SDK"

# ------------------------------------------------------------------ source
step "Kinetica's source code"
if [ -d "$SRC/.git" ]; then
    git -C "$SRC" fetch --depth 1 origin "$BRANCH"
    git -C "$SRC" checkout -q -B "$BRANCH" FETCH_HEAD
    note "updated to $(git -C "$SRC" log -1 --format='%h %s')"
else
    git clone --depth 1 --branch "$BRANCH" "$REPO_URL" "$SRC"
    note "downloaded $(git -C "$SRC" log -1 --format='%h %s')"
fi
PACK="$SRC/installers/mac"

# ------------------------------------------------------- Python and libraries
step "Miniforge (conda-forge)"
if [ ! -x "$CONDA_DIR/bin/conda" ]; then
    MF="$KHOME/Miniforge3-MacOSX-$ARCH.sh"
    curl -fL --retry 3 -o "$MF" "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-MacOSX-$ARCH.sh"
    bash "$MF" -b -p "$CONDA_DIR"
    rm -f "$MF"
fi
note "$("$CONDA_DIR/bin/conda" --version)"
# shellcheck disable=SC1091
source "$CONDA_DIR/etc/profile.d/conda.sh"

step "Kinetica's environment (PyTorch, OpenCV, compiler; about 600 MB the first time)"
SPEC="$PACK/environment.yml"
if [ "$ARCH" != "x86_64" ]; then
    # Intel's MKL build of PyTorch is for Intel Macs only.
    SPEC="$KHOME/environment-$ARCH.yml"
    sed 's/pytorch=2.10.0=cpu_mkl\*/pytorch=2.10.0/' "$PACK/environment.yml" > "$SPEC"
fi
if [ -d "$ENV/conda-meta" ]; then
    conda env update -q -p "$ENV" -f "$SPEC"
else
    conda env create -q -p "$ENV" -f "$SPEC"
fi
conda activate "$ENV"
PY="$ENV/bin/python"

step "GEM-X's Python packages"
"$PY" -m pip install -q --upgrade-strategy only-if-needed -r "$PACK/requirements.txt"
GEMX_REQ="$(grep '^gem @' "$SRC/tools/gemx_requirements.txt")"
"$PY" -m pip install -q --no-deps "$GEMX_REQ"
"$PY" -m pip check
"$PY" -c "import torch, gem, soma, onnxruntime, cv2, warp, transformers; print('   torch', torch.__version__, '| onnxruntime', onnxruntime.__version__, '| threads', torch.get_num_threads())"

# ------------------------------------------------------------------- build
step "Building the Kinetica app (a few minutes)"
export CONDA_BUILD_SYSROOT="$SDK" SDKROOT="$SDK" MACOSX_DEPLOYMENT_TARGET=11.0
ORT_HEADER="$(find "$ENV/include" -name onnxruntime_cxx_api.h -print -quit)"
ORT_LIB=""
for f in "$ENV/lib/libonnxruntime.dylib" "$ENV/lib/libonnxruntime.so"; do
    [ -f "$f" ] && ORT_LIB="$f" && break
done
[ -n "$ORT_HEADER" ] && [ -n "$ORT_LIB" ] || stop "ONNX Runtime for C++ is missing from $ENV"
cmake -S "$SRC/kinetica" -B "$SRC/build" -G Ninja \
    -DONNXRUNTIME_INCLUDE_DIR="$(dirname "$ORT_HEADER")" -DONNXRUNTIME_LIB="$ORT_LIB" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$ENV" \
    -DCMAKE_OSX_SYSROOT="$SDK" \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=11.0 \
    -DCMAKE_IGNORE_PREFIX_PATH="/usr/local;/opt/homebrew;/opt/local" \
    -DCMAKE_IGNORE_PATH="/usr/local/include;/usr/local/lib;/usr/local/include/onnxruntime;/opt/homebrew/include;/opt/homebrew/lib" \
    -DHM_BUILD_APP=ON -DHM_BUILD_TOOLS=ON -DHM_BUILD_TESTS=OFF > "$KHOME/cmake.log" \
    || { tail -40 "$KHOME/cmake.log"; stop "CMake could not set up the build (log: $KHOME/cmake.log)"; }
grep -E "OpenCV|Eigen|nlohmann|ONNX Runtime" "$KHOME/cmake.log" | sed 's/^--/  /' || true
grep -q "ONNX Runtime found" "$KHOME/cmake.log" || stop "CMake did not take ONNX Runtime (log: $KHOME/cmake.log)"
if grep -q "Kinetica editor not built" "$KHOME/cmake.log"; then
    stop "CMake did not find OpenGL, so the editor cannot be built (log: $KHOME/cmake.log)"
fi
cmake --build "$SRC/build" --target kinetica_app kinetica_preview
for b in kinetica kinetica_preview; do
    [ -x "$SRC/build/bin/$b" ] || stop "the build did not make $b"
done
note "built: $SRC/build/bin/kinetica"

# ------------------------------------------------------------------ models
step "Models (YOLOX for people, GEM-X for the 3D body; about 7.5 GB the first time)"
cd "$SRC"
"$PY" tools/download_models.py
"$PY" tools/download_models.py --profile gemx
"$PY" tools/download_models.py --profile gemx --verify

if [ "$FAST" = 1 ]; then
    step "Faster GEM-X: ONNX copies (once; can take 30-60 minutes)"
    if [ -f "$SRC/models/gemx/onnx/manifest.json" ]; then
        note "already made"
    elif "$PY" tools/export_gemx_onnx.py --models models/gemx; then
        note "done: the app now runs GEM-X on ONNX Runtime, and 'Fast GEM-X (8-bit)' is available"
    else
        printf '\n\033[33m   The ONNX copies could not be made (see above). Kinetica still works,\n'
        printf '   with GEM-X on PyTorch (slower). Run this installer again to retry.\033[0m\n'
    fi
fi

# ---------------------------------------------------------------- the app
step "Kinetica.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cat > "$APP/Contents/MacOS/Kinetica" <<LAUNCH
#!/bin/bash
# Starts the Kinetica editor with its Python environment.
export KINETICA_PYTHON="$PY"
args=()
for a in "\$@"; do case "\$a" in -psn_*) ;; *) args+=("\$a") ;; esac; done
exec "$SRC/build/bin/kinetica" --repo "$SRC" "\${args[@]}"
LAUNCH
chmod +x "$APP/Contents/MacOS/Kinetica"
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Kinetica</string>
  <key>CFBundleDisplayName</key><string>Kinetica</string>
  <key>CFBundleExecutable</key><string>Kinetica</string>
  <key>CFBundleIdentifier</key><string>local.kinetica.editor</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$(git -C "$SRC" log -1 --format=%h)</string>
  <key>CFBundleIconFile</key><string>Kinetica</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST
ICONSET="$KHOME/Kinetica.iconset"
rm -rf "$ICONSET"; mkdir -p "$ICONSET"
for s in 16 32 128 256 512; do
    sips -z $s $s "$PACK/kinetica-icon.png" --out "$ICONSET/icon_${s}x${s}.png" >/dev/null
    sips -z $((s * 2)) $((s * 2)) "$PACK/kinetica-icon.png" --out "$ICONSET/icon_${s}x${s}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/Kinetica.icns" || note "(no icon: iconutil failed)"
rm -rf "$ICONSET"
touch "$APP"
note "made: $APP"

# ------------------------------------------------------------------ check
step "Final check"
"$SRC/build/bin/kinetica" --help >/dev/null || stop "the app does not start"
"$PY" tools/kinetica_gemx.py --help >/dev/null || stop "the GEM-X stage does not start"
note "the app and the GEM-X stage start"

trap - ERR
printf '\n\033[32mKinetica is installed.\033[0m\n\n'
echo "   Open it: Applications > Kinetica (in your home folder's Applications),"
echo "   or Spotlight (Cmd-Space) and type Kinetica. Drag it to the Dock to keep it."
echo "   Then drop a video on the window, or File > Open."
echo
echo "   Only use footage you have the right to use. Results are saved next to"
echo "   the video, in a folder called NAME_kinetica."
echo "   To update later, run this installer again."
open -R "$APP" || true
