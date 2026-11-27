#!/usr/bin/env bash
# Build main.pdf with pdfLaTeX. Working files go to a temporary folder, so only main.pdf lands here.
#
#   bash build.sh
#
# The AAAI style needs the newtx font package. If this TeX install does not have it, the script unpacks the copy in
# newtx-texmf.tar.gz (taken from TeX Live 2023) into the temporary folder and uses it for this build only.
set -euo pipefail
cd "$(dirname "$0")"

out="${TMPDIR:-/tmp}/phantom-paper-build"
mkdir -p "$out"

pretex=()
if ! kpsewhich newtxtext.sty >/dev/null 2>&1; then
    if [ ! -f newtx-texmf.tar.gz ]; then
        echo "newtxtext.sty not found and newtx-texmf.tar.gz is missing." >&2
        echo "Install the newtx font package (Debian/Ubuntu: texlive-fonts-extra; MacTeX and Overleaf have it)." >&2
        exit 1
    fi
    mkdir -p "$out/texmf"
    tar -xzf newtx-texmf.tar.gz -C "$out/texmf"
    export TEXMFHOME="$out/texmf"
    pretex=(-usepretex='\pdfmapfile{+newtx.map}')
    echo "Using the bundled newtx fonts."
fi

latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir="$out" "${pretex[@]}" main.tex >"$out/latexmk.out" 2>&1 || {
    grep -n '^!' -A3 "$out/main.log" | head -40 >&2
    echo "Build failed; full log in $out/main.log" >&2
    exit 1
}
cp "$out/main.pdf" main.pdf
echo "Wrote main.pdf ($(pdfinfo main.pdf 2>/dev/null | awk '/^Pages/{print $2}') pages). Log: $out/main.log"
