#!/bin/sh
set -eu
dest="${1:-data}"
mkdir -p "$dest"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT HUP INT TERM
curl -fLSs 'https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip' -o "$work/source.zip"
(
    cd "$work"
    printf '%s  %s\n' 0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0 source.zip | sha256sum -c -
    unzip -q source.zip optdigits.tra optdigits.tes
    printf '%s  %s\n' e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd optdigits.tra 6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8 optdigits.tes | sha256sum -c -
)
cp "$work/optdigits.tra" "$work/optdigits.tes" "$dest/"
