#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p pretrained
weights=pretrained/resnet50-0676ba61.pth
expected=0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a
if [[ -f "$weights" ]]; then
    printf '%s  %s\n' "$expected" "$weights" | sha256sum --check
    exit
fi
curl -fL --retry 3 https://download.pytorch.org/models/resnet50-0676ba61.pth -o "$weights.part"
printf '%s  %s\n' "$expected" "$weights.part" | sha256sum --check
mv "$weights.part" "$weights"
