#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p pretrained
weights=pretrained/resnet50-0676ba61.pth
expected=0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a
verify_weights() {
    local checksum
    checksum=$(sha256sum "$1")
    if [[ "${checksum%% *}" != "$expected" ]]; then
        printf 'Unexpected SHA256 for %s\n' "$1" >&2
        return 1
    fi
    printf '%s verified\n' "$1"
}
if [[ -f "$weights" ]]; then
    verify_weights "$weights"
    exit
fi
curl -fL --retry 3 https://download.pytorch.org/models/resnet50-0676ba61.pth -o "$weights.part"
verify_weights "$weights.part"
mv "$weights.part" "$weights"
