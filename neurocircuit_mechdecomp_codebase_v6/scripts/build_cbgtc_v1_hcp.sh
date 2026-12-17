#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p atlas_sources/{tian,schaefer,cit168}

download() {
    if [ ! -s "$2" ]; then
        curl -fL --retry 2 "$1" -o "$2.tmp"
        mv "$2.tmp" "$2"
    fi
}

TIAN="https://raw.githubusercontent.com/yetianmed/subcortex/master/Group-Parcellation/3T/Subcortex-Only"

for scale in 3 4; do
    for suffix in ".nii" "_label.txt"; do
        name="Tian_Subcortex_S${scale}_3T${suffix}"
        download "$TIAN/$name" "atlas_sources/tian/$name"
    done
done

SCHAEFER="https://raw.githubusercontent.com/ThomasYeoLab/CBIG/v0.14.3-Update_Yeo2011_Schaefer2018_labelname/stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/MNI"

for name in \
    Schaefer2018_100Parcels_7Networks_order_FSLMNI152_2mm.nii.gz \
    Schaefer2018_100Parcels_7Networks_order.txt
do
    download "$SCHAEFER/$name" "atlas_sources/schaefer/$name"
done

download "https://osf.io/download/2qswg" \
    "atlas_sources/cit168/CIT168_MNI152NLin6Asym.nii.gz"

download "https://osf.io/download/6qrcb" \
    "atlas_sources/cit168/CIT168_labels.txt"

# Verify exact source versions.
if command -v sha256sum >/dev/null; then
    sha256sum -c atlases/cbgtc_v1/source_sha256.txt
else
    shasum -a 256 -c atlases/cbgtc_v1/source_sha256.txt
fi

python - <<'PY'
from pathlib import Path

folder = Path("atlas_sources/cit168")
rows = []

for line in (folder / "CIT168_labels.txt").read_text().splitlines():
    if line.strip():
        idx, name = line.split()
        name = "STN" if name == "STH" else name
        rows.append(f"{int(idx)+1}\t{name}")

(folder / "CIT168_labels_onebased.txt").write_text(
    "\n".join(rows) + "\n"
)
PY

python -m neurocircuit.scripts.build_cbgtc_v1 \
    --tian-s3-atlas atlas_sources/tian/Tian_Subcortex_S3_3T.nii \
    --tian-s3-labels atlas_sources/tian/Tian_Subcortex_S3_3T_label.txt \
    --tian-s4-atlas atlas_sources/tian/Tian_Subcortex_S4_3T.nii \
    --tian-s4-labels atlas_sources/tian/Tian_Subcortex_S4_3T_label.txt \
    --schaefer-atlas atlas_sources/schaefer/Schaefer2018_100Parcels_7Networks_order_FSLMNI152_2mm.nii.gz \
    --schaefer-labels atlas_sources/schaefer/Schaefer2018_100Parcels_7Networks_order.txt \
    --cit168-atlas atlas_sources/cit168/CIT168_MNI152NLin6Asym.nii.gz \
    --cit168-labels atlas_sources/cit168/CIT168_labels_onebased.txt \
    --space MNI152NLin6Asym \
    --out-dir atlases/cbgtc_v1

