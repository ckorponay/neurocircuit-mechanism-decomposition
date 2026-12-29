#!/usr/bin/env bash
# Build the public150 label image in MNI152NLin2009cAsym, fMRIPrep's default output
# template, so prepare_public bids can extract public150 runs from voxelwise derivatives.
set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p atlas_sources/public150

download() {
    if [ ! -s "$2" ]; then
        curl -fL --retry 2 "$1" -o "$2.tmp"
        mv "$2.tmp" "$2"
    fi
}

TEMPLATEFLOW="https://templateflow.s3.amazonaws.com/tpl-MNI152NLin2009cAsym"
TIAN="https://raw.githubusercontent.com/yetianmed/subcortex/master/Group-Parcellation/3T/Subcortex-Only"

for name in \
    tpl-MNI152NLin2009cAsym_res-01_atlas-Schaefer2018_desc-100Parcels7Networks_dseg.nii.gz \
    tpl-MNI152NLin2009cAsym_atlas-Schaefer2018_desc-100Parcels7Networks_dseg.tsv
do
    download "$TEMPLATEFLOW/$name" "atlas_sources/public150/$name"
done

for name in Tian_Subcortex_S3_3T_2009cAsym.nii.gz Tian_Subcortex_S3_3T_label.txt; do
    download "$TIAN/$name" "atlas_sources/public150/$name"
done

# Verify exact source versions.
if command -v sha256sum >/dev/null; then
    sha256sum -c atlases/public150/source_sha256.txt
else
    shasum -a 256 -c atlases/public150/source_sha256.txt
fi

python -m neurocircuit.scripts.build_public150 \
    --schaefer-atlas atlas_sources/public150/tpl-MNI152NLin2009cAsym_res-01_atlas-Schaefer2018_desc-100Parcels7Networks_dseg.nii.gz \
    --schaefer-labels atlas_sources/public150/tpl-MNI152NLin2009cAsym_atlas-Schaefer2018_desc-100Parcels7Networks_dseg.tsv \
    --tian-s3-atlas atlas_sources/public150/Tian_Subcortex_S3_3T_2009cAsym.nii.gz \
    --tian-s3-labels atlas_sources/public150/Tian_Subcortex_S3_3T_label.txt \
    --space MNI152NLin2009cAsym \
    --out-dir atlases/public150
