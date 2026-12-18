"""Check the installed tools and optionally validate the built HCP atlas."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
from importlib import metadata

import numpy as np


EXPECTED_HEMO = {"rapidtide": "3.2.0", "rshrf": "1.7.0"}


def _check_cli(distribution: str) -> str:
    dist = metadata.distribution(distribution)
    expected = EXPECTED_HEMO[distribution]
    if dist.version != expected:
        raise RuntimeError(f"{distribution}: expected {expected}, found {dist.version}")
    entries = [e for e in dist.entry_points
               if e.group == "console_scripts" and e.name.lower() == distribution.lower()]
    if len(entries) != 1:
        raise RuntimeError(f"Cannot identify the {distribution} command in {dist.version}")
    name = entries[0].name
    path = Path(sysconfig.get_path("scripts")) / name
    if not path.is_file():
        raise RuntimeError(f"Missing {distribution} executable in the selected Python environment: {path}")
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    result = subprocess.run(
        [str(path), "--help"], text=True, capture_output=True, env=env, timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(f"{name} --help failed ({result.returncode}):\n{result.stderr[-4000:]}\n{result.stdout[-2000:]}")
    help_text = result.stdout + result.stderr
    required = (
        ("--denoising", "--denoisesourcefile", "--filterband", "--searchrange",
         "--ampthresh", "--spatialfilt", "--despecklepasses", "--passes",
         "--outputlevel", "--nprocs")
        if distribution == "rapidtide" else ("--no-bids", "--TR", "--estimation")
    )
    missing = [flag for flag in required if flag not in help_text]
    if missing:
        raise RuntimeError(f"{name} help does not list the expected flags: {missing}")
    print(f"{name} {dist.version}: CLI help and required options OK ({path})")
    return str(path)


def check_model() -> None:
    import torch
    import scipy
    from neurocircuit.models.model import NeurocircuitMechDecomp  # noqa: F401

    # Catch NumPy/PyTorch ABI mismatches (sometimes the torch import itself succeeds).
    x = np.arange(4, dtype=np.float32)
    if not np.array_equal(torch.from_numpy(x).numpy(), x):
        raise RuntimeError("NumPy/PyTorch conversion failed.")
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, "
          f"SciPy {scipy.__version__}, PyTorch {torch.__version__}; CUDA available={torch.cuda.is_available()}")
    print("Model imports and NumPy/PyTorch interoperability: OK")


def check_atlas(root: Path) -> None:
    import nibabel as nib
    from neurocircuit.atlas.cbgtc_v1 import canonical_rois

    img = nib.load(root / "cbgtc_v1_MNI152NLin6Asym_dseg.nii.gz")
    data = np.asarray(img.dataobj)
    if data.shape != (91, 109, 91) or not np.allclose(img.affine[:3, :3], np.diag([-2, 2, 2])):
        raise RuntimeError("Unexpected HCP atlas grid.")
    if not np.allclose(img.affine[:3, 3], [90, -126, -72]):
        raise RuntimeError("Unexpected HCP atlas origin.")
    if not np.array_equal(np.unique(data), np.arange(165)):
        raise RuntimeError("Atlas does not contain exactly background and 164 integer labels.")
    counts = np.bincount(data.astype(int).ravel(), minlength=165)
    reference = root / "cbgtc_v1_final_voxel_counts.tsv"
    with reference.open() as f:
        expected = {r["roi_id"]: int(r["n_voxels"]) for r in csv.DictReader(f, delimiter="\t")}
    actual = {r.roi_id: int(counts[i]) for i, r in enumerate(canonical_rois(), 1)}
    if actual != expected:
        raise RuntimeError("Atlas counts differ from the validated HCP build.")
    print("HCP atlas: 164/164 nonempty parcels, expected grid and reference counts OK")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", choices=["full", "precleaned", "model-only"], default="full")
    ap.add_argument("--atlas-only", action="store_true")
    ap.add_argument("--atlas-dir", type=Path, default=Path("atlases/cbgtc_v1"))
    args = ap.parse_args()
    if args.atlas_only:
        check_atlas(args.atlas_dir)
        return 0
    check_model()
    if args.profile in ("full", "precleaned"):
        import nibabel
        print(f"nibabel {nibabel.__version__}")
        tools = EXPECTED_HEMO if args.profile == "full" else ("rshrf",)
        for name in tools:
            _check_cli(name)
    print(f"Environment check ({args.profile}): OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
