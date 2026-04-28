"""Fetch a small MUSAN noise subset and a synthetic RIR set for augmentation.

Run from the project root:

    python scripts/download_musan.py

Downloads into ``augmentation_data/`` (gitignored). Both directories are
optional — training.ipynb silently skips RIR or MUSAN if the dirs are missing.

We deliberately do **not** fetch the full 11 GB MUSAN tarball. The MUSAN
``noise/free-sound`` and ``noise/sound-bible`` subsets together are <300 MB
and give plenty of variety for augmentation. RIRs are synthesized locally
with pyroomacoustics — no download required.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
AUG_DIR = ROOT / "augmentation_data"
MUSAN_DIR = AUG_DIR / "musan"
RIR_DIR = AUG_DIR / "rirs"

MUSAN_URL = "https://www.openslr.org/resources/17/musan.tar.gz"
MUSAN_KEEP_SUBSETS = ["noise/free-sound", "noise/sound-bible"]
NUM_RIRS = 50
SAMPLE_RATE = 16000


def download_musan_subset() -> None:
    if MUSAN_DIR.exists() and any(MUSAN_DIR.rglob("*.wav")):
        print(f"  MUSAN already present at {MUSAN_DIR} — skipping.")
        return

    AUG_DIR.mkdir(parents=True, exist_ok=True)
    archive = AUG_DIR / "musan.tar.gz"

    if not archive.exists():
        print(f"  Downloading MUSAN from {MUSAN_URL} (~11 GB; we'll only keep ~300 MB) ...")
        subprocess.check_call(["curl", "-L", "-o", str(archive), MUSAN_URL])
    else:
        print(f"  Reusing existing archive at {archive}")

    print(f"  Extracting only {MUSAN_KEEP_SUBSETS} ...")
    MUSAN_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            inner = member.name.split("/", 1)[1] if "/" in member.name else member.name
            if any(inner.startswith(sub + "/") for sub in MUSAN_KEEP_SUBSETS):
                target = MUSAN_DIR / inner
                target.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(member) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)

    archive.unlink()
    n = sum(1 for _ in MUSAN_DIR.rglob("*.wav"))
    print(f"  ✓ MUSAN ready: {n} noise files at {MUSAN_DIR}")


def synthesize_rirs() -> None:
    """Synthesize a small RIR set with pyroomacoustics. No download required."""
    if RIR_DIR.exists() and any(RIR_DIR.glob("*.wav")):
        print(f"  RIRs already present at {RIR_DIR} — skipping.")
        return

    try:
        import pyroomacoustics as pra
    except ImportError:
        print("  ✗ pyroomacoustics not installed. Run: pip install pyroomacoustics")
        sys.exit(1)

    RIR_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    print(f"  Synthesizing {NUM_RIRS} room impulse responses ...")
    for i in range(NUM_RIRS):
        # Random shoebox room
        L = rng.uniform(3.0, 10.0)
        W = rng.uniform(3.0, 8.0)
        H = rng.uniform(2.5, 4.0)
        rt60 = rng.uniform(0.2, 0.7)

        try:
            absorption, max_order = pra.inverse_sabine(rt60, [L, W, H])
        except Exception:
            absorption, max_order = 0.3, 10

        room = pra.ShoeBox(
            [L, W, H],
            fs=SAMPLE_RATE,
            materials=pra.Material(absorption),
            max_order=int(max_order),
        )
        src = [rng.uniform(0.5, L - 0.5), rng.uniform(0.5, W - 0.5), rng.uniform(1.0, H - 0.5)]
        mic = [rng.uniform(0.5, L - 0.5), rng.uniform(0.5, W - 0.5), rng.uniform(1.0, H - 0.5)]
        room.add_source(src)
        room.add_microphone(mic)
        room.compute_rir()

        rir = np.asarray(room.rir[0][0], dtype=np.float32)
        peak = np.abs(rir).max()
        if peak > 0:
            rir = rir / peak

        sf.write(RIR_DIR / f"rir_{i:03d}.wav", rir, SAMPLE_RATE, subtype="FLOAT")

    print(f"  ✓ RIRs ready: {NUM_RIRS} files at {RIR_DIR}")


def main() -> None:
    print(f"Augmentation data root: {AUG_DIR}")
    print("\n[1/2] MUSAN noise subset")
    download_musan_subset()
    print("\n[2/2] Room Impulse Responses (synthesized)")
    synthesize_rirs()
    print("\nDone. training.ipynb will pick these up automatically on next run.")


if __name__ == "__main__":
    main()
