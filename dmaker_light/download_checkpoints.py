"""Fetch the 12 pre-trained ResNet-18 checkpoints used in the paper.

The 6 Stage A v2 checkpoints (CIFAR-vehicle multi-view) and the 6 Stage B Lite
checkpoints (3D geometric renders) total ~150 MB.  We do not commit them to
the source tree; instead, we publish them as a single GitHub Release asset
and download them on demand.

Usage:
    python -m dmaker_light.download_checkpoints
    python -m dmaker_light.download_checkpoints --skip-geometric
    python -m dmaker_light.download_checkpoints --release-tag v1.0.0

If the release URL is unreachable (e.g. running in an air-gapped environment),
the script prints clear instructions for retraining locally with
``train.train_resnet18`` and ``experiments.run_uav_swarm_geometric``.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path


# Replace this with the actual GitHub release once the repository is public.
# The release should contain a single tarball named
# ``dmaker_light_checkpoints_<TAG>.tar.gz`` whose layout is:
#   checkpoints/
#     summary.json
#     uav0_noise0.00.pt
#     ... uav5_noise0.30.pt
#   checkpoints_geometric/
#     summary.json
#     uav0_geom_noise0.00.pt
#     ... uav5_geom_noise0.30.pt
RELEASE_URL_TEMPLATE = (
    "https://github.com/MarkusHaoranZhang/dmaker_light/releases/download/"
    "{tag}/dmaker_light_checkpoints_{tag}.tar.gz"
)
EXPECTED_SHA256 = None  # fill in once the release is published


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--release-tag", default="v1.0.0")
    p.add_argument("--out-dir", default=".",
                   help="Where to extract the checkpoint folders into.")
    p.add_argument("--skip-cifar", action="store_true",
                   help="Do not extract the Stage A v2 (CIFAR) checkpoints.")
    p.add_argument("--skip-geometric", action="store_true",
                   help="Do not extract the Stage B Lite (3D) checkpoints.")
    args = p.parse_args()

    url = RELEASE_URL_TEMPLATE.format(tag=args.release_tag)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / f"d_maker_checkpoints_{args.release_tag}.tar.gz"

    print(f"Downloading {url}")
    print(f"  -> {archive}")
    try:
        urllib.request.urlretrieve(url, archive)
    except urllib.error.URLError as e:
        print(f"\nFailed to download checkpoints: {e}", file=sys.stderr)
        print(
            "\nThe release URL is currently a placeholder.  To regenerate the\n"
            "checkpoints locally, run:\n"
            "  python -m dmaker_light.train.train_resnet18\n"
            "  python -m dmaker_light.experiments.run_uav_swarm_geometric\n"
            "Both scripts populate the corresponding checkpoint directories.\n",
            file=sys.stderr,
        )
        return 1

    if EXPECTED_SHA256 is not None:
        actual = _sha256(archive)
        if actual != EXPECTED_SHA256:
            print(f"\nChecksum mismatch.\n  expected: {EXPECTED_SHA256}\n  actual:   {actual}",
                  file=sys.stderr)
            return 2

    print(f"Extracting to {out_dir}")
    with tarfile.open(archive, "r:gz") as tf:
        names = tf.getnames()
        if args.skip_cifar:
            names = [n for n in names if not n.startswith("checkpoints/")]
        if args.skip_geometric:
            names = [n for n in names if not n.startswith("checkpoints_geometric/")]
        for n in names:
            tf.extract(n, out_dir)
    archive.unlink(missing_ok=True)
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
