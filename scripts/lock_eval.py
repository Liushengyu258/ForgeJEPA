"""Generate or verify the SHA256 lock manifest for `eval/` and frozen dataset metadata."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.integrity import verify_integrity, write_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Lock or verify Referee SHA256 manifest.")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing manifest.")
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default=None,
        help="Optional relative dataset directory whose metadata.json should also be locked.",
    )
    args = parser.parse_args()

    if args.verify_only:
        res = verify_integrity(REPO_ROOT, strict=True)
        print(f"[OK] Integrity verified across {res['checked_files']} locked files.")
    else:
        ds_dir = Path(args.dataset_dir) if args.dataset_dir else None
        out = write_manifest(REPO_ROOT, dataset_dir=ds_dir)
        res = verify_integrity(REPO_ROOT, strict=True)
        print(f"[LOCKED] Wrote {out} ({res['checked_files']} files tracked & verified).")


if __name__ == "__main__":
    main()
