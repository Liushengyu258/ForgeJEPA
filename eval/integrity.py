"""SHA256 Integrity Guard for Read-Only Referee Suite (`eval/`) and Dataset Config."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

MANIFEST_REL_PATH = Path("eval/sha256_manifest.json")
LOCKED_EXTRA_FILES = [
    Path("configs/data_and_eval.yaml"),
]


class IntegrityViolationError(RuntimeError):
    """Raised when a locked referee or config file fails SHA256 verification."""


def compute_normalized_sha256(file_path: Path) -> str:
    """Compute SHA256 normalizing CRLF -> LF so Windows and WSL2 hashes match identically."""
    raw = file_path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def collect_locked_files(repo_root: Path) -> list[Path]:
    eval_dir = repo_root / "eval"
    files = sorted(p.relative_to(repo_root) for p in eval_dir.rglob("*.py"))
    for extra in LOCKED_EXTRA_FILES:
        if (repo_root / extra).exists():
            files.append(extra)
    return sorted(files, key=lambda p: p.as_posix())


def build_manifest(repo_root: Path, dataset_dir: Path | None = None) -> dict:
    tracked: dict[str, str] = {}
    for rel in collect_locked_files(repo_root):
        tracked[rel.as_posix()] = compute_normalized_sha256(repo_root / rel)

    if dataset_dir is not None:
        meta_path = repo_root / dataset_dir / "metadata.json"
        if meta_path.exists():
            tracked[meta_path.relative_to(repo_root).as_posix()] = compute_normalized_sha256(meta_path)

    return {
        "version": "2.0",
        "tracked_files": tracked,
    }


def write_manifest(repo_root: Path, dataset_dir: Path | None = None) -> Path:
    manifest = build_manifest(repo_root, dataset_dir=dataset_dir)
    out_path = repo_root / MANIFEST_REL_PATH
    out_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path


def verify_integrity(repo_root: Path, strict: bool = True) -> dict:
    """Verify all locked files against `eval/sha256_manifest.json`."""
    manifest_path = repo_root / MANIFEST_REL_PATH
    if not manifest_path.exists():
        msg = f"Referee SHA256 manifest missing at {manifest_path}. Run `scripts/lock_eval.py` first."
        if strict:
            raise IntegrityViolationError(msg)
        return {"verified": False, "reason": msg}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tracked: dict[str, str] = manifest.get("tracked_files", {})

    # 1. Check no untracked .py files were added inside eval/
    current_eval_py = {p.as_posix() for p in collect_locked_files(repo_root)}
    manifest_eval_py = {k for k in tracked if k.startswith("eval/") or k.startswith("configs/")}
    unexpected = sorted(current_eval_py - manifest_eval_py)
    if unexpected:
        msg = f"Untracked files detected in locked referee directories: {unexpected}"
        if strict:
            raise IntegrityViolationError(msg)
        return {"verified": False, "reason": msg}

    # 2. Verify every tracked file hash
    mismatches: list[str] = []
    for rel_str, expected_hash in tracked.items():
        fpath = repo_root / Path(rel_str)
        if not fpath.exists():
            mismatches.append(f"MISSING: {rel_str}")
            continue
        actual_hash = compute_normalized_sha256(fpath)
        if actual_hash != expected_hash:
            mismatches.append(f"MODIFIED: {rel_str} (expected {expected_hash[:12]}..., got {actual_hash[:12]}...)")

    if mismatches:
        msg = "Referee integrity violation!\n  " + "\n  ".join(mismatches)
        if strict:
            raise IntegrityViolationError(msg)
        return {"verified": False, "mismatches": mismatches}

    return {"verified": True, "checked_files": len(tracked)}
