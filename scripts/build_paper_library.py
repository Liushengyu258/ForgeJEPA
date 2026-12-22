"""Curate the ~75 core JEPA / World-Model / Crafter papers into 7 axes, download PDFs, and build BibTeX."""

from __future__ import annotations

import json
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
USER_AGENT = "CrafterJEPA-ResearchBot/1.0 (mailto:research@local)"

# Curated mapping: axis_folder -> list of (arxiv_id, short_tag)
CURATED_AXES: dict[str, list[tuple[str, str]]] = {
    "01_jepa_foundations_and_anticollapse": [
        ("2301.08243", "I-JEPA"),
        ("2404.08471", "V-JEPA"),
        ("2506.09985", "V-JEPA-2"),
        ("2603.14482", "V-JEPA-2.1"),
        ("2511.08544", "LeJEPA-SIGReg"),
        ("2608.27395", "LeVJEPA"),
        ("2602.01456", "Rectified-LpJEPA"),
        ("2609.35288", "Lambda-JEPA-Spectral"),
        ("2610.03587", "AVL-JEPA-CausalCollapse"),
        ("2607.26924", "Temporally-Centered-SIGReg"),
        ("2611.08989", "LEF-JEPA-LatentEnergyFields"),
        ("2605.26379", "When-LeJEPA-Learns-WM"),
        ("2105.04906", "VICReg"),
        ("2210.01571", "VICRegL"),
        ("2103.03230", "Barlow-Twins"),
        ("2006.07733", "BYOL"),
    ],
    "02_action_world_models_and_lewm": [
        ("2603.19312", "LeWorldModel"),
        ("2606.26217", "Fast-LeWorldModel"),
        ("2502.14819", "PLDM"),
        ("2612.28528", "A2-JEPA-ActionDynamics"),
        ("2612.22331", "Drift-JEPA"),
        ("2612.07779", "Action-Grounding-JEPA"),
        ("2610.31716", "LeWM-Local-Action-Geometry"),
        ("2612.22322", "Planning-from-Imitation-JEPA"),
        ("2611.40543", "LiND-JEPA-LinearNonlinear"),
        ("2611.39434", "SE-JEPA-SelfEvolving"),
        ("2603.07083", "Dreamer-CDP"),
        ("2411.04983", "DINO-WM"),
        ("2310.16828", "TD-MPC2"),
        ("2203.04955", "TD-MPC"),
    ],
    "03_memory_ssm_and_sequence_wm": [
        ("2611.38780", "LeMemoire-Memory-JEPA"),
        ("2611.36798", "SReWAM-JEPA-TTT-Memory"),
        ("2410.08893", "Drama-Mamba-7M-WM"),
        ("2403.04253", "R2I-Recall-to-Imagine-SSM"),
        ("2406.05427", "Decision-Mamba"),
        ("2312.00752", "Mamba"),
        ("2405.21060", "Mamba-2-SSD"),
        ("2502.00466", "EDELINE-LinearTime-Memory-WM"),
    ],
    "04_hierarchy_object_centric_and_causal": [
        ("2610.06805", "H-JEPA-Hierarchical-WM"),
        ("2612.07358", "ExAbs-JEPA-ExecAware"),
        ("2612.03235", "Mid-JEPA-MultiscaleGoal"),
        ("2607.12547", "MindTheGap-Hierarchical-LeWM"),
        ("2610.28074", "Slot-JEPA"),
        ("2602.11389", "Causal-JEPA"),
        ("2612.26477", "Inertial-JEPA-ObjectCentric"),
        ("2006.15055", "Slot-Attention"),
        ("2611.39342", "Recursive-SelfModels-JEPA"),
        ("2611.24115", "Embodied-Graph-Relational-WM"),
    ],
    "05_stochastic_flow_uncertainty_and_exploration": [
        ("2608.29029", "Flow-JEPA"),
        ("2611.34830", "Epistemic-Uncertainty-JEPA-vs-RSSM"),
        ("2607.04978", "Qantara-BridgeFlow-JEPA"),
        ("2610.12407", "Diffusion-Steering-MPC-JEPA"),
        ("2611.29609", "JEPA-Shield-Conformal"),
        ("2503.21047", "Change-Based-Intrinsic-Motivation-WM"),
        ("2505.16787", "EnterTheVoid-Entropy-Planning"),
        ("2005.05960", "Plan2Explore"),
    ],
    "06_planning_policy_and_quasimetric_control": [
        ("2611.26825", "Skill-JEPA"),
        ("2609.09630", "JEPA-Policy"),
        ("2612.27309", "LeShell-GaussianShell-Planning"),
        ("2612.01869", "GoalMetrics-LeWM-Planning"),
        ("2612.21260", "Preplay-Planner-Frozen-JEPA"),
        ("2612.11606", "ShortHops-LongPlans-JEPA"),
        ("2602.12245", "Intrinsic-Energy-JEPA-Quasimetric"),
        ("2304.01203", "QRL-Quasimetric-RL"),
        ("2110.06169", "IQL-Implicit-QLearning"),
    ],
    "07_crafter_benchmarks_and_mathematical_unification": [
        ("2109.06780", "Crafter-Benchmark"),
        ("2301.04104", "DreamerV3"),
        ("2509.24527", "Dreamer-4"),
        ("2507.04075", "EMERALD-Crafter-SOTA"),
        ("2310.09615", "STORM"),
        ("2209.00588", "IRIS"),
        ("2406.19320", "Delta-IRIS"),
        ("2405.12399", "DIAMOND"),
        ("2506.17103", "TransDreamerV3"),
        ("2607.13612", "SIGReg-Variational-Free-Energy"),
        ("2612.18975", "Topology-Steerability-VJEPA2"),
        ("2612.20225", "Deletion-Tuning-Subtractive-JEPA"),
    ],
}


def fetch_missing_ids(missing_ids: list[str]) -> dict[str, dict]:
    if not missing_ids:
        return {}
    url = f"https://export.arxiv.org/api/query?id_list={','.join(missing_ids)}&max_results=50"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        root = ET.fromstring(resp.read())
    res: dict[str, dict] = {}
    for entry in root.findall("atom:entry", ATOM_NS):
        raw_id = entry.findtext("atom:id", "", ATOM_NS).strip()
        if "/abs/" not in raw_id:
            continue
        base_id = raw_id.split("/abs/")[-1].split("v")[0]
        res[base_id] = {
            "arxiv_id": base_id,
            "versioned_id": raw_id.split("/abs/")[-1],
            "title": " ".join(entry.findtext("atom:title", "", ATOM_NS).split()),
            "authors": [a.findtext("atom:name", "", ATOM_NS).strip() for a in entry.findall("atom:author", ATOM_NS)],
            "published": entry.findtext("atom:published", "", ATOM_NS)[:10],
            "updated": entry.findtext("atom:updated", "", ATOM_NS)[:10],
            "categories": [c.attrib.get("term", "") for c in entry.findall("atom:category", ATOM_NS)],
            "abstract": " ".join(entry.findtext("atom:summary", "", ATOM_NS).split()),
            "abs_url": f"https://arxiv.org/abs/{base_id}",
            "pdf_url": f"https://arxiv.org/pdf/{base_id}.pdf",
        }
    return res


def download_pdf(pdf_url: str, dest: Path, retries: int = 3) -> tuple[bool, int]:
    if dest.exists() and dest.stat().st_size > 10_000:
        with dest.open("rb") as fh:
            if fh.read(4) == b"%PDF":
                return True, dest.stat().st_size
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(pdf_url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            if len(data) > 10_000 and data[:4] == b"%PDF":
                dest.write_bytes(data)
                return True, len(data)
        except Exception:
            time.sleep(2.0 * (attempt + 1))
    return False, 0


def make_bib_key(tag: str, year: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9]+", "_", tag).strip("_").lower()
    return f"{clean}_{year}"


def main() -> None:
    papers_root = Path("papers")
    raw_path = papers_root / "discovered_raw.json"
    raw_list = json.loads(raw_path.read_text(encoding="utf-8"))
    raw_by_id = {p["arxiv_id"]: p for p in raw_list}

    all_wanted = [aid for items in CURATED_AXES.values() for aid, _ in items]
    missing = [aid for aid in all_wanted if aid not in raw_by_id]
    if missing:
        print(f"[Fetch] Retrieving {len(missing)} missing metadata entries from arXiv: {missing}")
        raw_by_id.update(fetch_missing_ids(missing))

    catalog: list[dict] = []
    bib_entries: list[str] = []
    ok_count = 0
    fail_list: list[str] = []
    total_bytes = 0

    total_papers = len(all_wanted)
    idx = 0
    for axis, items in CURATED_AXES.items():
        for aid, tag in items:
            idx += 1
            meta = raw_by_id.get(aid)
            if not meta:
                print(f"  [SKIP] Metadata not found for {aid} ({tag})")
                fail_list.append(f"{aid}:{tag}")
                continue

            pdf_rel = Path("pdfs") / axis / f"{aid}_{tag}.pdf"
            pdf_abs = papers_root / pdf_rel
            ok, nbytes = download_pdf(meta["pdf_url"], pdf_abs)
            if ok:
                ok_count += 1
                total_bytes += nbytes
                status = f"OK ({nbytes / 1024:.0f} KB)"
            else:
                fail_list.append(f"{aid}:{tag}")
                status = "FAILED"

            if idx % 10 == 0 or not ok or idx == total_papers:
                print(f"  [{idx:02d}/{total_papers}] {axis[:2]} | {aid} | {tag:30s} -> {status}", flush=True)

            rec = dict(meta)
            rec["axis"] = axis
            rec["tag"] = tag
            rec["pdf_local"] = pdf_rel.as_posix() if ok else None
            rec["pdf_bytes"] = nbytes
            catalog.append(rec)

            year = meta["published"][:4]
            bkey = make_bib_key(tag, year)
            authors_bib = " and ".join(meta["authors"])
            title_bib = meta["title"].replace("{", "").replace("}", "")
            bib_entries.append(
                f"@article{{{bkey},\n"
                f"  title={{{{{title_bib}}}}},\n"
                f"  author={{{authors_bib}}},\n"
                f"  journal={{arXiv preprint arXiv:{aid}}},\n"
                f"  year={{{year}}},\n"
                f"  url={{{meta['abs_url']}}}\n"
                f"}}\n"
            )
            # Polite delay only when freshly downloaded
            if status != "FAILED":
                time.sleep(0.8)

    (papers_root / "catalog.json").write_text(
        json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (papers_root / "papers.bib").write_text("\n".join(bib_entries), encoding="utf-8")

    print(
        f"\n[DONE] Cataloged {len(catalog)} papers | Downloaded {ok_count}/{total_papers} PDFs "
        f"({total_bytes / (1024**2):.1f} MB) | Failed: {len(fail_list)}"
    )
    if fail_list:
        print("Failed list:", fail_list)


if __name__ == "__main__":
    main()
