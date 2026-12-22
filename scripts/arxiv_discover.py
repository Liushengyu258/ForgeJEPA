"""Query official arXiv API to verify exact IDs & discover recent JEPA / World-Model / Crafter papers."""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
USER_AGENT = "CrafterJEPA-ResearchBot/1.0 (mailto:research@local)"

SEED_IDS = [
    # Axis 1: Core JEPA & Anti-Collapse Theory
    "2301.08243",  # I-JEPA
    "2404.08471",  # V-JEPA
    "2506.09985",  # V-JEPA 2 & V-JEPA 2-AC
    "2603.14482",  # V-JEPA 2.1
    "2511.08544",  # LeJEPA / SIGReg
    "2605.26379",  # When Does LeJEPA Learn a World Model?
    "2602.01456",  # Rectified LpJEPA
    "2608.27395",  # LeVJEPA
    "2512.10942",  # VL-JEPA
    "2105.04906",  # VICReg
    "2210.07224",  # VICRegL
    "2103.03230",  # Barlow Twins
    "2006.07733",  # BYOL
    # Axis 2: Action-Conditioned JEPA & Latent Planning
    "2502.14819",  # PLDM (Planning with Latent Dynamics Models)
    "2411.04983",  # DINO-WM
    "2310.16828",  # TD-MPC2
    "2203.04955",  # TD-MPC
    "2110.06169",  # IQL (Implicit Q-Learning)
    "2304.01203",  # QRL (Quasimetric Reinforcement Learning)
    # Axis 3: Hierarchical, Object-Centric & Causal JEPA
    "2610.06805",  # H-JEPA
    "2610.28074",  # Slot-JEPA
    "2602.11389",  # Causal-JEPA (C-JEPA)
    "2006.15055",  # Slot Attention
    # Axis 4: Memory, SSM & Sequence World Models
    "2410.08893",  # Drama (Mamba-Enabled MBRL 7M)
    "2403.04253",  # R2I (Recall to Imagine, SSM world model)
    "2406.05427",  # Decision Mamba
    "2312.00752",  # Mamba
    "2405.21060",  # Mamba-2
    # Axis 5: Crafter & Generative / Stochastic World Models
    "2109.06780",  # Crafter benchmark
    "2301.04104",  # DreamerV3
    "2509.24527",  # Dreamer 4
    "2209.00588",  # IRIS
    "2406.19320",  # Delta-IRIS
    "2310.09615",  # STORM
    "2507.04075",  # EMERALD (MaskGIT Crafter SOTA)
    "2405.12399",  # DIAMOND
    "2005.05960",  # Plan2Explore (Intrinsic exploration in world models)
    "2209.06266",  # TWM (Transformers are Sample-Efficient World Models? Check ID!)
]

TITLE_QUERIES = [
    'ti:"LeWorldModel"',
    'ti:"ExAbs-JEPA"',
    'ti:"Skill-JEPA"',
    'ti:"MA-JEPA"',
    'ti:"SkyJEPA"',
    'ti:"EB-JEPA"',
    'ti:"MoP-JEPA"',
    'ti:"Transformers are Sample-Efficient World Models"',
    'ti:"TransDreamer"',
    'ti:"Quasimetric" AND (ti:"JEPA" OR abs:"JEPA")',
    'ti:"JEPA" AND (ti:"World Model" OR ti:"World Models" OR ti:"Planning" OR ti:"Reinforcement" OR ti:"Control")',
    'ti:"JEPA" AND (ti:"Collapse" OR ti:"Energy" OR ti:"Stochastic" OR ti:"Diffusion" OR ti:"Flow" OR ti:"Memory")',
    'abs:"Crafter" AND abs:"world model"',
]


def fetch_atom(url: str) -> list[dict]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        xml_bytes = resp.read()
    root = ET.fromstring(xml_bytes)
    entries = []
    for entry in root.findall("atom:entry", ATOM_NS):
        raw_id = entry.findtext("atom:id", "", ATOM_NS).strip()
        if "/abs/" not in raw_id:
            continue
        arxiv_id = raw_id.split("/abs/")[-1]
        base_id = arxiv_id.split("v")[0]
        title = " ".join(entry.findtext("atom:title", "", ATOM_NS).split())
        summary = " ".join(entry.findtext("atom:summary", "", ATOM_NS).split())
        published = entry.findtext("atom:published", "", ATOM_NS)[:10]
        updated = entry.findtext("atom:updated", "", ATOM_NS)[:10]
        authors = [a.findtext("atom:name", "", ATOM_NS).strip() for a in entry.findall("atom:author", ATOM_NS)]
        cats = [c.attrib.get("term", "") for c in entry.findall("atom:category", ATOM_NS)]
        entries.append(
            {
                "arxiv_id": base_id,
                "versioned_id": arxiv_id,
                "title": title,
                "authors": authors,
                "published": published,
                "updated": updated,
                "categories": cats,
                "abstract": summary,
                "abs_url": f"https://arxiv.org/abs/{base_id}",
                "pdf_url": f"https://arxiv.org/pdf/{base_id}.pdf",
            }
        )
    return entries


def main() -> None:
    found: dict[str, dict] = {}

    # 1. Batch-fetch all seed IDs
    print(f"[1/2] Fetching {len(SEED_IDS)} seed arXiv IDs...")
    for i in range(0, len(SEED_IDS), 20):
        chunk = ",".join(SEED_IDS[i : i + 20])
        url = f"https://export.arxiv.org/api/query?id_list={chunk}&max_results=50"
        for item in fetch_atom(url):
            found[item["arxiv_id"]] = item
        time.sleep(1.0)
    print(f"      Verified {len(found)} seed papers.")

    # 2. Run title & discovery queries
    print(f"[2/2] Running {len(TITLE_QUERIES)} targeted discovery queries...")
    for q in TITLE_QUERIES:
        max_r = 25 if ("OR" in q and "Crafter" not in q) else 15
        params = urllib.parse.urlencode(
            {
                "search_query": q,
                "start": 0,
                "max_results": max_r,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            }
        )
        url = f"https://export.arxiv.org/api/query?{params}"
        try:
            items = fetch_atom(url)
            added = 0
            for item in items:
                if item["arxiv_id"] not in found:
                    found[item["arxiv_id"]] = item
                    added += 1
            print(f"      Query `{q[:60]}` -> {len(items)} hits ({added} new)")
        except Exception as exc:
            print(f"      [WARN] Query `{q[:50]}` failed: {exc}")
        time.sleep(1.5)

    out_dir = Path("papers")
    out_dir.mkdir(parents=True, exist_ok=True)
    sorted_papers = sorted(found.values(), key=lambda x: x["published"], reverse=True)
    (out_dir / "discovered_raw.json").write_text(
        json.dumps(sorted_papers, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[TOTAL] Discovered & verified {len(sorted_papers)} unique arXiv papers -> papers/discovered_raw.json")
    for p in sorted_papers:
        print(f"  {p['published']} | {p['arxiv_id']:10s} | {p['title']}")


if __name__ == "__main__":
    main()
