"""Extract clean per-page text from top 18 core PDFs into `papers/extracted/` for deep formula analysis."""

from __future__ import annotations

from pathlib import Path

import fitz  # PyMuPDF

CORE_PDFS = [
    # Batch A: Anti-Collapse & Action Dynamics
    "01_jepa_foundations_and_anticollapse/2511.08544_LeJEPA-SIGReg.pdf",
    "02_action_world_models_and_lewm/2603.19312_LeWorldModel.pdf",
    "01_jepa_foundations_and_anticollapse/2607.26924_Temporally-Centered-SIGReg.pdf",
    "02_action_world_models_and_lewm/2612.28528_A2-JEPA-ActionDynamics.pdf",
    "01_jepa_foundations_and_anticollapse/2610.03587_AVL-JEPA-CausalCollapse.pdf",
    "02_action_world_models_and_lewm/2612.22331_Drift-JEPA.pdf",
    "02_action_world_models_and_lewm/2611.40543_LiND-JEPA-LinearNonlinear.pdf",
    "02_action_world_models_and_lewm/2606.26217_Fast-LeWorldModel.pdf",
    # Batch B: Memory, Hierarchy, Object, Stochastic & Crafter SOTA
    "03_memory_ssm_and_sequence_wm/2611.38780_LeMemoire-Memory-JEPA.pdf",
    "03_memory_ssm_and_sequence_wm/2611.36798_SReWAM-JEPA-TTT-Memory.pdf",
    "04_hierarchy_object_centric_and_causal/2610.06805_H-JEPA-Hierarchical-WM.pdf",
    "04_hierarchy_object_centric_and_causal/2612.26477_Inertial-JEPA-ObjectCentric.pdf",
    "04_hierarchy_object_centric_and_causal/2610.28074_Slot-JEPA.pdf",
    "05_stochastic_flow_uncertainty_and_exploration/2608.29029_Flow-JEPA.pdf",
    "07_crafter_benchmarks_and_mathematical_unification/2507.04075_EMERALD-Crafter-SOTA.pdf",
    "02_action_world_models_and_lewm/2603.07083_Dreamer-CDP.pdf",
    # Batch C: Quasimetric & Mathematical Unification
    "07_crafter_benchmarks_and_mathematical_unification/2607.13612_SIGReg-Variational-Free-Energy.pdf",
    "06_planning_policy_and_quasimetric_control/2602.12245_Intrinsic-Energy-JEPA-Quasimetric.pdf",
    "07_crafter_benchmarks_and_mathematical_unification/2612.20225_Deletion-Tuning-Subtractive-JEPA.pdf",
    "06_planning_policy_and_quasimetric_control/2612.27309_LeShell-GaussianShell-Planning.pdf",
]


def main() -> None:
    pdf_root = Path("papers/pdfs")
    out_root = Path("papers/extracted")
    out_root.mkdir(parents=True, exist_ok=True)

    for rel in CORE_PDFS:
        src = pdf_root / rel
        if not src.exists():
            print(f"[MISS] {src}")
            continue
        doc = fitz.open(src)
        pages_text = []
        # Extract up to first 14 pages (full main paper + key method/hyperparam appendix)
        max_p = min(len(doc), 14)
        for pno in range(max_p):
            txt = doc[pno].get_text("text")
            pages_text.append(f"\n--- PAGE {pno + 1}/{len(doc)} ---\n{txt}")
        out_file = out_root / (src.stem + ".txt")
        out_file.write_text("\n".join(pages_text), encoding="utf-8")
        print(f"[OK] {src.stem:45s} | pages={max_p:2d}/{len(doc):2d} | chars={out_file.stat().st_size:,}")


if __name__ == "__main__":
    main()
