"""Generate navigable master catalog `papers/INDEX.md` from `papers/catalog.json`."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

AXIS_TITLES = {
    "01_jepa_foundations_and_anticollapse": "01 — JEPA 基石与防坍塌正则理论（Encoder / Regularizer 轴）",
    "02_action_world_models_and_lewm": "02 — 动作条件 JEPA 世界模型与 LeWorldModel 生态（Predictor / Loss 轴）",
    "03_memory_ssm_and_sequence_wm": "03 — 记忆机制、状态空间模型 SSM/Mamba 与长序列世界模型（Memory 轴）",
    "04_hierarchy_object_centric_and_causal": "04 — 时间分层（H-JEPA）、物体中心（Slot）与因果干预世界模型（Hierarchy / Object 轴）",
    "05_stochastic_flow_uncertainty_and_exploration": "05 — 随机动力学、Flow Matching、认知不确定性与内在探索（Stochastic / Exploration 轴）",
    "06_planning_policy_and_quasimetric_control": "06 — 隐空间规划、技能空间、策略先验与准度量控制（Planner / Value 轴）",
    "07_crafter_benchmarks_and_mathematical_unification": "07 — Crafter SOTA 世界模型标尺与数学融合基础理论（Benchmark / Phase 5 Fusion 轴）",
}


def main() -> None:
    root = Path("papers")
    catalog = json.loads((root / "catalog.json").read_text(encoding="utf-8"))

    by_axis: dict[str, list[dict]] = defaultdict(list)
    for rec in catalog:
        by_axis[rec["axis"]].append(rec)

    total_pdfs = sum(1 for r in catalog if r.get("pdf_local"))
    total_mb = sum(int(r.get("pdf_bytes", 0)) for r in catalog) / (1024**2)

    lines = [
        "# Crafter × JEPA 核心论文文献库总索引（Papers Library）",
        "",
        f"> 共收录 **{len(catalog)} 篇**经 arXiv 核验的经典与 2025–2026 前沿论文，其中已下载本地 PDF 原文 **{total_pdfs} 篇**（总计 **{total_mb:.1f} MB**），全部按 7 大研究与模块插槽功能轴组织。",
        "",
        "## 目录结构",
        "- `papers/INDEX.md`：本文献库总目录与快速导航表",
        "- `papers/notes/`：按 7 大功能轴提炼的公式级中文/双语研究笔记（直接供 Codex 检索与模块挖掘）",
        "- `papers/pdfs/`：按功能轴归档的 arXiv PDF 原文",
        "- `papers/papers.bib`：完整 BibTeX 引用库",
        "- `papers/catalog.json`：含全部摘要与本地路径的机器可读元数据",
        "",
        "## 按功能轴快速导航",
        "",
        "| 编号 | 研究功能轴 | 收录篇数 | 公式级研究笔记 |",
        "| :--- | :--- | :---: | :--- |",
    ]

    for axis_key, axis_title in AXIS_TITLES.items():
        cnt = len(by_axis.get(axis_key, []))
        lines.append(f"| `{axis_key[:2]}` | {axis_title} | {cnt} | [notes/{axis_key}.md](notes/{axis_key}.md) |")

    lines.append("")

    for axis_key, axis_title in AXIS_TITLES.items():
        items = by_axis.get(axis_key, [])
        lines.append(f"---")
        lines.append(f"## {axis_title}")
        lines.append(f"")
        lines.append(f"深度笔记：[notes/{axis_key}.md](notes/{axis_key}.md)")
        lines.append("")
        lines.append("| 标签 | 发布日期 | arXiv | 论文标题 | 本地 PDF |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for rec in sorted(items, key=lambda x: x["published"], reverse=True):
            aid = rec["arxiv_id"]
            tag = rec["tag"]
            pub = rec["published"]
            title = rec["title"].replace("|", "\\|")
            pdf_loc = rec.get("pdf_local")
            if pdf_loc:
                kb = int(rec.get("pdf_bytes", 0)) / 1024
                pdf_cell = f"[PDF ({kb/1024:.1f} MB)]({pdf_loc})" if kb >= 1024 else f"[PDF ({kb:.0f} KB)]({pdf_loc})"
            else:
                pdf_cell = f"[arXiv PDF]({rec['pdf_url']})"
            lines.append(f"| **{tag}** | `{pub}` | [{aid}]({rec['abs_url']}) | {title} | {pdf_cell} |")
        lines.append("")

    (root / "INDEX.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] Wrote papers/INDEX.md ({len(catalog)} papers, {total_pdfs} local PDFs, {total_mb:.1f} MB).")


if __name__ == "__main__":
    main()
