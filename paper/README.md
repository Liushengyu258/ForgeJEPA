# ForgeJEPA LaTeX Paper Preprint (`paper/`)

This directory contains the complete, self-contained LaTeX preprint draft for **ForgeJEPA**:
> *ForgeJEPA: Additive-to-Subtractive Mathematical Unification and Compact Reconstruction-Free World Models on Crafter*

## Files
- `main.tex` — Complete paper manuscript (Abstract, Intro, Additive-to-Subtractive Mathematical Forging, `ForgeJEPA-RL` v3 architecture, Tables 1–2, 5-Seed Ablation, Figures 1–4, Limitations).
- `references.bib` — Clean BibTeX bibliography.
- `figures/` — High-resolution figures regenerated directly from raw 5-seed `episodes.jsonl` logs and checkpoints via `scripts/render_paper_figures.py`:
  - `fig1_sota_curves.png` — Exact 5-seed Official Cumulative 1M & Last-100ep curves (`v3` vs `v2` vs literature).
  - `fig2_pareto_and_achievements.png` — Parameter-Efficiency Pareto Frontier (17M vs 200M) & 22-achievement cumulative unlock breakdown.
  - `fig3_v3_storyboard.png` — Live Held-out Test milestone filmstrip (`Seed 999` 29.12% & `Seed 137` 28.33%).
  - `fig4_latent_imagination_v3.png` — 15-step open-loop latent imagination cosine alignment & predicted reward spike sync.

## Compile Locally or on Overleaf
- **Overleaf**: Zip or upload the entire `paper/` directory and compile `main.tex` with `pdfLaTeX`.
- **Local TeX Live**:
  ```bash
  cd paper
  pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
  ```
