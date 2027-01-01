# ForgeJEPA LaTeX Preprint (`paper/`)

Complete, self-contained 20-page LaTeX preprint manuscript and compiled camera-ready PDF:
> *ForgeJEPA: Compact Reconstruction-Free World Models via Shared Latent Geometry*

## Contents
- `main.pdf` — Compiled 20-page PDF preprint (visually verified across all pages, zero table overflow, zero undefined citations).
- `main.tex` — Complete manuscript covering Stage~I Pruning & Shared Latent Geometry (including the Section 3.3 `HUD-MultiScale-ViT` negative-synergy case study and Proposition 1), Stage~II `ForgeJEPA-RL v3` (Algorithm 1), Experiments (Tables 1–5 including the complete 2×2 Encoder × Replay-Ratio factorial and 5-seed `B2: v3 w/o Shared Geometry` ablation at $p=0.033$), 5-point Limitations, and Appendices A–C.
- `references.bib` — 59 verified BibTeX references covering classical MBRL/RL/SSL foundations and 2024–2026 JEPA world-model literature.
- `figures/` — 5 publication-grade vector PDF figures (+ 300-DPI PNG copies):
  - `fig1_architecture.{tex,pdf,png}` — Native TikZ two-stage architecture & single-chart unification diagram.
  - `fig2_sota_curves.{pdf,png}` — 5-seed Official Cumulative 1M & Sliding Last-100ep + Final Test 50 curves from all 10 raw `episodes.jsonl` logs.
  - `fig3_pareto_and_loo.{pdf,png}` — Parameter-efficiency Pareto frontier (17M vs 200M) & Stage-I LOO falsification.
  - `fig4_achievements_22.{pdf,png}` — All 22 Crafter achievements official 1M unlock rates (5-seed mean $\pm$ std).
  - `fig5_imagination_and_qualitative.{pdf,png}` — Held-out Seed 90023 qualitative rollout + 15-step open-loop latent alignment (`0.985 → 0.901`) & Critic $\hat{V}(s)$ / Reward $\hat{r}$ traces.

## Compile Locally or on Overleaf
- **Overleaf**: Upload the `paper/` folder and compile `main.tex` with `pdfLaTeX`.
- **Tectonic**:
  ```bash
  cd paper/figures && tectonic fig1_architecture.tex
  cd .. && tectonic main.tex
  ```
- **TeX Live**:
  ```bash
  cd paper
  pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
  ```
