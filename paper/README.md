# ForgeJEPA LaTeX Paper Preprint (`paper/`)

Complete, self-contained LaTeX preprint manuscript written in standard ICLR / NeurIPS format:
> *ForgeJEPA: Additive-to-Subtractive Mathematical Unification and Compact Reconstruction-Free World Models on Crafter*

## Contents
- `main.tex` — Complete paper manuscript (Abstract, Introduction, Related Work with 32 verified citations, Stage I Additive-to-Subtractive Mathematical Forging with Proposition 1, Stage II `ForgeJEPA-RL v3` with Algorithm 1, Experiments with Tables 1–4 & exact Welch's $t$-tests, Limitations, and Appendices A–C with full hyperparameters & 22-achievement table).
- `references.bib` — 32 verified BibTeX references with exact authors, venues, and arXiv IDs.
- `figures/` — 5 true-vector PDF figures (plus 300-DPI PNG copies) generated deterministically from raw 5-seed `episodes.jsonl` logs via `scripts/render_paper_figures_pub.py`:
  - `fig1_architecture.{pdf,png}` — Two-stage ForgeJEPA architecture & single-chart unification diagram.
  - `fig2_sota_curves.{pdf,png}` — 5-seed Official Cumulative 1M & Sliding Last-100ep + Final Test 50 curves.
  - `fig3_pareto_and_loo.{pdf,png}` — Parameter-efficiency Pareto frontier (17M vs 200M) & Stage-I LOO falsification.
  - `fig4_achievements_22.{pdf,png}` — All 22 Crafter achievements official 1M unlock rates (5-seed mean $\pm$ std).
  - `fig5_imagination_and_qualitative.{pdf,png}` — Held-out Seed 90023 qualitative rollout + 15-step open-loop latent alignment & Critic $V(s)$/Reward $\hat{r}$ traces.

## Compile on Overleaf or Local TeX Live
- **Overleaf**: Upload the entire `paper/` folder and compile `main.tex` with `pdfLaTeX` (all 5 figures are crisp vector `.pdf` files).
- **Local TeX Live**:
  ```bash
  cd paper
  pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
  ```
