# Knowledge Distillation into Analytically Decomposable Students (PCE-HDMR vs. Decision Trees)

Reproducible code, experiments, and LaTeX report for the MSc Candidate Research Assignment in the TÜBİTAK 1001 project on Explainable AI via Polynomial Chaos Expansion (PCE) and High-Dimensional Model Representation (HDMR) (Istanbul Technical University).

**Author:** Esra Şekerci  
**Report:** [`Sekerci_Esra.pdf`](Sekerci_Esra.pdf) (compiled from [`report/main.tex`](report/main.tex))

---

## Overview

We train and freeze a high-capacity black-box teacher (**LightGBM** GBDT) on two real scientific tabular classification benchmarks from the UCI Machine Learning Repository (fetched via OpenML):

| Dataset | Source | Samples ($n$) | Features ($d$) | Pos. Rate | Max $|r|$ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **MAGIC Gamma Telescope** | UCI / OpenML ID `1120` | 19,020 | 10 | 64.8% | 0.976 |
| **Musk (Version 2)** | UCI / OpenML ID `1116` | 6,598 | 166 | 15.4% | 0.986 |

We then distill the frozen teacher's log-odds $z_T(\mathbf{x})$ into two contrasting interpretable student families:
1. **Distilled Decision Tree** (Craven & Shavlik, 1996): depth-constrained regression tree (`max_depth` sweep $d \in \{2, \dots, 15\}$) with variance-reduction feature importances.
2. **Distilled Sparse PCE-HDMR** (Rabitz & Aliş, 1999; Sudret, 2008; Blatman & Sudret, 2011): orthonormal Legendre polynomial basis in 2nd-order HDMR form on marginal PIT-transformed inputs, selected via Least Angle Regression (LARS) and refitted via hybrid LARS-OLS (sparsity budget $K$ sweep), yielding **analytical first-order ($S_j$) and total-order ($S_{T_j}$) Sobol' sensitivity indices**.

Both students' global explanations are compared against each other and against exact **TreeSHAP** (Lundberg et al., 2020) applied to the frozen teacher.

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── Sekerci_Esra.pdf             # Final compiled report (8 pages excl. references)
├── src/
│   ├── datasets.py              # Reproducible UCI/OpenML dataset loaders with local caching
│   ├── students.py              # DistilledDecisionTree & DistilledSparsePCEHDMR implementations
│   ├── experiments.py           # Full pipeline: teacher, distillation sweeps, TreeSHAP, diagnostics
│   └── make_figures.py          # Generates publication-quality PDF figures from saved JSON results
├── results/
│   ├── experiment_results.json  # Complete numerical outputs of all sweeps & diagnostics
│   ├── fig1_tradeoff.pdf        # Interpretability–fidelity Pareto curves
│   ├── fig2_explanations.pdf    # Global feature attributions & cross-dataset agreement
│   └── fig3_failures.pdf        # Boundary-margin failures & complexity–agreement curves
└── report/
    ├── main.tex                 # LaTeX source for Parts A and B
    ├── references.bib           # 17 peer-reviewed BibTeX entries with DOIs / stable URLs
    └── figures/                 # Vector PDF figures included by main.tex
```

---

## How to Reproduce All Results

### 1. Environment Setup (Python 3.10+)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run Full Experiments

This downloads and caches MAGIC Gamma Telescope and Musk v2 into `data/`, trains the frozen LightGBM teachers (fixed `random_state=42`, stratified 70/15/15 split), runs both student complexity sweeps, computes TreeSHAP attributions and failure diagnostics, and writes `results/experiment_results.json`:

```bash
python src/experiments.py
```

*(Runtime: ~15–30 seconds on a standard laptop CPU.)*

### 3. Regenerate Figures

```bash
python src/make_figures.py
```

This writes `fig1_tradeoff.pdf`, `fig2_explanations.pdf`, and `fig3_failures.pdf` into both `report/figures/` and `results/`.

### 4. Compile the LaTeX Report

Requires a standard TeX distribution (`pdflatex`, `bibtex`, `latexmk`):

```bash
cd report
latexmk -pdf -interaction=nonstopmode main.tex
cp main.pdf ../Sekerci_Esra.pdf
```

---

## Key Quantitative Summary

| Dataset | Model (Reference) | Teacher Agr. | Logit $R^2$ | KL (nats) | Test Acc. | Spearman $\rho$ vs. TreeSHAP |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **MAGIC** ($d=10$) | Frozen LightGBM Teacher | 1.0000 | 1.0000 | 0.0000 | 0.8843 | — |
| **MAGIC** ($d=10$) | Distilled Tree ($d=5, L=32$) | 0.8896 | 0.7863 | 0.1323 | 0.8195 | 0.869 |
| **MAGIC** ($d=10$) | Sparse PCE-HDMR ($K=32$) | **0.9190** | **0.8361** | **0.0726** | **0.8503** | 0.697 |
| **Musk v2** ($d=166$) | Frozen LightGBM Teacher | 1.0000 | 1.0000 | 0.0000 | 0.9929 | — |
| **Musk v2** ($d=166$) | Distilled Tree ($d=6, L=46$) | 0.9465 | **0.8065** | 0.2815 | 0.9414 | 0.277 |
| **Musk v2** ($d=166$) | Sparse PCE-HDMR ($K=80$) | **0.9515** | 0.7879 | **0.1646** | **0.9444** | **0.366** |
