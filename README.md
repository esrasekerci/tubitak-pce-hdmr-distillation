# Knowledge Distillation into Analytically Decomposable Students (PCE-HDMR vs. CART)

Reproducible code, mathematical verification unit tests, 5-fold stratified cross-validation experiments, and IEEE-format LaTeX report for the MSc Candidate Research Assignment in the TÜBİTAK 1001 project on Explainable AI via Polynomial Chaos Expansion (PCE) and High-Dimensional Model Representation (HDMR) (Istanbul Technical University).

**Author:** Esra Şekerci  
**Report (IEEE format):** [`Sekerci_Esra.pdf`](Sekerci_Esra.pdf) (compiled from [`report/main.tex`](report/main.tex))

---

## Overview

We evaluate knowledge distillation from a frozen black-box **LightGBM** teacher (trained with inner-validation early stopping) across **5-fold stratified cross-validation** on two real scientific tabular benchmarks from the UCI Machine Learning Repository (fetched via OpenML):

| Dataset | Source | Samples ($n$) | Features ($d$) | Pos. Rate | Max $|r|$ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **MAGIC Gamma Telescope** | UCI / OpenML ID `1120` | 19,020 | 10 | 64.8% | 0.976 |
| **Musk (Version 2)** | UCI / OpenML ID `1116` | 6,598 | 166 | 15.4% | 0.986 |

Two contrasting interpretable student families are distilled from the frozen teacher's continuous log-odds $z_T(\mathbf{x})$ alongside direct-supervised (non-distilled) controls:
1. **Distilled Decision Tree (CART Logit Distillation)** (Buciluǎ et al., 2006; Gou et al., 2021): depth-constrained CART regression tree (`max_depth` sweep $d \in \{2,\dots,15\}$) with normalized variance-reduction importances.
2. **Distilled Sparse PCE-HDMR** (Rabitz & Aliş, 1999; Sudret, 2008; Blatman & Sudret, 2011): orthonormal Legendre polynomial basis in 2nd-order HDMR form on marginal PIT-transformed inputs, LARS term ordering, hybrid LARS-OLS refitting, analytical hat-matrix leave-one-out score ($Q^2_{\text{LOO}}$), and closed-form **analytical first-order ($S_j$) and total-order ($S_{T_j}$) Sobol' sensitivity indices**.

Global student explanations are compared against each other and against exact **TreeSHAP** (Lundberg et al., 2020) applied to the frozen teacher in the same log-odds space. Differences are evaluated using paired $t$-tests across folds and exact two-sided McNemar's tests on pooled out-of-fold predictions.

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── Sekerci_Esra.pdf             # Final compiled IEEEtran PDF (<=8 pages excl. references)
├── src/
│   ├── config.py                # Centralized immutable experiment configuration
│   ├── datasets.py              # Reproducible UCI/OpenML dataset loaders with local caching
│   ├── students.py              # DistilledDecisionTree & DistilledSparsePCEHDMR (LARS-OLS, LOO, Sobol')
│   ├── metrics.py               # Fidelity, calibration (Brier, ECE), agreement, paired t/Wilcoxon/McNemar tests
│   ├── experiments.py           # 5-fold stratified CV pipeline + direct controls + runtime & orthogonality
│   └── make_figures.py          # Generates 5-fold mean +/- SD vector PDF figures
├── tests/
│   └── test_students.py         # Unit tests: Legendre orthonormality, Ishigami Sobol' truth, hat-matrix LOO
├── results/
│   ├── experiment_results.json  # Complete 5-fold CV numerical outputs & statistical test results
│   ├── fig1_tradeoff.pdf        # 5-fold Pareto curves & analytical Q^2_LOO
│   ├── fig2_explanations.pdf    # 5-fold feature attributions & pairwise agreement
│   └── fig3_failures.pdf        # OOF margin-stratified failures & complexity-vs-SHAP curves
└── report/
    ├── main.tex                 # IEEEtran two-column LaTeX source (Overleaf-compatible)
    ├── references.bib           # 20 peer-reviewed BibTeX entries with DOIs / stable URLs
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

### 2. Run Mathematical Verification Unit Tests

Verifies orthonormal Legendre polynomials, exact recovery of closed-form Ishigami Sobol' indices (Sudret, 2008), and agreement between analytical hat-matrix LOO MSE and brute-force LOO refitting (Blatman & Sudret, 2011):

```bash
python -m unittest discover -s tests -v
```

### 3. Run 5-Fold Stratified CV Experiments

Downloads and caches MAGIC Gamma Telescope and Musk v2 into `data/`, trains frozen LightGBM teachers, runs complexity sweeps and direct-supervised controls, computes TreeSHAP attributions and statistical hypothesis tests, and writes `results/experiment_results.json`:

```bash
python src/experiments.py
```

### 4. Regenerate Figures

```bash
python src/make_figures.py
```

### 5. Compile the IEEE LaTeX Report

```bash
cd report
latexmk -pdf -interaction=nonstopmode main.tex
cp main.pdf ../Sekerci_Esra.pdf
```

---

## 5-Fold CV Quantitative Summary (Mean $\pm$ SD)

| Dataset | Model (Reference) | Teacher Agr. | Logit $R^2$ | KL (nats) | Test Acc. | AUROC | Spearman $\rho$ vs. TreeSHAP |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **MAGIC** ($d=10$) | Frozen LightGBM Teacher | 1.000 | 1.000 | 0.000 | 0.8829$\pm$0.0055 | 0.9381$\pm$0.0037 | — |
| **MAGIC** ($d=10$) | Distilled Tree ($d=5, L=32$) | 0.8848$\pm$0.0092 | 0.7833$\pm$0.0093 | 0.1380$\pm$0.0106 | 0.8263$\pm$0.0057 | 0.8663$\pm$0.0041 | 0.788$\pm$0.088 |
| **MAGIC** ($d=10$) | Sparse PCE-HDMR ($K=32$) | **0.9081$\pm$0.0087** | **0.8376$\pm$0.0191** | **0.0817$\pm$0.0089** | **0.8486$\pm$0.0069** | **0.9006$\pm$0.0048** | 0.766$\pm$0.061 |
| **Musk v2** ($d=166$) | Frozen LightGBM Teacher | 1.000 | 1.000 | 0.000 | 0.9927$\pm$0.0041 | 0.9998$\pm$0.0001 | — |
| **Musk v2** ($d=166$) | Distilled Tree ($d=6, L\approx 49$) | **0.9497$\pm$0.0102** | **0.7875$\pm$0.0250** | 0.3594$\pm$0.0356 | **0.9457$\pm$0.0066** | 0.9531$\pm$0.0079 | 0.194$\pm$0.056 |
| **Musk v2** ($d=166$) | Sparse PCE-HDMR ($K=80$) | 0.9435$\pm$0.0050 | 0.7615$\pm$0.0208 | **0.2354$\pm$0.0341** | 0.9398$\pm$0.0072 | **0.9701$\pm$0.0110** | **0.386$\pm$0.035** |
