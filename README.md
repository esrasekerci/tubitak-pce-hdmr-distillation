# Knowledge Distillation into Functional Decompositions: Fidelity, Explanation Agreement, and Failure Modes

Reproducible code, mathematical verification unit tests, 5-fold cross-validation experiments, and IEEE-format LaTeX report for the MSc Candidate Research Assignment in the TÜBİTAK 1001 project on Explainable AI via Polynomial Chaos Expansion (PCE) and High-Dimensional Model Representation (HDMR) (Istanbul Technical University).

**Author:** Esra Şekerci  
**Report (IEEE Q1 format):** [`Sekerci_Esra.pdf`](Sekerci_Esra.pdf) (compiled from [`report/main.tex`](report/main.tex))

---

## Overview

We evaluate knowledge distillation from a frozen black-box **LightGBM** teacher (trained with inner-validation early stopping) on two real, named-feature tabular classification benchmarks from the UCI Machine Learning Repository:

| Dataset | Source | Samples ($n$) | Features ($d$) | Classes ($C$) | CV Protocol | Max $|r|$ |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| **Default of Credit Card Clients** | Yeh & Lien (2009) / OpenML `42477` | 30,000 | 23 | 2 | 5-fold Stratified CV | 0.951 |
| **UCI HAR Smartphones** | Anguita et al. (2013) / UCI `240` | 10,299 | 561 | 6 | 5-fold Subject-Disjoint GroupKFold (30 subjects) | 1.000 |

Two canonical second-order functional decomposition students are distilled from the frozen teacher's continuous log-odds $z_T(\mathbf{x})$ alongside direct-supervised EBM controls:
1. **Distilled $\text{GA}^2\text{M}$ / Explainable Boosting Machine (EBM)** (Lou et al., 2013; Tan et al., 2018): implemented via Microsoft `interpret-core` (`ExplainableBoostingRegressor`), learning non-parametric piecewise-constant univariate shape functions $f_j(x_j)$ and FAST-screened pairwise interaction surfaces $f_{ij}(x_i,x_j)$, swept across active functional term budgets $K$.
2. **Distilled Adaptive Sparse PCE-HDMR** (Rabitz & Aliş, 1999; Sudret, 2008; Blatman & Sudret, 2011): orthonormal Legendre polynomial basis in 2nd-order HDMR form on marginal PIT-transformed inputs, LARS term ordering, hybrid LARS-OLS refitting, analytical hat-matrix leave-one-out score ($Q^2_{\text{LOO}}$), and closed-form **analytical Sobol' sensitivity indices ($S_j, S_{T_j}$)**.

Global student explanations are compared against each other and against exact **TreeSHAP** (Lundberg et al., 2020) applied to the frozen teacher in the same log-odds space. Differences are evaluated via paired $t$-tests across folds and exact two-sided McNemar's tests on pooled out-of-fold predictions.

---

## Repository Structure

```text
.
├── Makefile                     # One-command reproducibility: make all | test | run | ablation | figures | report
├── README.md
├── requirements.txt
├── Sekerci_Esra.pdf             # Final compiled IEEEtran PDF (8 pages total; 7 pages excl. APA references)
├── src/
│   ├── config.py                # Centralized immutable experiment configuration
│   ├── datasets.py              # Reproducible UCI Credit Default & UCI HAR loaders (with subject IDs)
│   ├── students.py              # DistilledEBMGA2M, DistilledSparsePCEHDMR (Legendre-PIT & data-driven aPC)
│   ├── metrics.py               # Unified binary/multiclass fidelity, calibration, agreement & stat tests
│   ├── experiments.py           # 5-fold CV (Stratified & Subject-Disjoint) + controls + diagnostics
│   ├── apc_ablation.py          # 5-fold aPC-HDMR, Li et al. (2010) Gram variance & scale-matched ablation
│   └── make_figures.py          # Generates 5-fold mean +/- SD IEEE vector PDF figures
├── tests/
│   └── test_students.py         # 6 unit tests: Legendre, Ishigami Sobol', LOO, EBM pruning, aPC, Gram/Li identity
├── results/
│   ├── experiment_results.json  # Complete 5-fold CV numerical outputs & hypothesis tests
│   ├── apc_ablation_results.json # 5-fold aPC-HDMR, Gram partition & scale-matched agreement outputs
│   ├── fig1_tradeoff.pdf        # 5-fold Pareto curves & analytical Q^2_LOO
│   ├── fig2_explanations.pdf    # Top-10 Credit Default attributions & cross-dataset agreement
│   └── fig3_failures.pdf        # OOF margin-stratified failures & complexity-vs-SHAP curves
└── report/
    ├── main.tex                 # IEEEtran two-column LaTeX source (APA citations, Overleaf-compatible)
    ├── references.bib           # 18 live-verified peer-reviewed APA BibTeX entries (DOIs / URLs)
    └── figures/                 # Vector PDF figures included by main.tex
```

---

## How to Reproduce All Results

### Quick Start via `Makefile`

```bash
make test       # Run all 6 mathematical verification unit tests
make run        # Run full 5-fold CV pipeline (Credit Default & Subject-Disjoint HAR)
make ablation   # Run 5-fold aPC-HDMR, Gram variance & scale-matched agreement ablation
make figures    # Regenerate IEEE vector PDF figures
make report     # Compile report/main.tex and update Sekerci_Esra.pdf
make all        # Execute the entire end-to-end pipeline
```

### 1. Environment Setup (Python 3.10+)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run Mathematical Verification Unit Tests

```bash
python -m unittest discover -s tests -v
```

### 3. Run 5-Fold CV Experiments (Credit Default & Subject-Disjoint HAR)

```bash
python src/experiments.py
```

### 4. Regenerate IEEE Vector Figures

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

| Dataset | Model (Active Terms $K$) | Teacher Agr. | Logit $R^2$ | KL (nats) | Test Acc. | AUROC | Spearman $\rho$ vs. TreeSHAP |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Credit Default** ($d=23$) | Frozen LightGBM Teacher | 1.000 | 1.000 | 0.000 | 0.8213$\pm$0.0039 | 0.7839$\pm$0.0060 | — |
| **Credit Default** ($d=23$) | Ref. Distilled EBM ($K=32$) | **0.9844$\pm$0.0012** | **0.9537$\pm$0.0031** | **0.0043$\pm$0.0004** | **0.8197$\pm$0.0037** | **0.7821$\pm$0.0059** | **0.865$\pm$0.019** |
| **Credit Default** ($d=23$) | Ref. Distilled PCE ($K=32$) | 0.9799$\pm$0.0030 | 0.9019$\pm$0.0083 | 0.0087$\pm$0.0011 | 0.8189$\pm$0.0036 | 0.7762$\pm$0.0065 | 0.618$\pm$0.059 |
| **UCI HAR** ($d=561$, 6-class) | Frozen LightGBM Teacher | 1.000 | 1.000 | 0.000 | 0.9555$\pm$0.0201 | 0.9975$\pm$0.0028 | — |
| **UCI HAR** ($d=561$, 6-class) | Ref. Distilled EBM ($K=80$) | 0.8177$\pm$0.0249 | 0.5806$\pm$0.0369 | 0.5475$\pm$0.0833 | 0.8074$\pm$0.0300 | 0.9735$\pm$0.0107 | **0.604$\pm$0.024** |
| **UCI HAR** ($d=561$, 6-class) | Ref. Distilled PCE ($K=80$) | **0.9426$\pm$0.0143** | **0.8354$\pm$0.0196** | **0.1478$\pm$0.0509** | **0.9216$\pm$0.0270** | **0.9935$\pm$0.0050** | 0.328$\pm$0.033 |
| **UCI HAR** ($d=561$, 6-class) | Full Distilled EBM ($K=581$) | **0.9717$\pm$0.0105** | **0.9501$\pm$0.0062** | **0.0692$\pm$0.0362** | **0.9591$\pm$0.0199** | **0.9984$\pm$0.0013** | 0.648$\pm$0.020 |
