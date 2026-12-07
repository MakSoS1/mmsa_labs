# MMSA — Data quality and logistic classification of academic texts

Authors: Maksim Kostromitin and Majed Naser.

This revision asks which univariate and multivariate interventions improve classification on the supplied 1,949-document Russian academic-text feature table. It replaces the earlier non-converged baseline, preprocessing leakage in cross-validation, incomplete candidate comparison, and overstated statistical conclusions.

## Verified results

Candidates are selected by five-fold **training** log-loss. All learned preprocessing is fitted within each fold. The original 390 test IDs are unchanged. This holdout was inspected during earlier development, so its comparisons are exploratory.

| Model | Features | Accuracy | F1 | ROC_AUC | LogLoss |
| --- | --- | --- | --- | --- | --- |
| Raw converged | 22 | 0.9256 | 0.9305 | 0.9771 | 0.1914 |
| Scaling only | 22 | 0.9410 | 0.9448 | 0.9831 | 0.1661 |
| IQR median indicator | 23 | 0.9256 | 0.9308 | 0.9824 | 0.1711 |
| Polynomial C01 | 299 | 0.9359 | 0.9403 | 0.9843 | 0.1668 |
| Full yeo-johnson | 23 | 0.9282 | 0.9330 | 0.9807 | 0.1781 |


Selected univariate model: **IQR median indicator**. Selected multivariate model: **Polynomial C01**. These labels reflect training validation, not the largest test score.

For future texts from these sources, scaling alone is a reasonable working choice. It uses 22 features and achieves F1 0.9448 and log-loss 0.1661. Training validation selected the 299-feature polynomial model, whose holdout log-loss is 0.1668. Its paired 95% interval versus scaling spans a loss reduction of 0.0446 through an increase of 0.0616. This is a practical simplicity recommendation. The interval leaves room for differences in either direction.

The selected polynomial model changes log-loss by -0.0044 relative to the selected univariate model (paired 95% interval -0.0449 to +0.0452). The historical combined model has a larger observed change relative to the historical full univariate model, -0.0379 (interval -0.0727 to -0.0023). Its retrospective Holm-adjusted Wilcoxon p-value is 0.234. At prior SD 2.5, the predictive Bayes factor for the polynomial Bayesian counterpart relative to the univariate counterpart is 10. The direction favors the polynomial counterpart under this prior.

Training-selected multivariate model **Polynomial C01** has holdout log-loss 0.1668, versus 0.1711 for **IQR median indicator**. F1 is 0.9403 versus 0.9308. F1: paired t Holm p=1, Wilcoxon Holm p=1; ROC_AUC: paired t Holm p=1, Wilcoxon Holm p=1; NegLogLoss: paired t Holm p=1, Wilcoxon Holm p=1. Across the declared prior widths, approximate log predictive Bayes factors range from -2.74 to 11.50; positive values favor the multivariate Bayesian counterpart. These comparisons do not support an automatic progression from more preprocessing to better prediction. Interpret metric-specific paired intervals, corrected tests, and prior sensitivity together. The already-inspected holdout and unverified raw corpus provenance limit confirmatory claims.

## Deliverables

- `Lab1_Univariate.ipynb` and `Lab1_Report.pdf`: full per-variable analysis, fold-local preprocessing comparison and ablation.
- `Lab2_Multivariate.ipynb` and `Lab2_Report.pdf`: correlations including target, scatterplots, VIF, PCA, factors, t-SNE, UMAP, clustering, feature engineering and Bayesian networks.
- `Lab3_Evaluation.ipynb` and `Lab3_Report.pdf`: all candidates, Friedman/Nemenyi and paired tests, Holm adjustment, 5,000 paired bootstraps, exact McNemar tests, split sensitivity and Bayesian prior sensitivity.
- `MMSA_Final_Presentation.pptx` and `.pdf`: synchronized presentation.
- `results/`: generated metrics, predictions with document IDs, tests and execution records.
- `reports/DATA_AND_METHODS.md`: provenance limits and full feature definitions.
- `reports/REQUIREMENTS.md`: requirement-to-evidence mapping.
- `analysis/`: reusable preprocessing, model and inference implementations; notebooks contain the study flow and interpretation.

## Reproduction

Tested with Python 3.10. Create a virtual environment and install `requirements.txt`. The CPU PyTorch wheel is specified in the lock file; no GPU is needed.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/run_notebooks.py
.venv/bin/python scripts/validate_analysis.py
.venv/bin/python scripts/build_reports.py
```

Run from the repository root. Notebook execution uses fresh kernels and limits numerical-library threads to one. `scripts/make_notebooks.py` regenerates notebook source and clears outputs; use it only before a full rerun. Runtime varies by machine.

The committed CSV and original split suffice for all notebooks. Rebuilding source features requires the five absent JSONL files expected by `build_dataset.py`. Corpus dates, generator identities and collection claims cannot be independently verified from this repository. No general-purpose AI-detection or causal-authorship claim is made.

## Revisions and interpretation

Negative method results are retained. Scaling, cleaning and increased model flexibility are distinguished. The Bayesian comparison uses Laplace-integrated Gaussian-prior logistic counterparts and reports prior sensitivity, conditional on selected representations. It is not the former point-estimate likelihood ratio.

Human authorship is retained from the original submission. Revisions used AI coding assistance; the authors should confirm their contributions and course-specific disclosure requirements.
