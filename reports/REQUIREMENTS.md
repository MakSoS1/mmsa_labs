# Assignment requirement coverage

The three assignment PDFs in the parent directory are authoritative. Report page numbers may change during regeneration; named sections below remain stable.

| Requirement | Notebook evidence | PDF report evidence |
|---|---|---|
| Same dataset, continuous and discrete predictors, original fixed split | All notebooks, setup and data integrity | Each introduction and evaluation design |
| Simple baseline and refitted logistic model | Lab 1, candidate comparison | Lab 1, training selection and holdout comparison |
| Descriptive statistics for every variable | Lab 1, data integrity and descriptive statistics | Lab 1, Appendix A |
| Distribution plots and outliers | Lab 1, all histograms and boxplots, transformation diagnostic | Lab 1, Appendices B and C |
| Missingness, noise, outlier treatment, transforms and scaling with justification | Lab 1, candidate methods and rationale | Lab 1, univariate methods and justification |
| Correlation matrices and predictor/target scatter or relationship plots | Lab 2, correlations and target relationships | Lab 2, relationships and correlation appendices |
| VIF and redundancy reduction | Lab 2, multicollinearity and VIF candidate | Lab 2, dependencies and training comparison |
| PCA, t-SNE, UMAP and factor analysis | Lab 2, latent structure and manifold cells | Lab 2, latent representations and manifold appendices |
| Clustering | Lab 2, K-means, GMM and Ward diagnostics | Lab 2, clustering appendix |
| Interactions, polynomials, binning and feature selection | Lab 2, fold-local comparison | Lab 2, feature engineering and results |
| Bayesian-network structure, conditional dependence and application | Lab 2, network, conditional tests, blanket and augmentation | Lab 2, Bayesian networks and dependency graph |
| Compare baseline, univariate and multivariate candidates | Lab 3, complete model inventory | Lab 3, classical metrics |
| Friedman, Nemenyi, Wilcoxon and paired t-tests | Lab 3, required statistical tests | Lab 3, hypotheses, paired tests and Appendix A |
| Statistical hypotheses, statistics, p-values and interpretation | Lab 3, test descriptions and output tables | Lab 3, hypotheses, adjusted comparisons and raw-test appendix |
| Best univariate and multivariate Bayesian comparison | Lab 3, prior sensitivity and Laplace evidence | Lab 3, Bayesian model comparison |
| Visualization of statistical distributions | Lab 3, block plots and Nemenyi matrix | Lab 3, Appendix C |
| Notebook and PDF per assignment | Three executed notebooks at repository root | Three regenerated reports at repository root |

Additional checks include paired bootstrap confidence intervals, exact McNemar tests, Holm adjustment, subgroup diagnostics, training split sensitivity, leakage boundary checks and a numerical check of the evidence integration.

Known limits are explicit rather than hidden: the test set was already inspected; the raw corpora and collection details are absent; predictive evidence conditions on selected feature representations; statistical power is limited by the fixed test size. These limitations cannot be removed by polishing wording or changing a random split.
