# Speaker Notes & Q&A Cheat Sheet (M&MSA 2026 Defense — 12 Slides, ~6:35)

Target pacing: **6:25–6:45** (safely under the strict 7:00 limit). Synchronized 1-to-1 with the 12-slide [MMSA_Final_Presentation.pdf](MMSA_Final_Presentation.pdf).

---

## Slide-by-Slide Script

### Slide 1 — Title (0:15)
"Hi everyone. Today Majed Naser and I are presenting our M&MSA 2026 project: classifying human-written vs. AI-generated Russian academic texts with a fixed Logistic Regression model, and testing which preprocessing steps actually improve prediction."

### Slide 2 — Study Design: 1,949 Russian Academic Texts (0:35)
"Our dataset has 1,949 Russian academic excerpts: 929 pre-LLM human texts — 604 CyberLeninka law articles and 325 university law theses — and 1,020 sections generated on the same topics by three local LLMs: GigaChat (400), YandexGPT (400), and Qwen (220).
To prevent trivial length leakage, long human theses were sliced to length-matched body excerpts. Each text is described by **22 features — 15 continuous and 7 discrete** — covering word/sentence length, burstiness, lexical diversity, Shannon entropy, clichés, legal references, and binary markers like `has_yo`. Note one important caveat up front: each source belongs to a single class, so source style can influence predictions — we test that explicitly later."

### Slide 3 — Does Standardizing the Inputs Help? (0:35)
"We used one fixed 80/20 stratified split — 1,559 training texts and 390 separate test texts — across all three labs. Inside training, 5-fold cross-validation compares all 31 candidates by validation log-loss, with every preprocessing step fitted strictly inside each training fold.
On the test set, a properly converged Logistic Regression on original scales gets F1 0.9305 and log-loss 0.1914. Simply standardizing all 22 inputs (`Scaling only`) immediately lifts F1 to 0.9448 and cuts log-loss to 0.1661."

### Slide 4 — Lab 1: Which Features Distinguish the Classes? (0:30)
"In Lab 1, we audited every feature individually for class contrasts, missingness, and extreme tails. Two clear domain signals stand out: generated texts average 11.0 predefined cliché matches vs. 4.1 for humans, while human law texts average 12.3 specific legal references vs. 6.5.
We also found structural missingness: 22.2% of training texts contain no parentheses, leaving `mean_paren_len` undefined. So we pair median imputation with a binary missingness indicator."

### Slide 5 — Lab 1: Did Removing Unusual Texts Help? (0:35)
"Next we tested a natural hypothesis: does removing 36 unusual PDF-flagged rows from training help? On the holdout test set, it actually **hurt** badly — log-loss jumped from 0.1689 to 0.3181, because removing extreme rows from training left the model uncalibrated on extreme test texts (and we never drop test rows).
Adding capping (Winsorization/IQR) reduced the damage back to 0.1797 (and 0.1711 for our CV-selected `IQR median indicator`), yet plain standardized inputs still led at 0.1661."

### Slide 6 — Lab 2: Can Fewer Features Still Separate the Classes? (0:35)
"In Lab 2, we started from the Lab 1 cleanup model (`IQR median indicator`, ROC-AUC 0.982) and tested multivariate structure — including VIF pruning, GMM clustering, PCA, Factor Analysis, and UMAP.
The UMAP plot shows clear separation between human genres and the three LLMs. However, compressing features via unsupervised PCA (15 components, 95% variance) dropped test ROC-AUC to 0.962, and 5-factor Varimax FA dropped it to 0.916 — confirming the lecture point that maximizing feature variance discards class-discriminative signal."

### Slide 7 — Lab 2: What If Features Work Better Together? (0:30)
"Since Logistic Regression is linear in its inputs, we tested whether pairwise products and squares — like `mean_word_len × cliche_count` — help, expanding 23 inputs to 299 polynomial features.
Here regularization is decisive: weak regularization ($C = 10$) overfit badly (log-loss 0.4393), while stronger L2 regularization ($C = 0.1$, `Polynomial C01`) won 5-fold training CV and achieved test log-loss 0.1668."

### Slide 8 — Lab 2: Bayesian Networks — Does Long-Word Share Add Information? (0:30)
"We also learned a Bayesian Network DAG across all 22 discretized predictors plus the target using Hill-Climbing (BIC, BDeu smoothing) to inspect conditional dependencies.
One neat finding: on its own, `long_word_ratio` is strongly linked to AI authorship ($p < 0.001$), but once we condition on `mean_word_len`, the association weakens to $p = 0.109$. Using just the 11-feature Markov Blanket around the target still reached ROC-AUC 0.979, and BN-based minority sampling preserved 97.7% recall on Qwen."

### Slide 9 — Lab 3: Does the Polynomial Model Reliably Win? (0:40)
"In Lab 3, we tested whether the differences are statistically reliable. Across all 31 candidates on 10 stratified test blocks, the omnibus Friedman test rejects equal ranks ($p < 0.001$ on every metric), driven by weak models like FA and unregularized polynomials.
However, after Holm correction, pairwise Wilcoxon, paired t-tests, and exact McNemar tests between our top finalists are **not** significant (`Holm p = 1.0`). The 5,000-resample paired bootstrap 95% confidence intervals show why: `Polynomial C01` minus `Scaling only` spans `-0.0446` to `+0.0616`, and minus `Lab 1 cleanup` spans `-0.0449` to `+0.0452` — both intervals clearly cross zero."

### Slide 10 — Lab 3: What If the Source Is New to the Model? (0:30)
"Remember our caveat from Slide 2: each source has only one class. To test robustness, we withheld each of the 5 sources in turn from training, refit on the other four, and measured log-loss on the omitted source.
`Standardized inputs` achieved lower log-loss than the 299-feature polynomial model on **3 of 5** held-out sources — especially on GigaChat (1.15 vs. 1.87) and YandexGPT (0.14 vs. 1.11)."

### Slide 11 — Lab 3: How Much Does the Prior Change the Result? (0:30)
"For Bayesian model comparison, we fit Laplace-integrated Gaussian-prior logistic counterparts (verified against numerical quadrature) comparing the 300-parameter polynomial model against the 24-parameter Lab 1 model, and varied the coefficient prior SD.
Under tight shrinkage ($\text{SD} = 1.0$), log predictive Bayes factor is $+11.50$ (favoring polynomials); at $\text{SD} = 2.5$ it drops to $+2.30$ ($\text{BF} \approx 10$); and under a diffuse prior ($\text{SD} = 5.0$), it flips to $-2.74$ in favor of the simpler Lab 1 model. Reporting prior sensitivity prevents overclaiming."

### Slide 12 — Conclusion: We Would Start by Standardizing the Inputs (0:25)
"To wrap up: for academic texts from these sources, **standardized inputs** (22 features, F1 0.9448, log-loss 0.1661) is our practical recommendation. The CV-selected 299-feature polynomial model achieves nearly identical test scores (F1 0.9403, log-loss 0.1668), with paired intervals crossing zero and weaker transfer on 3 of 5 held-out sources. Thank you — we're happy to answer questions!"

---

## Likely Instructor Questions & Concise Answers

1. **Why recommend `Scaling only` instead of `Polynomial C01` or `Combined`?**
   > `Scaling only` uses 22 interpretable features (vs. 299), has slightly better holdout F1 (`0.9448` vs. `0.9403`) and log-loss (`0.1661` vs. `0.1668`), a paired 95% CI crossing zero, and lower loss on 3 of 5 held-out sources. We didn't pick `Combined` because 5-fold training CV selected `Polynomial C01` — we don't cherry-pick on the test set.
2. **Why did removing 36 noisy training rows hurt log-loss (`0.1689 -> 0.3181`)?**
   > Because we never drop holdout test rows. Removing extreme rows only from training narrowed the training distribution, leaving the classifier overconfident on extreme test observations; capping test tails with training cutoffs brought log-loss back to `0.1797`.
3. **Why did Friedman reject $H_0$ ($p < 0.001$) while Holm-adjusted pairwise tests gave $p = 1.0$?**
   > Friedman compares all 31 candidates simultaneously, so weak models (Factor Analysis, PCA, Poly C10) drive the omnibus rejection. Among the top finalists (`Scaling only`, `IQR median indicator`, `Polynomial C01`), differences are small relative to the 390-text holdout.
4. **Why does the Bayesian evidence flip sign with prior SD?**
   > `Polynomial C01` has 300 parameters vs. 24 for Lab 1. Tight priors ($\text{SD} = 1.0$) strongly regularize the 300 weights and favor polynomials ($\log\text{BF} = +11.50$); wide priors ($\text{SD} = 5.0$) apply a heavier Occam's-razor penalty across 300 dimensions, flipping $\log\text{BF}$ to $-2.74$ in favor of the simpler model.
5. **Why didn't you report $R^2$ or MAE?**
   > Those are regression metrics. Our task is binary classification (`is_ai` $\in \{0, 1\}$), so we report all required classification metrics (Accuracy, Precision, Recall, F1, ROC-AUC) plus PR-AUC, Log-Loss, and Brier Score.
