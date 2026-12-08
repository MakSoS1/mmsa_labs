"""Generate clean, self-contained, human-readable notebooks for Labs 1-3.

Each notebook contains only the imports, helper functions, and analysis steps it
actually uses, split logically across cells and formatted to PEP 8.
"""

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(src: str):
    return nbf.v4.new_code_cell(src.strip())


def write_nb(name: str, cells: list):
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata.kernelspec = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nbf.write(nb, ROOT / name)
    print(f"Wrote {name} ({len(cells)} cells)")


# =============================================================================
# SHARED CLEAN BLOCKS (ONLY INCLUDED WHERE ACTUALLY USED)
# =============================================================================

COMMON_DATA_BLOCK = """
ROOT = Path.cwd()
for folder in ("results", "figures", "reports"):
    (ROOT / folder).mkdir(exist_ok=True)

CONT = [
    "mean_word_len",
    "long_word_ratio",
    "mean_sent_len",
    "sent_len_std",
    "ttr",
    "hapax_ratio",
    "nominal_ratio",
    "comma_rate",
    "words_per_comma",
    "digit_ratio",
    "upper_ratio",
    "cyrillic_ratio",
    "char_entropy",
    "word_entropy",
    "mean_paren_len",
]
DISC = [
    "sent_count",
    "cliche_count",
    "enum_count",
    "summary_count",
    "specific_ref_count",
    "has_yo",
    "has_quotes",
]
FEATURES = CONT + DISC


def find_data_file(filename: str) -> Path:
    for candidate in (ROOT / "data" / filename, ROOT / filename, ROOT.parent / "data" / filename):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find {filename} in ./data/ or ./")


def load_data():
    df_all = pd.read_csv(find_data_file("ai_human_academic_raw.csv"))
    splits = np.load(find_data_file("split_indices.npz"))
    tr = df_all.iloc[splits["train_idx"]].copy()
    te = df_all.iloc[splits["test_idx"]].copy()
    assert not (set(tr["doc_id"]) & set(te["doc_id"]))
    assert df_all["doc_id"].is_unique and len(te) == 390
    return df_all, tr, te


def noise_mask(X: pd.DataFrame) -> np.ndarray:
    return (
        (X["cyrillic_ratio"].fillna(0) < 0.70)
        | (X["upper_ratio"] > 1.0)
        | (X["comma_rate"] > 1.0)
        | (X["mean_sent_len"] > 150.0)
    ).to_numpy()


def save_json(rel_path: str, obj) -> None:
    (ROOT / rel_path).write_text(
        json.dumps(obj, indent=2, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    )


def savefig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(ROOT / "figures" / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.savefig(ROOT / "figures" / f"{name}.pdf", bbox_inches="tight")
    plt.show()
"""

METRICS_AND_CV_BLOCK = """
def compute_metrics(y_true, prob) -> dict[str, float]:
    pred = prob >= 0.5
    return {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred),
        "F1": f1_score(y_true, pred),
        "ROC_AUC": roc_auc_score(y_true, prob),
        "PR_AUC": average_precision_score(y_true, prob),
        "LogLoss": log_loss(y_true, prob, labels=[0, 1]),
        "Brier": brier_score_loss(y_true, prob),
    }


def evaluate_cv(candidates: dict, X: pd.DataFrame, y, folds=None) -> pd.DataFrame:
    if folds is None:
        folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
    y_arr = np.asarray(y)
    rows = []
    for name, cfg in candidates.items():
        print(f"Training-only CV: {name}", flush=True)
        for fold_idx, (itr, ival) in enumerate(folds):
            model = StudyModel(**cfg).fit(X.iloc[itr], y_arr[itr])
            prob = model.predict_proba(X.iloc[ival])[:, 1]
            rows.append(
                {
                    "Model": name,
                    "Fold": fold_idx,
                    "Features": len(model.names_),
                    **compute_metrics(y_arr[ival], prob),
                }
            )
    return pd.DataFrame(rows)


def fit_candidates(candidates: dict, tr: pd.DataFrame, te: pd.DataFrame):
    rows = []
    predictions = te[["doc_id", "source_model", "is_ai"]].reset_index(drop=True).copy()
    fitted = {}
    for name, cfg in candidates.items():
        print(f"Final fit: {name}", flush=True)
        model = StudyModel(**cfg).fit(tr, tr["is_ai"])
        prob = model.predict_proba(te)[:, 1]
        fitted[name] = model
        predictions[name] = prob
        rows.append(
            {
                "Model": name,
                "Features": len(model.names_),
                "Train_removed": model.n_removed_,
                "Converged": model.converged_,
                **compute_metrics(te["is_ai"], prob),
            }
        )
    return pd.DataFrame(rows), predictions, fitted
"""

COMPARE_PLOT_BLOCK = """
def compare_plot(table: pd.DataFrame, name: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, max(5, 0.3 * len(table))))
    ordered = table.sort_values("LogLoss", ascending=False)
    axes[0].barh(ordered["Model"], ordered["LogLoss"], color="#0072B2")
    axes[0].set_xlabel("Holdout log-loss (lower is better)")
    axes[0].set_xlim(left=0)
    axes[1].barh(ordered["Model"], ordered["F1"], color="#D55E00")
    axes[1].set_xlabel("Holdout F1 (higher is better)")
    axes[1].set_xlim(0, 1)
    savefig(name)
"""

# Univariate-only StudyModel for Lab 1 (no unused PCA/GMM/BN branches)
STUDY_MODEL_UNIVARIATE = """
class StudyModel(ClassifierMixin, BaseEstimator):
    \"\"\"Fold-local univariate preprocessing + Logistic Regression.\"\"\"

    def __init__(
        self,
        prep="scale",
        C=1.0,
        transform="none",
        clip="none",
        clean=False,
        indicator=False,
        impute="median",
        scaler="standard",
        seed=42,
    ):
        self.prep = prep
        self.C = C
        self.transform = transform
        self.clip = clip
        self.clean = clean
        self.indicator = indicator
        self.impute = impute
        self.scaler = scaler
        self.seed = seed

    def _base(self, X: pd.DataFrame, fit: bool = False) -> np.ndarray:
        if fit:
            if self.prep in ("raw", "scale"):
                self.imputer_ = SimpleImputer(strategy="constant", fill_value=0)
            elif self.impute == "iterative":
                self.imputer_ = IterativeImputer(random_state=self.seed, max_iter=20)
            else:
                self.imputer_ = SimpleImputer(strategy="median")
            self.imputer_.fit(X[FEATURES])

        frame = pd.DataFrame(
            self.imputer_.transform(X[FEATURES]),
            columns=FEATURES,
            index=X.index,
        )
        if self.indicator:
            frame["has_parens"] = X["mean_paren_len"].notna().astype(float)

        if fit:
            self.names_base_ = list(frame.columns)
            if self.clip == "winsor":
                self.lo_ = frame[CONT].quantile(0.01)
                self.hi_ = frame[CONT].quantile(0.99)
            elif self.clip == "iqr":
                q1 = frame[CONT].quantile(0.25)
                q3 = frame[CONT].quantile(0.75)
                iqr = q3 - q1
                self.lo_ = q1 - 1.5 * iqr
                self.hi_ = q3 + 1.5 * iqr

        if self.clip != "none":
            frame[CONT] = frame[CONT].clip(self.lo_, self.hi_, axis=1)

        if fit:
            self.skewed_ = [
                c
                for c in CONT + DISC[:5]
                if c != "char_entropy" and abs(frame[c].skew()) > 0.75 and frame[c].nunique() > 2
            ]
            self.power_ = None
            if self.transform in ("yeo-johnson", "box-cox"):
                self.power_ = PowerTransformer(method=self.transform, standardize=False)
                vals = (
                    frame[self.skewed_].clip(lower=0) + 1e-5
                    if self.transform == "box-cox"
                    else frame[self.skewed_]
                )
                self.power_.fit(vals)

        if self.transform == "log":
            frame[self.skewed_] = np.log1p(frame[self.skewed_].clip(lower=0))
        elif self.transform == "sqrt":
            frame[self.skewed_] = np.sqrt(frame[self.skewed_].clip(lower=0))
        elif self.power_ is not None:
            vals = (
                frame[self.skewed_].clip(lower=0) + 1e-5
                if self.transform == "box-cox"
                else frame[self.skewed_]
            )
            frame[self.skewed_] = self.power_.transform(vals)

        if fit:
            scaler_map = {
                "standard": StandardScaler,
                "robust": RobustScaler,
                "minmax": MinMaxScaler,
            }
            self.scale_ = None if self.prep == "raw" else scaler_map[self.scaler]().fit(frame)

        return frame.to_numpy() if self.scale_ is None else self.scale_.transform(frame)

    def fit(self, X: pd.DataFrame, y):
        y_arr = np.asarray(y)
        mask = ~noise_mask(X) if self.clean else np.ones(len(X), dtype=bool)
        if self.impute == "delete":
            mask &= X[FEATURES].notna().all(axis=1).to_numpy()
        self.n_removed_ = int((~mask).sum())

        arr = self._base(X.loc[mask], fit=True)
        self.names_ = self.names_base_.copy()
        y_fit = y_arr[mask]

        max_iter = 20000 if self.prep == "raw" else 5000
        self.model_ = LogisticRegression(
            C=self.C,
            max_iter=max_iter,
            tol=1e-8,
            random_state=self.seed,
        ).fit(arr, y_fit)
        self.converged_ = int(self.model_.n_iter_.max()) < self.model_.max_iter
        if not self.converged_:
            raise RuntimeError("Logistic regression did not converge")
        self.classes_ = self.model_.classes_
        self.n_features_in_ = len(FEATURES)
        return self

    def design(self, X: pd.DataFrame) -> np.ndarray:
        return self._base(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(self.design(X))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
"""

# Full StudyModel for Lab 2 & Lab 3 (with clean multi-line PEP 8 formatting)
STUDY_MODEL_FULL = """
class StudyModel(ClassifierMixin, BaseEstimator):
    \"\"\"Fold-local univariate + multivariate preprocessing with Logistic Regression.\"\"\"

    def __init__(
        self,
        prep="scale",
        method="none",
        C=1.0,
        transform="none",
        clip="none",
        clean=False,
        indicator=False,
        impute="median",
        scaler="standard",
        seed=42,
    ):
        self.prep = prep
        self.method = method
        self.C = C
        self.transform = transform
        self.clip = clip
        self.clean = clean
        self.indicator = indicator
        self.impute = impute
        self.scaler = scaler
        self.seed = seed

    def _base(self, X: pd.DataFrame, fit: bool = False) -> np.ndarray:
        if fit:
            if self.prep in ("raw", "scale"):
                self.imputer_ = SimpleImputer(strategy="constant", fill_value=0)
            elif self.impute == "iterative":
                self.imputer_ = IterativeImputer(random_state=self.seed, max_iter=20)
            else:
                self.imputer_ = SimpleImputer(strategy="median")
            self.imputer_.fit(X[FEATURES])

        frame = pd.DataFrame(
            self.imputer_.transform(X[FEATURES]),
            columns=FEATURES,
            index=X.index,
        )
        if self.indicator:
            frame["has_parens"] = X["mean_paren_len"].notna().astype(float)

        if fit:
            self.names_base_ = list(frame.columns)
            if self.clip == "winsor":
                self.lo_ = frame[CONT].quantile(0.01)
                self.hi_ = frame[CONT].quantile(0.99)
            elif self.clip == "iqr":
                q1 = frame[CONT].quantile(0.25)
                q3 = frame[CONT].quantile(0.75)
                iqr = q3 - q1
                self.lo_ = q1 - 1.5 * iqr
                self.hi_ = q3 + 1.5 * iqr

        if self.clip != "none":
            frame[CONT] = frame[CONT].clip(self.lo_, self.hi_, axis=1)

        if fit:
            self.skewed_ = [
                c
                for c in CONT + DISC[:5]
                if c != "char_entropy" and abs(frame[c].skew()) > 0.75 and frame[c].nunique() > 2
            ]
            self.power_ = None
            if self.transform in ("yeo-johnson", "box-cox"):
                self.power_ = PowerTransformer(method=self.transform, standardize=False)
                vals = (
                    frame[self.skewed_].clip(lower=0) + 1e-5
                    if self.transform == "box-cox"
                    else frame[self.skewed_]
                )
                self.power_.fit(vals)

        if self.transform == "log":
            frame[self.skewed_] = np.log1p(frame[self.skewed_].clip(lower=0))
        elif self.transform == "sqrt":
            frame[self.skewed_] = np.sqrt(frame[self.skewed_].clip(lower=0))
        elif self.power_ is not None:
            vals = (
                frame[self.skewed_].clip(lower=0) + 1e-5
                if self.transform == "box-cox"
                else frame[self.skewed_]
            )
            frame[self.skewed_] = self.power_.transform(vals)

        if fit:
            scaler_map = {
                "standard": StandardScaler,
                "robust": RobustScaler,
                "minmax": MinMaxScaler,
            }
            self.scale_ = None if self.prep == "raw" else scaler_map[self.scaler]().fit(frame)

        return frame.to_numpy() if self.scale_ is None else self.scale_.transform(frame)

    def _features(self, arr: np.ndarray, y=None, fit: bool = False) -> np.ndarray:
        method = self.method
        if fit:
            self.names_ = self.names_base_.copy()

        if method == "vif":
            if fit:
                keep = list(range(arr.shape[1]))
                while len(keep) > 2:
                    vifs = [variance_inflation_factor(arr[:, keep], i) for i in range(len(keep))]
                    if max(vifs) <= 10.0:
                        break
                    keep.pop(int(np.argmax(vifs)))
                self.keep_ = keep
                self.names_ = [self.names_[i] for i in keep]
            arr = arr[:, self.keep_]

        if method in ("pca", "fa"):
            if fit:
                if method == "pca":
                    self.reducer_ = PCA(n_components=0.95, svd_solver="full")
                else:
                    self.reducer_ = FactorAnalysis(
                        n_components=5, rotation="varimax", random_state=self.seed
                    )
                self.reducer_.fit(arr)
            arr = self.reducer_.transform(arr)
            if fit:
                self.names_ = [f"{method}_{i + 1}" for i in range(arr.shape[1])]

        if method == "rfe":
            if fit:
                base_lr = LogisticRegression(max_iter=5000, random_state=self.seed)
                self.select_ = RFE(base_lr, n_features_to_select=12).fit(arr, y)
                self.names_ = list(np.array(self.names_)[self.select_.get_support()])
            arr = self.select_.transform(arr)

        if method == "interactions":
            pairs = [
                ("cliche_count", "nominal_ratio"),
                ("ttr", "sent_len_std"),
                ("char_entropy", "mean_word_len"),
                ("specific_ref_count", "digit_ratio"),
                ("has_yo", "cliche_count"),
                ("summary_count", "enum_count"),
            ]
            prods = [
                arr[:, self.names_base_.index(c)] * arr[:, self.names_base_.index(d)]
                for c, d in pairs
            ]
            arr = np.column_stack([arr] + prods)
            if fit:
                self.names_ += [f"{c} * {d}" for c, d in pairs]

        if method == "binning":
            ix = [
                self.names_base_.index(c)
                for c in ("sent_count", "cliche_count", "specific_ref_count")
            ]
            if fit:
                self.binner_ = KBinsDiscretizer(
                    n_bins=4,
                    encode="onehot-dense",
                    strategy="quantile",
                    quantile_method="averaged_inverted_cdf",
                ).fit(arr[:, ix])
            arr = np.column_stack([np.delete(arr, ix, axis=1), self.binner_.transform(arr[:, ix])])
            if fit:
                kept = [n for i, n in enumerate(self.names_base_) if i not in ix]
                self.names_ = kept + list(self.binner_.get_feature_names_out())

        if method in ("gmm", "combined"):
            if fit:
                gmms = [
                    GaussianMixture(
                        n_components=k, n_init=2, reg_covar=1e-3, random_state=self.seed
                    ).fit(arr)
                    for k in range(2, 7)
                ]
                self.gmm_ = min(gmms, key=lambda m: m.bic(arr))
            gmm_probs = self.gmm_.predict_proba(arr)[:, :-1]

        if method in ("poly", "lasso", "combined"):
            if fit:
                self.poly_ = PolynomialFeatures(2, include_bias=False).fit(arr)
            arr = self.poly_.transform(arr)
            if fit:
                self.names_ = list(self.poly_.get_feature_names_out(self.names_base_))

        if method in ("gmm", "combined"):
            arr = np.column_stack([arr, gmm_probs])
            if fit:
                self.names_ += [f"gmm_{i}" for i in range(gmm_probs.shape[1])]

        if method in ("poly", "lasso", "combined", "interactions", "gmm", "binning"):
            if fit:
                self.feature_scale_ = StandardScaler().fit(arr)
            arr = self.feature_scale_.transform(arr)

        if method in ("lasso", "combined"):
            if fit:
                l1_lr = LogisticRegression(
                    C=0.25,
                    solver="liblinear",
                    penalty="l1",
                    max_iter=5000,
                    random_state=self.seed,
                )
                self.selector_ = SelectFromModel(l1_lr).fit(arr, y)
                self.names_ = list(np.array(self.names_)[self.selector_.get_support()])
            arr = self.selector_.transform(arr)

        if method in ("bn", "bn_aug"):
            if fit:
                self.bn_, self.bn_info_, self.bn_discrete_ = fit_network(arr, self.names_base_, y)
                self.mb_ = sorted(self.bn_.get_markov_blanket("is_ai"))
                self.keep_ = [self.names_base_.index(c) for c in self.mb_]
                if not self.keep_:
                    raise ValueError("Empty target Markov blanket")
            if method == "bn":
                arr = arr[:, self.keep_]
                if fit:
                    self.names_ = self.mb_.copy()

        return arr

    def fit(self, X: pd.DataFrame, y):
        y_arr = np.asarray(y)
        mask = ~noise_mask(X) if self.clean else np.ones(len(X), dtype=bool)
        if self.impute == "delete":
            mask &= X[FEATURES].notna().all(axis=1).to_numpy()
        self.n_removed_ = int((~mask).sum())

        arr = self._base(X.loc[mask], fit=True)
        y_fit = y_arr[mask]

        if self.method == "mahal":
            self.mu_ = arr.mean(axis=0)
            self.inv_ = np.linalg.pinv(np.cov(arr, rowvar=False))
            diff = arr - self.mu_
            md2 = np.einsum("ij,jk,ik->i", diff, self.inv_, diff)
            keep = md2 <= stats.chi2.ppf(0.99, arr.shape[1])
            arr = arr[keep]
            y_fit = y_fit[keep]
            self.n_removed_ += int((~keep).sum())

        arr = self._features(arr, y_fit, fit=True)
        if self.method == "bn_aug":
            arr, y_fit = augment_minority_bn(
                arr, y_fit, self.bn_, self.bn_discrete_, self.names_base_, self.seed
            )

        max_iter = 20000 if self.prep == "raw" else 5000
        self.model_ = LogisticRegression(
            C=self.C,
            max_iter=max_iter,
            tol=1e-8,
            random_state=self.seed,
        ).fit(arr, y_fit)
        self.converged_ = int(self.model_.n_iter_.max()) < self.model_.max_iter
        if not self.converged_:
            raise RuntimeError("Logistic regression did not converge")
        self.classes_ = self.model_.classes_
        self.n_features_in_ = len(FEATURES)
        return self

    def design(self, X: pd.DataFrame) -> np.ndarray:
        return self._features(self._base(X))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(self.design(X))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
"""


# =============================================================================
# LAB 1: UNIVARIATE DATA ANALYSIS
# =============================================================================

lab1_cells = [
    md("""
# Assignment 1 — Univariate data quality and logistic classification
**Maksim Kostromitin and Majed Naser**

**Question:** Which univariate interventions improve logistic classification of our Russian academic-text feature table?

We use 1,949 documents, 22 predictors (15 continuous and 7 discrete), and a fixed 80/20 stratified split (1,559 train / 390 holdout). Source labels cover pre-LLM human works (604 CyberLeninka articles, 325 university law theses) and three local LLM generators (400 GigaChat 3.1, 400 YandexGPT 5 Lite, 220 Qwen 3.8).

**Protocol:** select the univariate pipeline by lowest mean log-loss on five stratified **training** folds. Every learned preprocessing step is fitted inside each fold; validation and test rows are never discarded.
"""),
    code("""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import Markdown, display
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, PowerTransformer, RobustScaler, StandardScaler

plt.rcParams.update(
    {"figure.dpi": 110, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
)
sns.set_palette("colorblind")
pd.set_option("display.max_columns", 20)
pd.set_option("display.max_rows", 60)
""" + COMMON_DATA_BLOCK + """
df, train, test = load_data()
print(f"Original training n={len(train)}, fixed test n={len(test)}; disjoint IDs verified.")
"""),
    md("""
## Univariate preprocessing pipeline and evaluation helpers
All learned statistics (imputation values, clipping quantiles, Yeo-Johnson / Box-Cox powers, and scalers) are fitted strictly inside each training fold.
"""),
    code(STUDY_MODEL_UNIVARIATE + "\n" + METRICS_AND_CV_BLOCK + "\n" + COMPARE_PLOT_BLOCK),
    md("""
## Data integrity and descriptive statistics
We inspect training distributions, missingness, quartiles, range, skewness, and excess kurtosis for all 22 predictors.
"""),
    code("""
def plot_descriptive_distributions(tr: pd.DataFrame) -> pd.DataFrame:
    summary = tr[FEATURES].describe().T.rename(
        columns={
            "25%": "Q1",
            "50%": "Median",
            "75%": "Q3",
            "std": "SD",
            "mean": "Mean",
            "min": "Min",
            "max": "Max",
            "count": "N",
        }
    )
    summary["Range"] = summary["Max"] - summary["Min"]
    summary["Missing_pct"] = tr[FEATURES].isna().mean() * 100
    summary["Skewness"] = tr[FEATURES].skew()
    summary["Excess_kurtosis"] = tr[FEATURES].kurtosis()
    summary["Type"] = ["continuous" if c in CONT else "discrete" for c in summary.index]
    summary.to_csv(ROOT / "results/descriptive.csv", index_label="Feature")

    for kind in ("histogram", "boxplot"):
        fig, axes = plt.subplots(6, 4, figsize=(15, 19))
        for ax, col in zip(axes.flat, FEATURES):
            if kind == "histogram":
                for label, color in ((0, "#0072B2"), (1, "#D55E00")):
                    vals = tr.loc[tr["is_ai"] == label, col].dropna()
                    ax.hist(
                        vals,
                        bins=20,
                        density=True,
                        alpha=0.5,
                        label=("Human", "Generated")[label],
                        color=color,
                    )
            else:
                sns.boxplot(data=tr, x="is_ai", y=col, ax=ax, color="#56B4E9", fliersize=1)
            ax.set_title(col, fontsize=9)
            ax.set_xlabel("Class" if kind == "boxplot" else "Feature value")
            ax.set_ylabel("Density" if kind == "histogram" else "Value")
        for ax in list(axes.flat)[len(FEATURES) :]:
            ax.axis("off")
        if kind == "histogram":
            axes.flat[0].legend(fontsize=7)
        fig.suptitle(f"Training data only: all 22 predictor {kind}s (full observed ranges)", y=1.002)
        savefig(f"lab1_all_{kind}s")

    for start in range(0, len(FEATURES), 6):
        subset = FEATURES[start : start + 6]
        fig, axes = plt.subplots(2, 3, figsize=(10, 7))
        for ax, col in zip(axes.flat, subset):
            for label, color in ((0, "#0072B2"), (1, "#D55E00")):
                vals = tr.loc[tr["is_ai"] == label, col].dropna()
                ax.hist(
                    vals,
                    bins=20,
                    density=True,
                    alpha=0.35,
                    label=("Human", "Generated")[label],
                    color=color,
                )
                if col in CONT and vals.nunique() > 3:
                    sns.kdeplot(vals, ax=ax, color=color, linewidth=1, cut=0)
            ax.set_title(col, fontsize=11)
            ax.set_ylabel("Density")
            ax.set_xlabel("Value")
        for ax in list(axes.flat)[len(subset) :]:
            ax.axis("off")
        axes.flat[0].legend(fontsize=9)
        savefig(f"lab1_distributions_panel_{start // 6 + 1}")

    return summary


display(train.groupby(["source_model", "is_ai"]).size().rename("Training_n").to_frame())
print("Exact duplicate feature rows across dataset:", df[FEATURES].duplicated().sum())
print("Flagged training rows by source:")
display(train.loc[noise_mask(train)].groupby("source_model").size().rename("Flagged").to_frame())

desc = plot_descriptive_distributions(train)
display(desc.round(4))
"""),
    md("""
## Candidate univariate pipelines and 5-fold training CV
We compare raw converged baseline, scaling-only control, imputation strategies (zero, median, median + presence indicator, listwise deletion, iterative benchmark), heuristic noise filtering, Winsorization vs. IQR capping, monotonic transforms (`log`, `sqrt`, `Yeo-Johnson`, shifted `Box-Cox`), and scalers (`Standard`, `Robust`, `MinMax`).
"""),
    code("""
LAB1 = {
    "Raw converged": {"prep": "raw"},
    "Scaling only": {"prep": "scale"},
    "Median scaled": {"prep": "full"},
    "Median indicator": {"prep": "full", "indicator": True},
    "Delete incomplete train": {"prep": "full", "impute": "delete"},
    "Iterative imputation": {"prep": "full", "impute": "iterative"},
    "Clean median indicator": {"prep": "full", "clean": True, "indicator": True},
    "Winsor median indicator": {"prep": "full", "clean": True, "indicator": True, "clip": "winsor"},
    "IQR median indicator": {"prep": "full", "clean": True, "indicator": True, "clip": "iqr"},
}
for tr_name in ("log", "sqrt", "yeo-johnson", "box-cox"):
    LAB1[f"Full {tr_name}"] = {
        "prep": "full",
        "clean": True,
        "indicator": True,
        "clip": "winsor",
        "transform": tr_name,
    }
for sc_name in ("robust", "minmax"):
    LAB1[f"YJ {sc_name}"] = {
        "prep": "full",
        "clean": True,
        "indicator": True,
        "clip": "winsor",
        "transform": "yeo-johnson",
        "scaler": sc_name,
    }

cv1 = evaluate_cv(LAB1, train, train["is_ai"])
cv1.to_csv(ROOT / "results/lab1_cv_folds.csv", index=False)

cv_summary = (
    cv1.groupby("Model")
    .agg(
        CV_LogLoss=("LogLoss", "mean"),
        SD_LogLoss=("LogLoss", "std"),
        CV_F1=("F1", "mean"),
        CV_AUC=("ROC_AUC", "mean"),
    )
    .sort_values("CV_LogLoss")
)
display(cv_summary.round(5))

uni_eligible = cv_summary.drop(index="Iterative imputation")
winner1 = uni_eligible.index[0]
save_json(
    "results/lab1_selection.json",
    {
        "winner": winner1,
        "config": LAB1[winner1],
        "selection": "minimum training 5-fold mean log-loss among univariate candidates",
    },
)
print("Training-CV selected univariate model:", winner1)
"""),
    md("""
## Frozen candidate comparison on the fixed holdout (n = 390)
All fitted candidates are evaluated on the exact same 390 holdout documents, followed by skewness/Q-Q diagnostics and a per-variable treatment audit.
"""),
    code("""
results1, predictions1, fitted1 = fit_candidates(LAB1, train, test)
results1.to_csv(ROOT / "results/lab1_metrics.csv", index=False)
predictions1.to_csv(ROOT / "results/lab1_predictions.csv", index=False)
display(results1.round(5))
compare_plot(results1, "lab1_comparison_revised")

full_yj = fitted1["Full yeo-johnson"]
transformed = pd.DataFrame(full_yj._base(train), columns=full_yj.names_base_)
skew_comparison = pd.DataFrame(
    {"Raw_train": train[CONT].skew(), "Transformed_train": transformed[CONT].skew()}
)
skew_comparison.to_csv(ROOT / "results/lab1_skewness.csv", index_label="Feature")
display(skew_comparison.round(3))

audit_rows = []
selected = fitted1[winner1]
for col in FEATURES:
    vals = train[col].dropna()
    q1, q3 = vals.quantile([0.25, 0.75])
    iqr = q3 - q1
    mad = np.median(np.abs(vals - vals.median()))
    audit_rows.append(
        {
            "Feature": col,
            "Missing_pct": 100.0 * train[col].isna().mean(),
            "IQR_outlier_pct": 100.0 * ((vals < q1 - 1.5 * iqr) | (vals > q3 + 1.5 * iqr)).mean(),
            "MAD_outlier_pct": 100.0
            * (np.abs(0.6745 * (vals - vals.median()) / (mad + 1e-12)) > 3.5).mean(),
            "Selected_imputation": "zero" if selected.prep in ("raw", "scale") else selected.impute,
            "Selected_clipping": selected.clip if col in CONT else "none",
            "Selected_transform": selected.transform if col in selected.skewed_ else "none",
            "Interpretation": (
                "structural absence indicator evaluated"
                if col == "mean_paren_len"
                else "missing values require handling"
                if train[col].isna().any()
                else "no missing observations"
            ),
        }
    )
audit = pd.DataFrame(audit_rows)
audit.to_csv(ROOT / "results/lab1_variable_audit.csv", index=False)
display(audit.round(3))

fig, axes = plt.subplots(2, 4, figsize=(14, 6))
for i, col in enumerate(("mean_sent_len", "sent_len_std", "digit_ratio", "upper_ratio")):
    stats.probplot(train[col].dropna(), plot=axes[0, i])
    axes[0, i].set_title(f"{col} raw")
    stats.probplot(transformed[col], plot=axes[1, i])
    axes[1, i].set_title(f"{col} transformed")
savefig("lab1_qq_revised")
"""),
    md("""
## Results and conclusion
"""),
    code("""
r = results1.set_index("Model")
best = r.loc[winner1]
raw = r.loc["Raw converged"]
scale = r.loc["Scaling only"]
fullrow = r.loc["Full yeo-johnson"]

conclusion1 = (
    f"Training-only CV selected **{winner1}**. On the existing holdout its log-loss is "
    f"{best.LogLoss:.4f}, F1 {best.F1:.4f}, and ROC-AUC {best.ROC_AUC:.4f}; the converged raw "
    f"baseline has log-loss {raw.LogLoss:.4f} and F1 {raw.F1:.4f}. Scaling-only gives F1 "
    f"{scale.F1:.4f}, while the historical full Yeo-Johnson cleaning pipeline gives "
    f"{fullrow.F1:.4f}. The chosen pipeline is determined by validation log-loss, not by the "
    f"number of cleaning steps or the largest observed test score. These are exploratory point "
    f"estimates; paired uncertainty is evaluated in Assignment 3. Normalizing predictor "
    f"distributions is not itself a requirement of logistic regression."
)
save_json("results/lab1_conclusion.json", {"text": conclusion1})
display(Markdown(conclusion1))
"""),
]


# =============================================================================
# LAB 2: MULTIVARIATE ANALYSIS & BAYESIAN NETWORKS
# =============================================================================

BN_BLOCK = """
def fit_network(arr: np.ndarray, names: list[str], y):
    disc = pd.DataFrame(index=range(len(arr)))
    for i, col in enumerate(names):
        series = pd.Series(arr[:, i])
        if series.nunique() <= 3:
            disc[col] = pd.factorize(series, sort=True)[0]
        else:
            disc[col] = pd.qcut(series, 3, labels=False, duplicates="drop").astype(int)
    disc["is_ai"] = np.asarray(y, dtype=int)

    dag = HillClimbSearch(disc).estimate(
        scoring_method=BIC(disc),
        max_indegree=2,
        max_iter=500,
        show_progress=False,
    )
    bn = DiscreteBayesianNetwork(dag.edges())
    bn.add_nodes_from(disc.columns)
    cpds = BayesianEstimator(bn, disc).get_parameters(
        prior_type="BDeu",
        equivalent_sample_size=5,
    )
    bn.add_cpds(*cpds)

    blanket = sorted(bn.get_markov_blanket("is_ai"))
    info = {
        "edges": list(bn.edges()),
        "blanket": blanket,
        "excluded": sorted(set(names) - set(blanket)),
        "scope": (
            "Associational graph from discretized training variables; "
            "not an identified causal graph."
        ),
    }
    return bn, info, disc


def augment_minority_bn(arr: np.ndarray, y, bn, disc: pd.DataFrame, names: list[str], seed: int):
    \"\"\"Balance minority class in training fold using forward-sampled BN profiles.\"\"\"
    counts = np.bincount(y, minlength=2)
    minor = int(np.argmin(counts))
    n_needed = int(abs(counts[0] - counts[1]))
    if n_needed == 0:
        return arr, y

    samples = BayesianModelSampling(bn).forward_sample(
        size=max(1000, 10 * n_needed),
        seed=seed,
        show_progress=False,
    )
    samples = samples.loc[samples["is_ai"] == minor]
    if len(samples) < n_needed:
        raise RuntimeError("Insufficient minority BN samples")
    samples = samples.iloc[:n_needed]

    synthetic = np.zeros((n_needed, len(names)))
    for j, col in enumerate(names):
        medians = pd.Series(arr[:, j]).groupby(disc[col]).median()
        synthetic[:, j] = samples[col].map(medians).fillna(np.median(arr[:, j]))
    return np.vstack([arr, synthetic]), np.r_[y, np.repeat(minor, n_needed)]
"""

lab2_cells = [
    md("""
# Assignment 2 — Dependencies and feature engineering
**Maksim Kostromitin and Majed Naser**

**Question:** Starting from the training-selected univariate representation (`IQR median indicator`), which multivariate methods improve probability prediction, and which primarily describe structure?

All models remain logistic classifiers, while polynomial and cluster features make boundaries nonlinear in original predictor space. Five stratified training folds select the multivariate winner by log-loss; the fixed 390-document holdout is used for exploratory comparison only.
"""),
    code("""
import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
import umap
from IPython.display import Markdown, display
from pgmpy.estimators import BIC, BayesianEstimator, HillClimbSearch
from pgmpy.estimators.CITests import chi_square
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.sampling import BayesianModelSampling
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.feature_selection import RFE, SelectFromModel
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import (
    KBinsDiscretizer,
    MinMaxScaler,
    PolynomialFeatures,
    PowerTransformer,
    RobustScaler,
    StandardScaler,
)
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.proportion import proportion_confint

logging.getLogger("pgmpy").setLevel(logging.WARNING)
plt.rcParams.update(
    {"figure.dpi": 110, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
)
sns.set_palette("colorblind")
pd.set_option("display.max_columns", 20)
pd.set_option("display.max_rows", 60)
""" + COMMON_DATA_BLOCK + """
df, train, test = load_data()
print(f"Original training n={len(train)}, fixed test n={len(test)}; disjoint IDs verified.")
"""),
    md("""
## Bayesian network and fold-local multivariate model implementation
"""),
    code(BN_BLOCK + "\n" + STUDY_MODEL_FULL + "\n" + METRICS_AND_CV_BLOCK + "\n" + COMPARE_PLOT_BLOCK),
    code("""
selection1 = json.loads((ROOT / "results/lab1_selection.json").read_text())
base_config = selection1["config"]
winner1 = selection1["winner"]

base = StudyModel(**base_config).fit(train, train["is_ai"])
fit_train = train.loc[~noise_mask(train)].copy() if base.clean else train.copy()
print("Univariate starting representation:", winner1)
print("Rows retained for fitted-structure diagnostics:", len(fit_train))
"""),
    md("""
## Correlations, target relationships, and multicollinearity (VIF)
Pearson and Spearman matrices include the target. Predictor scatterplots and quantile-binned target rates inspect linear and nonlinear associations; iterative VIF pruning removes the largest VIF until all are $\\le 10$.
"""),
    code("""
def plot_relationships(tr: pd.DataFrame, model: StudyModel) -> pd.DataFrame:
    frame = pd.DataFrame(model._base(tr), columns=model.names_base_, index=tr.index)
    frame["is_ai"] = tr["is_ai"]

    fig, axes = plt.subplots(1, 2, figsize=(17, 8))
    for ax, method in zip(axes, ("pearson", "spearman")):
        sns.heatmap(
            frame.corr(method=method),
            vmin=-1,
            vmax=1,
            center=0,
            cmap="RdBu_r",
            ax=ax,
            cbar_kws={"shrink": 0.6},
        )
        ax.set_title(f"{method.title()} correlations including target")
        ax.tick_params(labelsize=7)
    savefig("lab2_correlations_revised")

    for method in ("pearson", "spearman"):
        fig, ax = plt.subplots(figsize=(10, 9))
        sns.heatmap(
            frame.corr(method=method),
            vmin=-1,
            vmax=1,
            center=0,
            cmap="RdBu_r",
            ax=ax,
            cbar_kws={"shrink": 0.7},
        )
        ax.tick_params(labelsize=11)
        ax.set_title(f"{method.title()} training correlations including target")
        savefig(f"lab2_{method}_readable")

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    pairs = [
        ("ttr", "hapax_ratio"),
        ("comma_rate", "words_per_comma"),
        ("mean_word_len", "long_word_ratio"),
    ]
    for ax, (x_col, y_col) in zip(axes[0], pairs):
        sns.scatterplot(
            data=tr,
            x=x_col,
            y=y_col,
            hue="is_ai",
            alpha=0.4,
            s=10,
            ax=ax,
            palette=["#0072B2", "#D55E00"],
        )
        ax.set_title("Training predictor relationship")

    for ax, col in zip(axes[1], ("cliche_count", "sent_len_std", "digit_ratio")):
        sub = tr[[col, "is_ai"]].dropna().copy()
        sub["bin"] = pd.qcut(sub[col], 8, duplicates="drop")
        grouped = sub.groupby("bin", observed=True).agg(
            x=(col, "median"),
            rate=("is_ai", "mean"),
        )
        ax.plot(grouped["x"], grouped["rate"], "o-")
        ax.set_xlabel(col)
        ax.set_ylabel("Generated proportion")
        ax.set_ylim(0, 1)
        ax.set_title("Target rate in training quantile bins")
    savefig("lab2_relationships")
    return frame


relations = plot_relationships(fit_train, base)
base_arr = base._base(fit_train)
vifs = pd.Series(
    [variance_inflation_factor(base_arr, i) for i in range(base_arr.shape[1])],
    index=base.names_base_,
    name="VIF",
).sort_values(ascending=False)
vifs.to_csv(ROOT / "results/lab2_vif.csv", index_label="Feature")
display(vifs.to_frame().round(3))
"""),
    md("""
## PCA and Factor Analysis (Varimax)
PCA retains 95% of training variance (unsupervised). Five-factor Varimax analysis extracts interpretable latent linguistic axes.
"""),
    code("""
pca = PCA().fit(base_arr)
fa = FactorAnalysis(n_components=5, rotation="varimax", random_state=42).fit(base_arr)
loadings = pd.DataFrame(
    fa.components_.T,
    index=base.names_base_,
    columns=[f"Factor {i + 1}" for i in range(5)],
)
loadings.to_csv(ROOT / "results/lab2_factor_loadings.csv", index_label="Feature")
display(loadings.round(3))

for col in loadings:
    top_feats = loadings[col].abs().nlargest(3).index
    summary = ", ".join(f"{feat} ({loadings.loc[feat, col]:+.2f})" for feat in top_feats)
    print(f"{col}: {summary}")

fig, axes = plt.subplots(1, 2, figsize=(14, 7))
axes[0].plot(np.arange(1, base_arr.shape[1] + 1), pca.explained_variance_ratio_.cumsum(), "o-")
axes[0].axhline(0.95, ls="--", color="grey")
axes[0].set(xlabel="Components", ylabel="Cumulative explained variance", ylim=(0, 1))
sns.heatmap(loadings, cmap="RdBu_r", center=0, annot=True, fmt=".2f", ax=axes[1], annot_kws={"size": 7})
savefig("lab2_factors_revised")
"""),
    md("""
## Manifold visualizations (t-SNE, UMAP) and clustering (K-Means, GMM, Ward)
"""),
    code("""
embeddings = {
    "t-SNE": TSNE(random_state=42, perplexity=30, init="pca").fit_transform(base_arr),
    "UMAP": umap.UMAP(
        random_state=42,
        n_neighbors=20,
        min_dist=0.15,
        n_jobs=1,
        compatibility_layout=True,
    ).fit_transform(base_arr),
}

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (name, xy) in zip(axes, embeddings.items()):
    for source in fit_train["source_model"].unique():
        mask = fit_train["source_model"].to_numpy() == source
        ax.scatter(xy[mask, 0], xy[mask, 1], s=9, alpha=0.6, label=source)
    ax.set_title(f"{name} — training data")
    ax.set_xlabel("Embedding coordinate 1")
    ax.set_ylabel("Embedding coordinate 2")
    ax.legend(fontsize=7)
savefig("lab2_manifolds_revised")

cluster_rows = []
for k in range(2, 7):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(base_arr)
    gm = GaussianMixture(n_components=k, n_init=2, reg_covar=1e-3, random_state=42).fit(base_arr)
    cluster_rows.append(
        {"K": k, "Silhouette": silhouette_score(base_arr, km.labels_), "GMM_BIC": gm.bic(base_arr)}
    )
clusters = pd.DataFrame(cluster_rows)
clusters.to_csv(ROOT / "results/lab2_clusters.csv", index=False)
display(clusters)

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot(clusters["K"], clusters["GMM_BIC"], "o-")
axes[0].set(xlabel="GMM components", ylabel="Training BIC")
sample_idx = np.random.default_rng(42).choice(len(base_arr), 250, replace=False)
dendrogram(linkage(base_arr[sample_idx], method="ward"), truncate_mode="lastp", p=12, ax=axes[1])
axes[1].set(xlabel="Cluster", ylabel="Ward distance")
savefig("lab2_clusters_revised")
"""),
    md("""
## Bayesian network structure, Markov blanket, and conditional independence
We discretize all 22 predictors using training quantiles, learn a BIC hill-climbing DAG (max indegree 2, BDeu smoothing), and run chi-square conditional independence tests.
"""),
    code("""
bn, bn_info, bn_disc = fit_network(base_arr, base.names_base_, fit_train["is_ai"])
save_json("results/lab2_network.json", bn_info)
print(json.dumps(bn_info, indent=2))

fig, ax = plt.subplots(figsize=(13, 9))
graph = nx.DiGraph(bn.edges())
graph.add_nodes_from(bn.nodes())
pos = nx.spring_layout(graph, seed=42, k=1.1)
node_colors = [
    "#D55E00" if n == "is_ai" else "#56B4E9" if n in bn_info["blanket"] else "#cccccc"
    for n in graph
]
nx.draw_networkx(graph, pos, ax=ax, node_size=1500, font_size=7, node_color=node_colors, arrowsize=12)
ax.axis("off")
savefig("lab2_network_revised")

ci_rows = []
for cond in ([], ["mean_word_len"], ["mean_word_len", "cliche_count"]):
    stat, p_val, dof = chi_square("long_word_ratio", "is_ai", cond, bn_disc, boolean=False)
    ci_rows.append(
        {
            "X": "long_word_ratio",
            "Y": "is_ai",
            "Conditioned_on": str(cond),
            "Chi2": stat,
            "p": p_val,
            "df": dof,
        }
    )
ci_df = pd.DataFrame(ci_rows)
ci_df.to_csv(ROOT / "results/lab2_conditional_tests.csv", index=False)
display(ci_df)
"""),
    md("""
## Fold-local multivariate model comparison (16 candidates)
"""),
    code("""
def build_lab2_candidates(base_cfg: dict) -> dict:
    specs = {
        "VIF": ("vif", 1.0),
        "Mahalanobis": ("mahal", 1.0),
        "PCA 95": ("pca", 1.0),
        "Factor analysis": ("fa", 1.0),
        "GMM": ("gmm", 1.0),
        "Interactions": ("interactions", 1.0),
        "Binning": ("binning", 1.0),
        "Polynomial C10": ("poly", 10.0),
        "Polynomial C1": ("poly", 1.0),
        "Polynomial C01": ("poly", 0.1),
        "Polynomial C001": ("poly", 0.01),
        "L1 selected C03": ("lasso", 0.3),
        "RFE": ("rfe", 1.0),
        "BN blanket": ("bn", 1.0),
        "BN augmentation": ("bn_aug", 1.0),
        "Combined": ("combined", 0.3),
    }
    return {name: {**base_cfg, "method": method, "C": c_val} for name, (method, c_val) in specs.items()}


LAB2 = build_lab2_candidates(base_config)
cv2 = evaluate_cv(LAB2, train, train["is_ai"])
cv2.to_csv(ROOT / "results/lab2_cv_folds.csv", index=False)

cv2_summary = (
    cv2.groupby("Model")
    .agg(
        CV_LogLoss=("LogLoss", "mean"),
        SD_LogLoss=("LogLoss", "std"),
        CV_F1=("F1", "mean"),
        CV_AUC=("ROC_AUC", "mean"),
    )
    .sort_values("CV_LogLoss")
)
display(cv2_summary.round(5))

winner2 = cv2_summary.index[0]
save_json(
    "results/lab2_selection.json",
    {
        "winner": winner2,
        "config": LAB2[winner2],
        "selection": "minimum training 5-fold mean log-loss",
    },
)

results2, predictions2, fitted2 = fit_candidates(LAB2, train, test)
results2.to_csv(ROOT / "results/lab2_metrics.csv", index=False)
predictions2.to_csv(ROOT / "results/lab2_predictions.csv", index=False)
display(results2.round(5))
compare_plot(results2, "lab2_comparison_revised")

aug_rows = []
base_prob = base.predict_proba(test)[:, 1]
bn_prob = predictions2["BN augmentation"].to_numpy()
for source in test["source_model"].unique():
    mask = test["source_model"] == source
    y_sub = test.loc[mask, "is_ai"].to_numpy()
    for label, probs in (("Univariate", base_prob), ("BN augmentation", bn_prob)):
        correct = int(np.sum((probs[mask] >= 0.5) == y_sub))
        n_sub = int(mask.sum())
        lo, hi = proportion_confint(correct, n_sub, method="wilson")
        aug_rows.append(
            {
                "Source": source,
                "Model": label,
                "N": n_sub,
                "Class_recall": correct / n_sub,
                "Wilson_low": lo,
                "Wilson_high": hi,
            }
        )
augmentation = pd.DataFrame(aug_rows)
augmentation.to_csv(ROOT / "results/lab2_augmentation_subgroups.csv", index=False)
display(augmentation.round(4))
"""),
    md("""
## Results and conclusion
"""),
    code("""
r2_idx = results2.set_index("Model")
u_metrics = compute_metrics(test["is_ai"], base.predict_proba(test)[:, 1])
w_row = r2_idx.loc[winner2]

conclusion2 = (
    f"Training CV selected **{winner2}**. Its holdout log-loss is {w_row.LogLoss:.4f} versus "
    f"{u_metrics['LogLoss']:.4f} for the selected univariate model; F1 is {w_row.F1:.4f} versus "
    f"{u_metrics['F1']:.4f}. PCA yields log-loss {r2_idx.loc['PCA 95', 'LogLoss']:.4f}; GMM "
    f"augmentation yields {r2_idx.loc['GMM', 'LogLoss']:.4f}. These methods should not be "
    f"described as universally beneficial. The training network blanket contains "
    f"{len(bn_info['blanket'])} of {len(base.names_base_)} candidate predictors. Polynomial "
    f"features change model flexibility even though the final estimator is logistic regression. "
    f"Statistical uncertainty is assessed next."
)
save_json("results/lab2_conclusion.json", {"text": conclusion2})
display(Markdown(conclusion2))
"""),
]


# =============================================================================
# LAB 3: COMPARATIVE EVALUATION, STATISTICAL TESTS & BAYESIAN EVIDENCE
# =============================================================================

INFERENCE_BLOCK = """
def block_tests(predictions: pd.DataFrame, comparisons: list[tuple[str, str]]):
    y = predictions["is_ai"].to_numpy()
    names = [c for c in predictions if c not in ("doc_id", "source_model", "is_ai")]
    folds = list(StratifiedKFold(10, shuffle=True, random_state=42).split(np.zeros(len(y)), y))

    frames = {}
    for metric in ("F1", "ROC_AUC", "NegLogLoss"):
        frame = pd.DataFrame(index=range(10))
        for name in names:
            prob = predictions[name].to_numpy()
            if metric == "F1":
                frame[name] = [f1_score(y[ix], prob[ix] >= 0.5) for _, ix in folds]
            elif metric == "ROC_AUC":
                frame[name] = [roc_auc_score(y[ix], prob[ix]) for _, ix in folds]
            else:
                frame[name] = [-log_loss(y[ix], prob[ix], labels=[0, 1]) for _, ix in folds]
        frames[metric] = frame

    omnibus = []
    pair_rows = []
    nemenyi = {}
    for metric, frame in frames.items():
        stat, p_val = stats.friedmanchisquare(*[frame[c] for c in frame])
        omnibus.append({"Metric": metric, "Statistic": stat, "p": p_val})
        if p_val < 0.05:
            nem = sp.posthoc_nemenyi_friedman(frame.to_numpy())
            nem.index = nem.columns = frame.columns
            nemenyi[metric] = nem
        for model_a, model_b in comparisons:
            diff = (frame[model_a] - frame[model_b]).to_numpy()
            t_stat, t_p = stats.ttest_rel(frame[model_a], frame[model_b])
            if np.allclose(diff, 0):
                w_stat, w_p = 0.0, 1.0
            else:
                w_stat, w_p = stats.wilcoxon(diff)
            sw_p = stats.shapiro(diff).pvalue if np.std(diff) > 0 else 1.0
            pair_rows.append(
                {
                    "Metric": metric,
                    "A": model_a,
                    "B": model_b,
                    "Mean_difference": diff.mean(),
                    "t_statistic": t_stat,
                    "t_p": t_p,
                    "Wilcoxon_statistic": w_stat,
                    "Wilcoxon_p": w_p,
                    "Shapiro_p": sw_p,
                }
            )

    pair_df = pd.DataFrame(pair_rows)
    p_family = np.r_[pair_df["t_p"].fillna(1), pair_df["Wilcoxon_p"].fillna(1)]
    adjusted = multipletests(p_family, method="holm")[1]
    pair_df["t_Holm"] = adjusted[: len(pair_df)]
    pair_df["Wilcoxon_Holm"] = adjusted[len(pair_df) :]
    return pd.DataFrame(omnibus), pair_df, frames, nemenyi


def _bootstrap_scores(y: np.ndarray, prob: np.ndarray, indices: np.ndarray) -> dict[str, np.ndarray]:
    yy = y[indices]
    pp = prob[indices]
    pred = pp >= 0.5
    tp = np.sum(pred & (yy == 1), axis=1)
    fp = np.sum(pred & (yy == 0), axis=1)
    fn = np.sum(~pred & (yy == 1), axis=1)
    f1 = 2 * tp / (2 * tp + fp + fn)

    pos = yy.sum(axis=1)
    neg = yy.shape[1] - pos
    ranks = stats.rankdata(pp, axis=1, method="average")
    auc = (np.sum(ranks * yy, axis=1) - pos * (pos + 1) / 2) / (pos * neg)

    clipped = np.clip(pp, np.finfo(float).eps, 1 - np.finfo(float).eps)
    loss = -np.mean(yy * np.log(clipped) + (1 - yy) * np.log(1 - clipped), axis=1)
    return {"F1": f1, "ROC_AUC": auc, "LogLoss": loss}


def paired_bootstrap(predictions: pd.DataFrame, comparisons: list[tuple[str, str]], B: int = 5000):
    y = predictions["is_ai"].to_numpy()
    rng = np.random.default_rng(2026)
    indices = rng.integers(0, len(y), (B, len(y)))
    pos = y[indices].sum(axis=1)
    indices = indices[(pos > 0) & (pos < len(y))]

    names = {n for pair in comparisons for n in pair}
    scores = {name: _bootstrap_scores(y, predictions[name].to_numpy(), indices) for name in names}

    metric_fns = [
        ("F1", lambda yt, p: f1_score(yt, p >= 0.5)),
        ("ROC_AUC", roc_auc_score),
        ("LogLoss", lambda yt, p: log_loss(yt, p, labels=[0, 1])),
    ]
    rows = []
    mc_rows = []
    for model_a, model_b in comparisons:
        pa = predictions[model_a].to_numpy()
        pb = predictions[model_b].to_numpy()
        for label, fn in metric_fns:
            delta = scores[model_a][label] - scores[model_b][label]
            lo, hi = np.quantile(delta, [0.025, 0.975])
            rows.append(
                {
                    "A": model_a,
                    "B": model_b,
                    "Metric": label,
                    "Difference": fn(y, pa) - fn(y, pb),
                    "CI_low": lo,
                    "CI_high": hi,
                    "Resamples": len(indices),
                }
            )
        ca = (pa >= 0.5) == y
        cb = (pb >= 0.5) == y
        contingency = np.array(
            [
                [(ca & cb).sum(), (ca & ~cb).sum()],
                [(~ca & cb).sum(), (~ca & ~cb).sum()],
            ]
        )
        res = mcnemar(contingency, exact=True)
        mc_rows.append(
            {
                "A": model_a,
                "B": model_b,
                "A_only_correct": contingency[0, 1],
                "B_only_correct": contingency[1, 0],
                "Statistic": res.statistic,
                "p": res.pvalue,
            }
        )

    mc_df = pd.DataFrame(mc_rows)
    mc_df["p_Holm"] = multipletests(mc_df["p"], method="holm")[1]
    return pd.DataFrame(rows), mc_df


def laplace_evidence(X: np.ndarray, y, sd: float = 2.5):
    \"\"\"Laplace approximation to log p(y | X) under N(0, diag(prior_sd^2)).\"\"\"
    X_design = np.column_stack([np.ones(len(X)), X])
    y_arr = np.asarray(y, dtype=float)
    prior_sd = np.r_[5.0, np.repeat(sd, X_design.shape[1] - 1)]
    prec = 1.0 / (prior_sd**2)

    def objective(beta):
        z = X_design @ beta
        return np.logaddexp(0, z).sum() - y_arr @ z + 0.5 * np.sum(prec * beta * beta)

    def grad(beta):
        return X_design.T @ (expit(X_design @ beta) - y_arr) + prec * beta

    fit = minimize(
        objective,
        np.zeros(X_design.shape[1]),
        jac=grad,
        method="L-BFGS-B",
        options={"maxiter": 10000, "ftol": 1e-13, "gtol": 1e-7},
    )
    beta = fit.x
    prob = expit(X_design @ beta)
    hessian = X_design.T @ ((prob * (1.0 - prob))[:, None] * X_design) + np.diag(prec)
    sign, logdet = np.linalg.slogdet(hessian)
    max_grad = float(np.max(np.abs(grad(beta))))
    if not fit.success or sign != 1 or max_grad > 1e-3:
        raise RuntimeError(f"Laplace fit failed: {fit.message}")

    logz = -objective(beta) - np.log(prior_sd).sum() - 0.5 * logdet
    return logz, {"converged": bool(fit.success), "max_gradient": max_grad, "parameters": len(beta)}


def bayesian_comparison(model_a, model_b, tr, te, name_a: str, name_b: str) -> pd.DataFrame:
    rows = []
    for sd in (1.0, 2.5, 5.0):
        ev = {}
        for name, model in ((name_a, model_a), (name_b, model_b)):
            x_tr = model.design(tr)
            x_te = model.design(te)
            log_tr, diag = laplace_evidence(x_tr, tr["is_ai"], sd)
            log_all, _ = laplace_evidence(
                np.vstack([x_tr, x_te]),
                np.r_[tr["is_ai"], te["is_ai"]],
                sd,
            )
            ev[name] = (log_tr, log_all - log_tr, diag)
        rows.append(
            {
                "A": name_a,
                "B": name_b,
                "Prior_SD": sd,
                "Train_n": len(tr),
                "Test_n": len(te),
                "A_parameters": ev[name_a][2]["parameters"],
                "B_parameters": ev[name_b][2]["parameters"],
                "A_log_predictive": ev[name_a][1],
                "B_log_predictive": ev[name_b][1],
                "Log_predictive_BF_A_over_B": ev[name_a][1] - ev[name_b][1],
                "Log_train_BF_A_over_B": ev[name_a][0] - ev[name_b][0],
                "Max_MAP_gradient": max(ev[name_a][2]["max_gradient"], ev[name_b][2]["max_gradient"]),
            }
        )
    return pd.DataFrame(rows)
"""

lab3_cells = [
    md("""
# Assignment 3 — Comparative evaluation and uncertainty
**Maksim Kostromitin and Majed Naser**

**Question:** How large and reliable are the differences between training-selected univariate and multivariate models?

All 31 trained candidates are evaluated on the exact same 390 holdout documents. We pair classical metrics with Friedman/Nemenyi rank tests, Holm-adjusted paired t-tests and Wilcoxon signed-rank tests, 5,000 paired bootstrap intervals, exact McNemar tests, leave-one-source-out transfer, and Laplace-integrated Bayesian model comparison.
"""),
    code("""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scikit_posthocs as sp
import seaborn as sns
from IPython.display import Markdown, display
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.feature_selection import RFE, SelectFromModel
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import (
    KBinsDiscretizer,
    MinMaxScaler,
    PolynomialFeatures,
    PowerTransformer,
    RobustScaler,
    StandardScaler,
)
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

plt.rcParams.update(
    {"figure.dpi": 110, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
)
sns.set_palette("colorblind")
pd.set_option("display.max_columns", 20)
pd.set_option("display.max_rows", 60)
""" + COMMON_DATA_BLOCK + """
df, train, test = load_data()
print(f"Original training n={len(train)}, fixed test n={len(test)}; disjoint IDs verified.")
"""),
    md("""
## Self-contained model, statistical test, and Laplace evidence helpers
"""),
    code(
        STUDY_MODEL_FULL.replace(
            """        if method in ("bn", "bn_aug"):
            if fit:
                self.bn_, self.bn_info_, self.bn_discrete_ = fit_network(arr, self.names_base_, y)
                self.mb_ = sorted(self.bn_.get_markov_blanket("is_ai"))
                self.keep_ = [self.names_base_.index(c) for c in self.mb_]
                if not self.keep_:
                    raise ValueError("Empty target Markov blanket")
            if method == "bn":
                arr = arr[:, self.keep_]
                if fit:
                    self.names_ = self.mb_.copy()

""",
            "",
        ).replace(
            """        if self.method == "bn_aug":
            arr, y_fit = augment_minority_bn(
                arr, y_fit, self.bn_, self.bn_discrete_, self.names_base_, self.seed
            )

""",
            "",
        )
        + "\n"
        + METRICS_AND_CV_BLOCK
        + "\n"
        + COMPARE_PLOT_BLOCK
    ),
    code(INFERENCE_BLOCK),
    md("""
## Classical performance comparison across all 31 models
"""),
    code("""
s1 = json.loads((ROOT / "results/lab1_selection.json").read_text())
s2 = json.loads((ROOT / "results/lab2_selection.json").read_text())
p1 = pd.read_csv(ROOT / "results/lab1_predictions.csv")
p2 = pd.read_csv(ROOT / "results/lab2_predictions.csv")

assert p1["doc_id"].equals(p2["doc_id"]) and np.array_equal(p1["is_ai"], p2["is_ai"])
predictions = p1.merge(p2.drop(columns=["source_model", "is_ai"]), on="doc_id", validate="one_to_one")
assert list(predictions["doc_id"]) == list(test["doc_id"])

all_metrics = pd.concat(
    [pd.read_csv(ROOT / "results/lab1_metrics.csv"), pd.read_csv(ROOT / "results/lab2_metrics.csv")],
    ignore_index=True,
)
all_metrics.to_csv(ROOT / "results/all_metrics.csv", index=False)
display(all_metrics.round(5))
compare_plot(all_metrics, "lab3_all_metrics")

uni, multi = s1["winner"], s2["winner"]
comparisons = list(
    dict.fromkeys(
        [
            (uni, "Raw converged"),
            (multi, uni),
            (multi, "Scaling only"),
            ("Full yeo-johnson", "Scaling only"),
        ]
    )
)
comparisons = [(a, b) for a, b in comparisons if a != b]
print("Declared comparisons:", comparisons)
"""),
    md("""
## Required statistical tests across 10 stratified holdout blocks
Friedman $H_0$: equal performance-rank distributions across matched blocks. Nemenyi tests pairwise rank differences after omnibus rejection. Paired t-test $H_0$: mean block difference is zero. Wilcoxon $H_0$: symmetric paired differences centered at zero. All tests are two-sided ($\\alpha = 0.05$) with Holm family-wise adjustment.
"""),
    code("""
omnibus, pairs, blocks, nemenyi = block_tests(predictions, comparisons)
omnibus.to_csv(ROOT / "results/friedman.csv", index=False)
pairs.to_csv(ROOT / "results/paired_tests.csv", index=False)
display(omnibus)
display(pairs.round(6))

for metric, frame in blocks.items():
    frame.to_csv(ROOT / "results" / f"blocks_{metric}.csv", index=False)
for metric, frame in nemenyi.items():
    frame.to_csv(ROOT / "results" / f"nemenyi_{metric}.csv", index_label="Model")

focus = list(dict.fromkeys(["Raw converged", "Scaling only", uni, multi]))
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.boxplot(data=blocks["NegLogLoss"][focus], ax=axes[0])
axes[0].tick_params(axis="x", rotation=25)
axes[0].set_ylabel("Negative log-loss on 39-document test blocks")
if "NegLogLoss" in nemenyi:
    sns.heatmap(nemenyi["NegLogLoss"].loc[focus, focus], annot=True, fmt=".3f", vmin=0, vmax=1, ax=axes[1])
    axes[1].set_title("Nemenyi p-values — full model family")
savefig("lab3_tests_revised")
"""),
    md("""
## Paired bootstrap intervals (B = 5,000), exact McNemar tests, and subgroup breakdown
"""),
    code("""
bootstrap, mc = paired_bootstrap(predictions, comparisons, B=5000)
bootstrap.to_csv(ROOT / "results/paired_bootstrap.csv", index=False)
mc.to_csv(ROOT / "results/mcnemar.csv", index=False)
display(bootstrap.round(6))
display(mc.round(6))

subgroup_rows = []
for source, group in predictions.groupby("source_model"):
    y_sub = group["is_ai"].to_numpy()
    for name in focus:
        prob = group[name].to_numpy()
        subgroup_rows.append(
            {
                "Source": source,
                "Model": name,
                "N": len(group),
                "Accuracy": np.mean((prob >= 0.5) == y_sub),
                "LogLoss": log_loss(y_sub, prob, labels=[0, 1]),
            }
        )
subgroups = pd.DataFrame(subgroup_rows)
subgroups.to_csv(ROOT / "results/subgroup_metrics.csv", index=False)
display(subgroups.round(5))
"""),
    md("""
## Training split sensitivity (10 additional training-only folds)
"""),
    code("""
sensitivity_configs = {
    "Selected univariate": s1["config"],
    "Selected multivariate": s2["config"],
    "Scaling only": {"prep": "scale"},
}
sensitivity_folds = []
for seed in (17, 83):
    sensitivity_folds.extend(
        list(StratifiedKFold(5, shuffle=True, random_state=seed).split(train, train["is_ai"]))
    )

sensitivity = evaluate_cv(sensitivity_configs, train, train["is_ai"], folds=sensitivity_folds)
sensitivity.to_csv(ROOT / "results/training_sensitivity.csv", index=False)
display(sensitivity.groupby("Model")[["LogLoss", "F1", "ROC_AUC"]].agg(["mean", "std"]).round(5))
"""),
    md("""
## Retrospective audit of the original claims
"""),
    code("""
legacy = pd.read_csv(ROOT / "results/original_predictions.csv")
legacy = legacy.merge(predictions[["doc_id", "Scaling only"]], on="doc_id", validate="one_to_one")
assert list(legacy["doc_id"]) == list(test["doc_id"])

legacy_pairs = [
    ("Original combined", "Original full univariate"),
    ("Original combined", "Scaling only"),
]
_, legacy_tests, _, _ = block_tests(legacy, legacy_pairs)
legacy_boot, legacy_mc = paired_bootstrap(legacy, legacy_pairs, B=5000)

legacy_tests.to_csv(ROOT / "results/original_paired_tests.csv", index=False)
legacy_boot.to_csv(ROOT / "results/original_bootstrap.csv", index=False)
legacy_mc.to_csv(ROOT / "results/original_mcnemar.csv", index=False)
display(legacy_tests.round(6))
display(legacy_boot.round(6))
display(legacy_mc.round(6))
"""),
    md("""
## Bayesian model comparison with Laplace integration and prior sensitivity
"""),
    code("""
m_uni = StudyModel(**s1["config"]).fit(train, train["is_ai"])
m_multi = StudyModel(**s2["config"]).fit(train, train["is_ai"])

bayes = bayesian_comparison(m_multi, m_uni, train, test, multi, uni)
bayes.to_csv(ROOT / "results/bayesian_comparison.csv", index=False)
display(bayes.round(6))

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(bayes["Prior_SD"], bayes["Log_predictive_BF_A_over_B"], "o-")
ax.axhline(0, color="grey", ls="--")
ax.set(
    xlabel="Coefficient prior SD",
    ylabel="Log predictive BF (multivariate / univariate)",
    title="Laplace approximation conditional on selected representations",
)
savefig("lab3_bayes_revised")
"""),
    md("""
## Leave-one-source-out transfer and practical recommendation
We withhold each of the 5 sources in turn from training, refit the three frozen configurations on the remaining four sources, and evaluate log-loss on the omitted source.
"""),
    code("""
transfer_rows = []
transfer_configs = [
    ("Scaling only", {"prep": "scale"}),
    (uni, s1["config"]),
    (multi, s2["config"]),
]
for source, held in train.groupby("source_model"):
    other = train.loc[train["source_model"] != source]
    for name, cfg in transfer_configs:
        model = StudyModel(**cfg).fit(other, other["is_ai"])
        prob = model.predict_proba(held)[:, 1]
        transfer_rows.append(
            {
                "Source": source,
                "Model": name,
                "N": len(held),
                "LogLoss": log_loss(held["is_ai"], prob, labels=[0, 1]),
                "Accuracy": np.mean((prob >= 0.5) == held["is_ai"]),
            }
        )

transfer = pd.DataFrame(transfer_rows)
transfer.to_csv(ROOT / "results/source_holdout.csv", index=False)
source_loss = transfer.pivot(index="Source", columns="Model", values="LogLoss").reset_index()
display(source_loss.round(4))

sel = all_metrics.set_index("Model")
rr = pairs[(pairs["A"] == multi) & (pairs["B"] == uni)]
test_summary = "; ".join(
    f"{row.Metric}: paired t Holm p={row.t_Holm:.4g}, Wilcoxon Holm p={row.Wilcoxon_Holm:.4g}"
    for _, row in rr.iterrows()
)
conclusion3 = (
    f"Training-selected multivariate model **{multi}** has holdout log-loss "
    f"{sel.loc[multi, 'LogLoss']:.4f}, versus {sel.loc[uni, 'LogLoss']:.4f} for **{uni}**. "
    f"F1 is {sel.loc[multi, 'F1']:.4f} versus {sel.loc[uni, 'F1']:.4f}. {test_summary}. "
    f"Across the declared prior widths, approximate log predictive Bayes factors range from "
    f"{bayes['Log_predictive_BF_A_over_B'].min():.2f} to "
    f"{bayes['Log_predictive_BF_A_over_B'].max():.2f}; positive values favor the multivariate "
    f"Bayesian counterpart. These comparisons do not support an automatic progression from more "
    f"preprocessing to better prediction. Interpret metric-specific paired intervals, corrected "
    f"tests, and prior sensitivity together. The already-inspected holdout and single-class "
    f"source structure limit confirmatory claims."
)
save_json("results/lab3_conclusion.json", {"text": conclusion3})
display(Markdown(conclusion3))
"""),
]


if __name__ == "__main__":
    write_nb("Lab1_Univariate.ipynb", lab1_cells)
    write_nb("Lab2_Multivariate.ipynb", lab2_cells)
    write_nb("Lab3_Evaluation.ipynb", lab3_cells)
