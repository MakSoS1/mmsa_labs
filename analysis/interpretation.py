"""Generate student-facing explanations from the supplied data and frozen models."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from .core import ROOT, StudyModel, load_data, noise_mask


def evidence():
    _, train, _ = load_data()
    read = lambda name: pd.read_csv(ROOT / "results" / name)
    selections = [json.loads((ROOT / "results" / f"lab{i}_selection.json").read_text()) for i in [1, 2]]
    flagged = train.loc[noise_mask(train)]
    refs = train.specific_ref_count
    long_refs = refs > refs.quantile(.75) + 1.5 * (refs.quantile(.75) - refs.quantile(.25))
    notes1 = [
        f"Parenthetical length is undefined in {train.mean_paren_len.isna().sum()} of {len(train)} training excerpts. A text with no eligible parentheses has no average span length. Median imputation supplies a numerical input, while the indicator preserves the distinction between an absent span and a typical span.",
        f"The noise rule flags {len(flagged)} training rows, including {(flagged.is_ai==0).sum()} human excerpts. Its uppercase ratio can exceed one because the numerator counts all Unicode uppercase characters and the denominator counts only Latin and Cyrillic letters. Those rows warrant an extraction check. A high legal-reference count has a different interpretation: {long_refs.sum()} training excerpts exceed its upper IQR fence, and {(long_refs & ~noise_mask(train)).sum()} of those pass every noise check. Repeated dates, statutes and case numbers can legitimately produce that tail. The selected pipeline retains the discrete reference counts.",
        "On the holdout, median imputation plus a presence indicator gives log-loss 0.1689. Adding the training-row filter raises it to 0.3181. Adding winsorization to that filtered pipeline brings it back to 0.1797. Removing extreme training examples leaves the model exposed to extreme test examples. This pattern is consistent with that explanation, although verifying individual extraction failures requires the original text."
    ]
    factors = read("lab2_factor_loadings.csv").set_index("Feature")
    axes = [("Lexical diversity","ttr","hapax_ratio"),("Sentence segmentation","sent_count","mean_sent_len"),("Punctuation density","comma_rate","words_per_comma"),("Word length","mean_word_len","long_word_ratio"),("Numeric and citation content","digit_ratio","specific_ref_count")]
    notes2 = []
    for i,(label,a,b) in enumerate(axes,1):
        col=f"Factor {i}"
        notes2.append(f"{label}. Factor {i} loads {factors.loc[a,col]:+.2f} on {a} and {factors.loc[b,col]:+.2f} on {b}.")
    notes2 = [" ".join(notes2[:2])+" More detected sentences and shorter average sentences describe how an excerpt was segmented.", " ".join(notes2[2:])+" Commas per token and tokens per comma are reciprocals wherever both are defined. Their opposite loadings have a mechanical explanation. The two word-length features also share a construction. Conditioning on mean word length changes the long-word ratio association with class from p < 0.001 to p = 0.109 in the discretized training data."]
    m=StudyModel(**selections[0]["config"],method="gmm").fit(train,train.is_ai)
    retained=train.loc[~noise_mask(train)] if m.clean else train
    labels=m.gmm_.predict(m._base(retained))
    cross=pd.crosstab(pd.Series(labels,index=retained.index,name="Component"),retained.source_model)
    cross.to_csv(ROOT/"results/cluster_sources.csv")
    gen=cross.drop(columns=["human_article","human_thesis"]).sum(axis=1)
    total=cross.sum(axis=1)
    k=(gen/total).idxmax()
    notes2 += [f"The BIC search selected {len(cross)} mixture components from the tested range of two through six. Component {k} contains {gen[k]} generated excerpts among {total[k]} documents. The strongest K-means silhouette is only 0.169, so source enrichment can coexist with substantial overlap. Six is the edge of the search range and cannot establish the true number of writing styles.",
               "For Qwen, both the univariate and augmented models classify 43 of 44 holdout documents correctly. A single changed decision moves subgroup recall by 2.27 percentage points. At this resolution, equal recall offers little evidence about a small augmentation benefit."]
    rows=[]
    for source, held in train.groupby("source_model"):
        other=train.loc[train.source_model!=source]
        for name,cfg in [("Scaling only",{"prep":"scale"})]+[(v["winner"],v["config"]) for v in selections]:
            model=StudyModel(**cfg).fit(other,other.is_ai)
            prob=model.predict_proba(held)[:,1]
            rows.append(dict(Source=source,Model=name,N=len(held),LogLoss=log_loss(held.is_ai,prob,labels=[0,1]),Accuracy=np.mean((prob>=.5)==held.is_ai)))
    transfer=pd.DataFrame(rows)
    transfer.to_csv(ROOT/"results/source_holdout.csv",index=False)
    pivot=transfer.pivot(index="Source",columns="Model",values="LogLoss")
    n=int((pivot["Scaling only"]<pivot[selections[1]["winner"]]).sum())
    notes3=["For future texts from these sources, scaling alone is a reasonable working choice. It uses 22 features and achieves F1 0.9448 and log-loss 0.1661. Training validation selected the 299-feature polynomial model, whose holdout log-loss is 0.1668. Its paired 95% interval versus scaling spans a loss reduction of 0.0446 through an increase of 0.0616. This is a practical simplicity recommendation. The interval leaves room for differences in either direction.",
            f"To examine source dependence, we froze the three configurations, withheld each source in turn from the original training set, refitted everything on the remaining four sources, and scored the omitted documents. Scaling alone achieved lower log-loss than the polynomial model for {n} of five omitted sources. Each source contains only one class, and omitting it also changes class prevalence. This sensitivity check combines those effects. Configuration selection had already used these training data, so it remains exploratory."]
    return [notes1,notes2,notes3],cross.reset_index(),pivot.reset_index()
