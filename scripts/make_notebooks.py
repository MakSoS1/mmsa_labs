"""Generate readable notebooks; execution is a separate, mandatory step."""
from pathlib import Path
import nbformat as nbf
import sys
ROOT=Path(__file__).resolve().parents[1]

def notebook(name,cells):
    if len(sys.argv)>1 and name not in sys.argv[1:]: return
    if name.startswith('Lab3'):
        cells += [('m', '## Source sensitivity and practical recommendation\nWe withhold each training source in turn, refit the frozen configurations on the other four sources, and compare log-loss on the omitted source.'),
                  ('c', "from analysis.interpretation import evidence\ninterpretation, cluster_counts, source_loss = evidence()\ndisplay(source_loss.round(4))\nfor paragraph in interpretation[2]:\n    display(Markdown(paragraph))")]
    n=nbf.v4.new_notebook(cells=[nbf.v4.new_markdown_cell(s) if kind=='m' else nbf.v4.new_code_cell(s) for kind,s in cells])
    n.metadata.kernelspec={'display_name':'Python (MMSA)','language':'python','name':'python3'}
    nbf.write(n,ROOT/name)

setup="""from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from analysis.core import *
from analysis.plots import *
pd.set_option('display.max_columns', 20)
pd.set_option('display.max_rows', 60)
df, train, test = load_data()
print(f'Original training n={len(train)}, fixed test n={len(test)}; disjoint document IDs verified.')
"""
notebook('Lab1_Univariate.ipynb',[
('m',"""# Assignment 1 — Univariate data quality and logistic classification
**Maksim Kostromitin and Majed Naser**

**Question:** Which univariate interventions improve logistic classification of the supplied Russian academic-text feature table?

We use 1,949 documents, 22 predictors (15 continuous and 7 discrete), and the original fixed 80/20 split. Corpus origins and generator names are supplied metadata, not independently verified: source JSONL files are absent. Features such as punctuation, references, and extraction artifacts may distinguish source processes rather than authorship generally.

**Revised protocol:** choose the univariate pipeline by the lowest mean log-loss on five fixed stratified **training** folds. Every learned preprocessing step is fitted within each fold; validation and test rows are never discarded. Secondary metrics are F1 and ROC-AUC. The existing holdout was inspected during earlier development, so final comparisons are exploratory. We do not resplit it to seek a favorable result.
"""),('c',setup),
('m',"""## Data integrity and descriptive statistics
Inspect training distributions, missingness, quartiles, range, skewness and excess kurtosis for every predictor. Non-normal predictors do not violate logistic-regression assumptions. The absence of parentheses makes a mean parenthetical length structurally undefined; a presence indicator may encode useful information without establishing a statistical MNAR mechanism.
"""),
('c',"""display(train.groupby(['source_model','is_ai']).size().rename('Training_n').to_frame())
print('Exact duplicate feature rows across complete supplied dataset:', df[FEATURES].duplicated().sum())
print('Flagged training rows by source:')
display(train.loc[noise_mask(train)].groupby('source_model').size().rename('Flagged').to_frame())
desc = descriptive(train)
display(desc.round(4))
"""),
('m',"""## Candidate methods and rationale
The baseline uses zero imputation solely to make fitting possible, with enough iterations to converge. Scaling-only isolates scale effects. Median imputation is robust to tails; a parentheses indicator represents structural absence. Iterative imputation is a multivariate benchmark, not evidence for univariate cleaning. Listwise deletion removes incomplete training rows only; medians fitted on retained training rows handle missing validation values so every method is judged on the same observations.

The predefined noise rule flags Cyrillic ratio below 0.70 (including missing), uppercase or comma ratios above 1, or mean sentence length above 150. It is a heuristic requiring raw-text inspection, not proof of corruption. Training-only deletion is compared with retaining those observations.

Winsorization uses training 1st/99th percentiles; IQR capping uses Q1−1.5 IQR and Q3+1.5 IQR. Power transformations apply to training-selected skewed nonbinary features. Character entropy is excluded from power fitting because its narrow support can cause unstable powers. We compare log, square root, Yeo–Johnson and shifted Box–Cox, plus standard, robust and min–max scaling.
"""),
('c',"""cv1 = evaluate_cv(LAB1, train, train.is_ai)
cv1.to_csv(ROOT/'results/lab1_cv_folds.csv',index=False)
cv_summary = cv1.groupby('Model').agg(CV_LogLoss=('LogLoss','mean'),SD_LogLoss=('LogLoss','std'),CV_F1=('F1','mean'),CV_AUC=('ROC_AUC','mean')).sort_values('CV_LogLoss')
display(cv_summary.round(5))
# Multivariate iterative imputation remains a benchmark, outside univariate selection.
uni_eligible = cv_summary.drop(index='Iterative imputation')
winner1 = uni_eligible.index[0]
save_json('results/lab1_selection.json', {'winner':winner1,'config':LAB1[winner1], 'selection':'minimum training 5-fold mean log-loss among univariate candidates'})
print('Training-CV selected univariate model:', winner1)
"""),
('m',"""## Frozen candidate comparison on the original holdout
The selection above precedes the following evaluation. All fitted candidates are retained, including scaling-only and unsuccessful treatments. Selection-fold standard deviations describe split variability, not confidence intervals for independent datasets. See Assignment 3 for paired uncertainty and multiplicity-adjusted tests.
"""),
('c',"""results1, predictions1, fitted1 = fit_candidates(LAB1, train, test)
results1.to_csv(ROOT/'results/lab1_metrics.csv',index=False)
predictions1.to_csv(ROOT/'results/lab1_predictions.csv',index=False)
display(results1.round(5))
compare_plot(results1, 'lab1_comparison_revised')
# An explicit before/after diagnostic for the historical full pipeline.
full = fitted1['Full yeo-johnson']
transformed = pd.DataFrame(full._base(train), columns=full.names_base_)
skew_comparison = pd.DataFrame({'Raw_train':train[CONT].skew(), 'Transformed_train':transformed[CONT].skew()})
skew_comparison.to_csv(ROOT/'results/lab1_skewness.csv',index_label='Feature')
display(skew_comparison.round(3))
# Full per-variable diagnostic and treatment record, derived from training only.
audit=[]
selected=fitted1[winner1]
for c in FEATURES:
    x=train[c].dropna();q1,q3=x.quantile([.25,.75]);iqr=q3-q1;mad=np.median(np.abs(x-x.median()))
    audit.append({'Feature':c,'Missing_pct':100*train[c].isna().mean(),
        'IQR_outlier_pct':100*((x<q1-1.5*iqr)|(x>q3+1.5*iqr)).mean(),
        'MAD_outlier_pct':100*(np.abs(.6745*(x-x.median())/(mad+1e-12))>3.5).mean(),
        'Selected_imputation':'zero' if selected.prep in ['raw','scale'] else selected.impute,
        'Selected_clipping':selected.clip if c in CONT else 'none',
        'Selected_transform':selected.transform if c in selected.skewed_ else 'none',
        'Interpretation':('structural absence indicator evaluated' if c=='mean_paren_len' else 'missing values require handling' if train[c].isna().any() else 'no missing observations')})
audit=pd.DataFrame(audit);audit.to_csv(ROOT/'results/lab1_variable_audit.csv',index=False);display(audit.round(3))
fig, axes = plt.subplots(2,4,figsize=(14,6))
from scipy import stats
for i,c in enumerate(['mean_sent_len','sent_len_std','digit_ratio','upper_ratio']):
    stats.probplot(train[c].dropna(),plot=axes[0,i]); axes[0,i].set_title(c+' raw')
    stats.probplot(transformed[c],plot=axes[1,i]); axes[1,i].set_title(c+' transformed')
savefig('lab1_qq_revised')
"""),
('m',"""## Results and conclusion
The following conclusion is generated from this execution. A predictive improvement does not establish that extraction artifacts were correctly repaired. Performance on this source mixture does not establish generalization to unseen generators or academic genres.
"""),
('c',"""r=results1.set_index('Model'); best=r.loc[winner1]; raw=r.loc['Raw converged']; scale=r.loc['Scaling only']; fullrow=r.loc['Full yeo-johnson']
conclusion1=(f'Training-only CV selected **{winner1}**. On the existing holdout its log-loss is {best.LogLoss:.4f}, F1 {best.F1:.4f}, and ROC-AUC {best.ROC_AUC:.4f}; the converged raw baseline has log-loss {raw.LogLoss:.4f} and F1 {raw.F1:.4f}. '
 f'Scaling-only gives F1 {scale.F1:.4f}, while the historical full Yeo–Johnson cleaning pipeline gives {fullrow.F1:.4f}. The chosen pipeline is determined by validation log-loss, not by the number of cleaning steps or the largest observed test score. '
 'These are exploratory point estimates; paired uncertainty is evaluated in Assignment 3. Normalizing predictor distributions is not itself a requirement of logistic regression.')
save_json('results/lab1_conclusion.json',{'text':conclusion1})
display(Markdown(conclusion1))
""")])

notebook('Lab2_Multivariate.ipynb',[
('m',"""# Assignment 2 — Dependencies and feature engineering
**Maksim Kostromitin and Majed Naser**

**Question:** Starting from the training-selected univariate representation, which multivariate methods improve probability prediction, and which primarily describe structure?

All models remain logistic classifiers, but polynomial and cluster features make their boundaries nonlinear in original predictor space and increase effective flexibility. We explicitly compare regularization strengths and do not claim constant model complexity. Five training folds select the multivariate winner by log-loss; the fixed, previously inspected holdout is used for exploratory comparison only.
"""),('c',setup+"""selection1=json.loads((ROOT/'results/lab1_selection.json').read_text())
base_config=selection1['config']; winner1=selection1['winner']
base=StudyModel(**base_config).fit(train,train.is_ai)
fit_train=train.loc[~noise_mask(train)].copy() if base.clean else train.copy()
print('Univariate starting representation:',winner1)
print('Rows retained for fitted-structure diagnostics:',len(fit_train))
"""),
('m',"""## Correlations, target relationships and multicollinearity
Pearson and Spearman matrices include the target. Predictor scatterplots expose nonlinear relations such as reciprocal punctuation measures; binned target rates describe associations rather than causal effects. VIF pruning removes the largest VIF until all are at most 10. Mahalanobis filtering is a separate heuristic candidate; a chi-square cutoff is approximate for these mixed, non-Gaussian predictors.
"""),('c',"""relations=relationships(fit_train,base)
a=base._base(fit_train)
vifs=pd.Series([variance_inflation_factor(a,i) for i in range(a.shape[1])],index=base.names_base_,name='VIF').sort_values(ascending=False)
vifs.to_csv(ROOT/'results/lab2_vif.csv',index_label='Feature');display(vifs.to_frame().round(3))
"""),
('m',"""## PCA and factor analysis
PCA retains 95% of training variance; it does not optimize class separation. Five-factor varimax analysis is exploratory. Factor labels must follow their actual high loadings and may change with representation. Both are evaluated as model candidates below.
"""),('c',"""pca=PCA().fit(a);fa=FactorAnalysis(n_components=5,rotation='varimax',random_state=42).fit(a)
loadings=pd.DataFrame(fa.components_.T,index=base.names_base_,columns=[f'Factor {i+1}' for i in range(5)])
loadings.to_csv(ROOT/'results/lab2_factor_loadings.csv',index_label='Feature');display(loadings.round(3))
for col in loadings:
    print(col, ':', ', '.join(f'{c} ({loadings.loc[c,col]:+.2f})' for c in loadings[col].abs().nlargest(3).index))
fig,axes=plt.subplots(1,2,figsize=(14,7))
axes[0].plot(np.arange(1,a.shape[1]+1),pca.explained_variance_ratio_.cumsum(),'o-');axes[0].axhline(.95,ls='--',color='grey');axes[0].set(xlabel='Components',ylabel='Cumulative explained variance',ylim=(0,1))
sns.heatmap(loadings,cmap='RdBu_r',center=0,annot=True,fmt='.2f',ax=axes[1],annot_kws={'size':7});savefig('lab2_factors_revised')
"""),
('m',"""## Manifold visualizations and clustering
Training-only t-SNE and UMAP are descriptive visualizations, not classifiers or proof of discrete natural classes. K-means is inspected using silhouette; GMM chooses 2–6 components by training BIC within each fit; Ward clustering supplies another view. GMM posterior features are evaluated separately, and class labels are not used in fitting the clusters.
"""),('c',"""from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage,dendrogram
import umap
embeddings={'t-SNE':TSNE(random_state=42,perplexity=30,init='pca').fit_transform(a),'UMAP':umap.UMAP(random_state=42,n_neighbors=20,min_dist=.15,n_jobs=1,compatibility_layout=True).fit_transform(a)}
fig,axes=plt.subplots(1,2,figsize=(14,5))
for ax,(name,xy) in zip(axes,embeddings.items()):
    for source in fit_train.source_model.unique():
        mask=fit_train.source_model.to_numpy()==source;ax.scatter(xy[mask,0],xy[mask,1],s=9,alpha=.6,label=source)
    ax.set_title(name+' — training data');ax.set_xlabel('Embedding coordinate 1');ax.set_ylabel('Embedding coordinate 2');ax.legend(fontsize=7)
savefig('lab2_manifolds_revised')
cluster_rows=[]
for k in range(2,7):
    km=KMeans(n_clusters=k,n_init=10,random_state=42).fit(a)
    gm=GaussianMixture(n_components=k,n_init=2,reg_covar=1e-3,random_state=42).fit(a)
    cluster_rows.append({'K':k,'Silhouette':silhouette_score(a,km.labels_),'GMM_BIC':gm.bic(a)})
clusters=pd.DataFrame(cluster_rows);clusters.to_csv(ROOT/'results/lab2_clusters.csv',index=False);display(clusters)
fig,axes=plt.subplots(1,2,figsize=(13,4));axes[0].plot(clusters.K,clusters.GMM_BIC,'o-');axes[0].set(xlabel='GMM components',ylabel='Training BIC')
dendrogram(linkage(a[np.random.default_rng(42).choice(len(a),250,replace=False)],method='ward'),truncate_mode='lastp',p=12,ax=axes[1]);axes[1].set(xlabel='Cluster',ylabel='Ward distance');savefig('lab2_clusters_revised')
"""),
('m',"""## Bayesian network and conditional dependence
We discretize **all** available predictors using training quantiles (or native categories for low-cardinality variables), learn a BIC hill-climbing graph with at most two parents, and smooth CPDs with a BDeu prior. Including all predictors avoids conflating manual screening with learned Markov-blanket selection. Graph directions are associational; observational structure learning alone does not establish causation.

The blanket candidate uses its selected original transformed predictors. A second candidate balances the minority training class by forward sampling discrete BN profiles and mapping states to training-bin medians. These approximate synthetic rows are not independent new evidence. We assess improvement rather than assume it. No holdout labels or subgroup outcomes guide augmentation.
"""),('c',"""from analysis.network import fit_network
from pgmpy.estimators.CITests import chi_square
import networkx as nx
bn, bn_info, bn_disc=fit_network(a,base.names_base_,fit_train.is_ai)
save_json('results/lab2_network.json',bn_info);print(json.dumps(bn_info,indent=2))
fig,ax=plt.subplots(figsize=(13,9));g=nx.DiGraph(bn.edges());g.add_nodes_from(bn.nodes());pos=nx.spring_layout(g,seed=42,k=1.1)
nx.draw_networkx(g,pos,ax=ax,node_size=1500,font_size=7,node_color=['#D55E00' if n=='is_ai' else '#56B4E9' if n in bn_info['blanket'] else '#cccccc' for n in g],arrowsize=12);ax.axis('off');savefig('lab2_network_revised')
# A fixed illustrative conditional-dependence example; not a search for significance.
ci_rows=[]
for conditioning in [[],['mean_word_len'],['mean_word_len','cliche_count']]:
    statistic,p,dof=chi_square('long_word_ratio','is_ai',conditioning,bn_disc,boolean=False)
    ci_rows.append({'X':'long_word_ratio','Y':'is_ai','Conditioned_on':str(conditioning),'Chi2':statistic,'p':p,'df':dof})
ci=pd.DataFrame(ci_rows);ci.to_csv(ROOT/'results/lab2_conditional_tests.csv',index=False);display(ci)
print('A nonsignificant test is not proof of conditional independence; sparsity after conditioning limits chi-square approximations.')
"""),
('m',"""## Fold-local multivariate model comparison
Interaction products, degree-2 polynomial terms, quantile bins, RFE and L1 feature selection are fitted only within each training fold. L1 here means L1-penalized logistic selection, not least-squares Lasso. Polynomial candidates compare C=10, 1, 0.1 and 0.01; the smallest mean validation log-loss chooses the multivariate model. Every candidate, including unsuccessful ones, is preserved for Assignment 3.
"""),('c',"""LAB2=lab2_candidates(base_config)
cv2=evaluate_cv(LAB2,train,train.is_ai);cv2.to_csv(ROOT/'results/lab2_cv_folds.csv',index=False)
cv2_summary=cv2.groupby('Model').agg(CV_LogLoss=('LogLoss','mean'),SD_LogLoss=('LogLoss','std'),CV_F1=('F1','mean'),CV_AUC=('ROC_AUC','mean')).sort_values('CV_LogLoss')
display(cv2_summary.round(5));winner2=cv2_summary.index[0]
save_json('results/lab2_selection.json',{'winner':winner2,'config':LAB2[winner2],'selection':'minimum training 5-fold mean log-loss'})
results2,predictions2,fitted2=fit_candidates(LAB2,train,test)
results2.to_csv(ROOT/'results/lab2_metrics.csv',index=False);predictions2.to_csv(ROOT/'results/lab2_predictions.csv',index=False)
display(results2.round(5));compare_plot(results2,'lab2_comparison_revised')
augmentation_rows=[]
from statsmodels.stats.proportion import proportion_confint
for source in test.source_model.unique():
    mask=test.source_model==source
    for name,p in [('Univariate',base.predict_proba(test)[:,1]),('BN augmentation',predictions2['BN augmentation'].to_numpy())]:
        correct=int(np.sum((p[mask]>=.5)==test.loc[mask,'is_ai'].to_numpy()));n=int(mask.sum());lo,hi=proportion_confint(correct,n,method='wilson')
        augmentation_rows.append({'Source':source,'Model':name,'N':n,'Class_recall':correct/n,'Wilson_low':lo,'Wilson_high':hi})
augmentation=pd.DataFrame(augmentation_rows);augmentation.to_csv(ROOT/'results/lab2_augmentation_subgroups.csv',index=False);display(augmentation.round(4))
"""),
('m',"""## Results and conclusion
Representation methods may help interpretation while hurting classification. Bayesian-network edges express fitted conditional dependencies, not verified causes of authorship. The final recommendation is based on the stated training selection criterion; holdout differences require paired evaluation in Assignment 3.
"""),('c',"""r=results2.set_index('Model');u=metrics(test.is_ai,base.predict_proba(test)[:,1]);w=r.loc[winner2]
conclusion2=(f'Training CV selected **{winner2}**. Its holdout log-loss is {w.LogLoss:.4f} versus {u["LogLoss"]:.4f} for the selected univariate model; F1 is {w.F1:.4f} versus {u["F1"]:.4f}. '
 f'PCA yields log-loss {r.loc["PCA 95","LogLoss"]:.4f}; GMM augmentation yields {r.loc["GMM","LogLoss"]:.4f}. These methods should not be described as universally beneficial. '
 f'The training network blanket contains {len(bn_info["blanket"])} of {len(base.names_base_)} candidate predictors. Its interpretation is conditional on discretization and the source mixture. '
 'Polynomial features change model flexibility even though the final estimator is logistic regression. Statistical uncertainty is assessed next.')
save_json('results/lab2_conclusion.json',{'text':conclusion2});display(Markdown(conclusion2))
""")])

notebook('Lab3_Evaluation.ipynb',[
('m',"""# Assignment 3 — Comparative evaluation and uncertainty
**Maksim Kostromitin and Majed Naser**

**Question:** How large and reliable are the differences between training-selected univariate and multivariate models?

All trained candidates are compared on the same 390 original test IDs. The test set was already inspected during earlier development: the following evidence is exploratory and conditional on this dataset and fitted models. Paired bootstrapping reflects finite-test uncertainty, not the uncertainty of the entire model-selection process. The assignment permits partitioning the holdout into blocks for rank tests; these blocks are not independent external datasets or cross-validation refits.
"""),('c',setup+"""from analysis.inference import *
s1=json.loads((ROOT/'results/lab1_selection.json').read_text());s2=json.loads((ROOT/'results/lab2_selection.json').read_text())
p1=pd.read_csv(ROOT/'results/lab1_predictions.csv');p2=pd.read_csv(ROOT/'results/lab2_predictions.csv')
assert p1.doc_id.equals(p2.doc_id) and np.array_equal(p1.is_ai,p2.is_ai)
predictions=p1.merge(p2.drop(columns=['source_model','is_ai']),on='doc_id',validate='one_to_one')
assert list(predictions.doc_id)==list(test.doc_id)
all_metrics=pd.concat([pd.read_csv(ROOT/'results/lab1_metrics.csv'),pd.read_csv(ROOT/'results/lab2_metrics.csv')],ignore_index=True)
all_metrics.to_csv(ROOT/'results/all_metrics.csv',index=False);display(all_metrics.round(5));compare_plot(all_metrics,'lab3_all_metrics')
uni,multi=s1['winner'],s2['winner']
comparisons=list(dict.fromkeys([(uni,'Raw converged'),(multi,uni),(multi,'Scaling only'),('Full yeo-johnson','Scaling only')]))
comparisons=[(a,b) for a,b in comparisons if a!=b]
print('Declared comparisons:',comparisons)
"""),
('m',"""## Required statistical tests
Friedman H0: models have the same performance-rank distribution across matched test blocks; H1: at least one differs. Nemenyi tests pairwise rank differences after omnibus rejection. Paired t-test H0: mean block difference is zero. Wilcoxon H0: paired differences have a symmetric distribution centered on zero. Tests are two-sided at alpha=0.05.

All reported t/Wilcoxon comparisons across three metrics form one Holm-adjusted family. Nemenyi handles its own all-model pairwise family. Shapiro–Wilk is diagnostic only: failure to reject normality is not proof. Report both raw and adjusted p-values and the magnitude of the difference.
"""),('c',"""omnibus,pairs,blocks,nemenyi=block_tests(predictions,comparisons)
omnibus.to_csv(ROOT/'results/friedman.csv',index=False);pairs.to_csv(ROOT/'results/paired_tests.csv',index=False)
display(omnibus);display(pairs.round(6))
for metric,frame in blocks.items():frame.to_csv(ROOT/'results'/f'blocks_{metric}.csv',index=False)
for metric,frame in nemenyi.items():frame.to_csv(ROOT/'results'/f'nemenyi_{metric}.csv',index_label='Model')
focus=list(dict.fromkeys(['Raw converged','Scaling only',uni,multi]))
fig,axes=plt.subplots(1,2,figsize=(13,5))
sns.boxplot(data=blocks['NegLogLoss'][focus],ax=axes[0]);axes[0].tick_params(axis='x',rotation=25);axes[0].set_ylabel('Negative log-loss on 39-document test blocks')
if 'NegLogLoss' in nemenyi:sns.heatmap(nemenyi['NegLogLoss'].loc[focus,focus],annot=True,fmt='.3f',vmin=0,vmax=1,ax=axes[1]);axes[1].set_title('Nemenyi p-values — full model family')
savefig('lab3_tests_revised')
"""),
('m',"""## Additional paired robustness checks
Use 5,000 paired document bootstrap resamples to estimate 95% percentile intervals for differences in F1, AUC and log-loss. The same sampled documents are used for both models. Intervals are pointwise exploratory intervals, not simultaneous confidence bounds.

Exact McNemar tests compare discordant threshold-based errors on the identical test documents; H0 is equal discordant error probabilities. Holm correction covers all McNemar comparisons. These complement probability-quality tests rather than replace them.
"""),('c',"""bootstrap,mc=paired_bootstrap(predictions,comparisons,B=5000)
bootstrap.to_csv(ROOT/'results/paired_bootstrap.csv',index=False);mc.to_csv(ROOT/'results/mcnemar.csv',index=False)
display(bootstrap.round(6));display(mc.round(6))
subgroups=[]
for source,group in predictions.groupby('source_model'):
    for name in focus:
        y=group.is_ai.to_numpy();p=group[name].to_numpy()
        subgroups.append({'Source':source,'Model':name,'N':len(group),'Accuracy':np.mean((p>=.5)==y),'LogLoss':log_loss(y,p,labels=[0,1])})
subgroups=pd.DataFrame(subgroups);subgroups.to_csv(ROOT/'results/subgroup_metrics.csv',index=False);display(subgroups.round(5))
print('Each source subgroup contains one class: within-source AUC is undefined, so it is not reported.')
"""),
('m',"""## Training split sensitivity
Repeat the frozen finalist configurations on ten new training-only folds (five folds each at seeds 17 and 83). Preprocessing and supervised selection are refitted inside every fold. This assesses split sensitivity but is not independent confirmation: these configurations were chosen using the same training dataset. No significance test treats the overlapping training folds as independent replications.
"""),('c',"""from sklearn.model_selection import StratifiedKFold
sensitivity_configs={'Selected univariate':s1['config'],'Selected multivariate':s2['config'],'Scaling only':LAB1['Scaling only']}
sensitivity_folds=[]
for seed in [17,83]:sensitivity_folds.extend(list(StratifiedKFold(5,shuffle=True,random_state=seed).split(train,train.is_ai)))
sensitivity=evaluate_cv(sensitivity_configs,train,train.is_ai,folds=sensitivity_folds)
sensitivity.to_csv(ROOT/'results/training_sensitivity.csv',index=False)
display(sensitivity.groupby('Model')[['LogLoss','F1','ROC_AUC']].agg(['mean','std']).round(5))
"""),
('m',"""## Retrospective audit of the original claims
The original commit's saved predictions are preserved with their document IDs and artifact hash. We compare the original combined and full-univariate models directly, and include the revised converged scaling-only control. These are explicitly retrospective comparisons, separate from the training-selected finalists; they do not justify switching the winner after seeing test scores. Holm correction covers the declared retrospective t/Wilcoxon family, and bootstrap intervals are exploratory pointwise intervals.
"""),('c',"""legacy=pd.read_csv(ROOT/'results/original_predictions.csv')
legacy=legacy.merge(predictions[['doc_id','Scaling only']],on='doc_id',validate='one_to_one')
assert list(legacy.doc_id)==list(test.doc_id)
legacy_pairs=[('Original combined','Original full univariate'),('Original combined','Scaling only')]
_,legacy_tests,_,_=block_tests(legacy,legacy_pairs)
legacy_boot,legacy_mc=paired_bootstrap(legacy,legacy_pairs,B=5000)
legacy_tests.to_csv(ROOT/'results/original_paired_tests.csv',index=False)
legacy_boot.to_csv(ROOT/'results/original_bootstrap.csv',index=False)
legacy_mc.to_csv(ROOT/'results/original_mcnemar.csv',index=False)
display(legacy_tests.round(6));display(legacy_boot.round(6));display(legacy_mc.round(6))
"""),
('m',"""## Bayesian comparison with parameter uncertainty
Fit Bayesian logistic counterparts of the two training-selected representations using independent zero-mean Gaussian coefficient priors (SD 1, 2.5 and 5; intercept SD 5). Both use the same original training observations, even if a preprocessing candidate removed rows when fitting its frequentist classifier.

We approximate each marginal likelihood with Laplace integration at the posterior mode, including the Gaussian prior normalizer and Hessian determinant. Conditional predictive evidence is log p(y_train,y_test | X,M) − log p(y_train | X,M). Subtracting these between models gives the log predictive Bayes factor. This is different from exponentiating the difference between point-estimated test log-likelihoods.

The approximation is conditional on feature representations selected and fitted using training data. It does not integrate over preprocessing or model-selection uncertainty. Training evidence after feature selection is descriptive; predictive evidence remains exploratory because this holdout has already been inspected. Prior sensitivity and MAP convergence diagnostics are reported, without calling the result definitive confirmation.
"""),('c',"""m_uni=StudyModel(**s1['config']).fit(train,train.is_ai)
m_multi=StudyModel(**s2['config']).fit(train,train.is_ai)
bayes=bayesian_comparison(m_multi,m_uni,train,test,multi,uni)
bayes.to_csv(ROOT/'results/bayesian_comparison.csv',index=False);display(bayes.round(6))
fig,ax=plt.subplots(figsize=(7,4));ax.plot(bayes.Prior_SD,bayes.Log_predictive_BF_A_over_B,'o-');ax.axhline(0,color='grey',ls='--');ax.set(xlabel='Coefficient prior SD',ylabel='Log predictive BF (multivariate / univariate)',title='Laplace approximation conditional on selected representations');savefig('lab3_bayes_revised')
"""),
('m',"""## Conclusion and limits
Conclusions below are generated from the current metrics and tests. A small p-value does not measure effect size; a large p-value does not establish equivalence. Generalization to unseen generators, genres, and extraction pipelines requires new data.
"""),('c',"""sel=all_metrics.set_index('Model');rr=pairs[(pairs.A==multi)&(pairs.B==uni)]
parts=[]
for _,row in rr.iterrows():
    parts.append(f'{row.Metric}: paired t Holm p={row.t_Holm:.4g}, Wilcoxon Holm p={row.Wilcoxon_Holm:.4g}')
conclusion3=(f'Training-selected multivariate model **{multi}** has holdout log-loss {sel.loc[multi,"LogLoss"]:.4f}, versus {sel.loc[uni,"LogLoss"]:.4f} for **{uni}**. '
 f'F1 is {sel.loc[multi,"F1"]:.4f} versus {sel.loc[uni,"F1"]:.4f}. '+ '; '.join(parts)+'. '
 f'Across the declared prior widths, approximate log predictive Bayes factors range from {bayes.Log_predictive_BF_A_over_B.min():.2f} to {bayes.Log_predictive_BF_A_over_B.max():.2f}; positive values favor the multivariate Bayesian counterpart. '
 'These comparisons do not support an automatic progression from more preprocessing to better prediction. Interpret metric-specific paired intervals, corrected tests, and prior sensitivity together. The already-inspected holdout and unverified raw corpus provenance limit confirmatory claims.')
save_json('results/lab3_conclusion.json',{'text':conclusion3});display(Markdown(conclusion3))
""")])
