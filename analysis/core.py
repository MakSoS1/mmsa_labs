"""Fold-local preprocessing and model comparison for the MMSA assignments."""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, PowerTransformer, PolynomialFeatures, KBinsDiscretizer
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.mixture import GaussianMixture
from sklearn.feature_selection import RFE, SelectFromModel
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, log_loss, brier_score_loss
from statsmodels.stats.outliers_influence import variance_inflation_factor

ROOT = Path(__file__).resolve().parents[1]
CONT = ['mean_word_len','long_word_ratio','mean_sent_len','sent_len_std','ttr','hapax_ratio','nominal_ratio','comma_rate','words_per_comma','digit_ratio','upper_ratio','cyrillic_ratio','char_entropy','word_entropy','mean_paren_len']
DISC = ['sent_count','cliche_count','enum_count','summary_count','specific_ref_count','has_yo','has_quotes']
FEATURES = CONT + DISC
for directory in ['results','figures','reports']:
    (ROOT/directory).mkdir(exist_ok=True)

def load_data():
    d = pd.read_csv(ROOT/'data/ai_human_academic_raw.csv')
    s = np.load(ROOT/'data/split_indices.npz')
    tr, te = d.iloc[s['train_idx']].copy(), d.iloc[s['test_idx']].copy()
    assert not set(tr.doc_id) & set(te.doc_id)
    assert d.doc_id.is_unique and len(te) == 390
    return d, tr, te

def noise_mask(X):
    return ((X.cyrillic_ratio.fillna(0)<.70) | (X.upper_ratio>1) | (X.comma_rate>1) | (X.mean_sent_len>150)).to_numpy()

class StudyModel(ClassifierMixin, BaseEstimator):
    """All learned preprocessing is fitted only by fit(X_train, y_train).

    Row filtering affects fit only. Every validation/test row receives a prediction.
    Feature expansions remain logistic models, nonlinear in original predictors.
    """
    def __init__(self, prep='scale', method='none', C=1., transform='none', clip='none', clean=False, indicator=False, impute='median', scaler='standard', seed=42):
        self.prep=prep; self.method=method; self.C=C; self.transform=transform
        self.clip=clip; self.clean=clean; self.indicator=indicator; self.impute=impute; self.scaler=scaler; self.seed=seed

    def _base(self, X, fit=False):
        if fit:
            if self.prep in ['raw','scale']:
                self.imputer_=SimpleImputer(strategy='constant',fill_value=0)
            elif self.impute=='iterative':
                from sklearn.experimental import enable_iterative_imputer
                from sklearn.impute import IterativeImputer
                self.imputer_=IterativeImputer(random_state=self.seed,max_iter=20)
            else:
                self.imputer_=SimpleImputer(strategy='median')
            self.imputer_.fit(X[FEATURES])
        a=pd.DataFrame(self.imputer_.transform(X[FEATURES]),columns=FEATURES,index=X.index)
        if self.indicator: a['has_parens']=X.mean_paren_len.notna().astype(float)
        if fit:
            self.names_base_=list(a.columns)
            if self.clip=='winsor': self.lo_, self.hi_=a[CONT].quantile(.01), a[CONT].quantile(.99)
            elif self.clip=='iqr':
                q1,q3=a[CONT].quantile(.25),a[CONT].quantile(.75)
                self.lo_,self.hi_=q1-1.5*(q3-q1),q3+1.5*(q3-q1)
        if self.clip!='none': a[CONT]=a[CONT].clip(self.lo_,self.hi_,axis=1)
        if fit:
            self.skewed_=[c for c in CONT+DISC[:5] if c!='char_entropy' and abs(a[c].skew())>.75 and a[c].nunique()>2]
            self.power_=None
            if self.transform in ['yeo-johnson','box-cox']:
                self.power_=PowerTransformer(method=self.transform,standardize=False)
                b=a[self.skewed_].clip(lower=0)+1e-5 if self.transform=='box-cox' else a[self.skewed_]
                self.power_.fit(b)
        if self.transform in ['log','sqrt']:
            a[self.skewed_]=np.log1p(a[self.skewed_].clip(lower=0)) if self.transform=='log' else np.sqrt(a[self.skewed_].clip(lower=0))
        elif self.power_ is not None:
            b=a[self.skewed_].clip(lower=0)+1e-5 if self.transform=='box-cox' else a[self.skewed_]
            a[self.skewed_]=self.power_.transform(b)
        if fit:
            self.scale_=None if self.prep=='raw' else {'standard':StandardScaler,'robust':RobustScaler,'minmax':MinMaxScaler}[self.scaler]().fit(a)
        return a.to_numpy() if self.scale_ is None else self.scale_.transform(a)

    def _features(self,a,y=None,fit=False):
        method=self.method
        if fit: self.names_=self.names_base_.copy()
        if method=='vif':
            if fit:
                keep=list(range(a.shape[1]))
                while len(keep)>2:
                    v=[variance_inflation_factor(a[:,keep],i) for i in range(len(keep))]
                    if max(v)<=10: break
                    keep.pop(int(np.argmax(v)))
                self.keep_=keep; self.names_=[self.names_[i] for i in keep]
            a=a[:,self.keep_]
        if method in ['pca','fa']:
            if fit:
                self.reducer_=PCA(n_components=.95,svd_solver='full') if method=='pca' else FactorAnalysis(n_components=5,rotation='varimax',random_state=self.seed)
                self.reducer_.fit(a)
            a=self.reducer_.transform(a)
            if fit:self.names_=[f'{method}_{i+1}' for i in range(a.shape[1])]
        if method=='rfe':
            if fit:
                self.select_=RFE(LogisticRegression(max_iter=5000,random_state=self.seed),n_features_to_select=12).fit(a,y)
                self.names_=list(np.array(self.names_)[self.select_.get_support()])
            a=self.select_.transform(a)
        if method=='interactions':
            pairs=[('cliche_count','nominal_ratio'),('ttr','sent_len_std'),('char_entropy','mean_word_len'),('specific_ref_count','digit_ratio'),('has_yo','cliche_count'),('summary_count','enum_count')]
            a=np.column_stack([a]+[a[:,self.names_base_.index(c)]*a[:,self.names_base_.index(d)] for c,d in pairs])
            if fit:self.names_ += [f'{c} * {d}' for c,d in pairs]
        if method=='binning':
            ix=[self.names_base_.index(c) for c in ['sent_count','cliche_count','specific_ref_count']]
            if fit:self.binner_=KBinsDiscretizer(n_bins=4,encode='onehot-dense',strategy='quantile',quantile_method='averaged_inverted_cdf').fit(a[:,ix])
            a=np.column_stack([np.delete(a,ix,axis=1), self.binner_.transform(a[:,ix])])
            if fit:self.names_=[n for i,n in enumerate(self.names_base_) if i not in ix]+list(self.binner_.get_feature_names_out())
        if method in ['gmm','combined']:
            if fit:
                candidates=[GaussianMixture(n_components=k,n_init=2,reg_covar=1e-3,random_state=self.seed).fit(a) for k in range(2,7)]
                self.gmm_=min(candidates,key=lambda m:m.bic(a))
            gp=self.gmm_.predict_proba(a)[:,:-1]  # remove redundant probability
        if method in ['poly','lasso','combined']:
            if fit:self.poly_=PolynomialFeatures(2,include_bias=False).fit(a)
            a=self.poly_.transform(a)
            if fit:self.names_=list(self.poly_.get_feature_names_out(self.names_base_))
        if method in ['gmm','combined']:
            a=np.column_stack([a,gp])
            if fit:self.names_ += [f'gmm_{i}' for i in range(gp.shape[1])]
        if method in ['poly','lasso','combined','interactions','gmm','binning']:
            if fit:self.feature_scale_=StandardScaler().fit(a)
            a=self.feature_scale_.transform(a)
        if method in ['lasso','combined']:
            if fit:
                self.selector_=SelectFromModel(LogisticRegression(C=.25,solver='liblinear',penalty='l1',max_iter=5000,random_state=self.seed)).fit(a,y)
                self.names_=list(np.array(self.names_)[self.selector_.get_support()])
            a=self.selector_.transform(a)
        if method in ['bn','bn_aug']:
            from analysis.network import fit_network, augment
            if fit:
                self.bn_,self.bn_info_,self.bn_discrete_=fit_network(a,self.names_base_,y)
                self.mb_=sorted(self.bn_.get_markov_blanket('is_ai'))
                self.keep_=[self.names_base_.index(c) for c in self.mb_]
                if not self.keep_:raise ValueError('Empty target Markov blanket')
            if method=='bn':
                a=a[:,self.keep_]
                if fit:self.names_=self.mb_.copy()
        return a

    def fit(self,X,y):
        y=np.asarray(y)
        mask=~noise_mask(X) if self.clean else np.ones(len(X),dtype=bool)
        if self.impute=='delete':mask &= X[FEATURES].notna().all(axis=1).to_numpy()
        self.n_removed_=int((~mask).sum())
        a=self._base(X.loc[mask],fit=True); yfit=y[mask]
        if self.method=='mahal':
            self.mu_=a.mean(0); self.inv_=np.linalg.pinv(np.cov(a,rowvar=False))
            d=a-self.mu_; keep=np.einsum('ij,jk,ik->i',d,self.inv_,d)<=stats.chi2.ppf(.99,a.shape[1])
            a=a[keep];yfit=yfit[keep];self.n_removed_+=int((~keep).sum())
        a=self._features(a,yfit,fit=True)
        if self.method=='bn_aug':
            from analysis.network import augment
            a,yfit=augment(a,yfit,self.bn_,self.bn_discrete_,self.names_base_,self.seed)
        self.model_=LogisticRegression(C=self.C,max_iter=20000 if self.prep=='raw' else 5000,tol=1e-8,random_state=self.seed).fit(a,yfit)
        self.converged_=int(self.model_.n_iter_.max())<self.model_.max_iter
        if not self.converged_:raise RuntimeError('Logistic regression did not converge')
        self.classes_=self.model_.classes_; self.n_features_in_=len(FEATURES)
        return self

    def design(self,X):return self._features(self._base(X))
    def predict_proba(self,X):return self.model_.predict_proba(self.design(X))
    def predict(self,X):return (self.predict_proba(X)[:,1]>=.5).astype(int)

def metrics(y,p):
    pred=p>=.5
    return dict(Accuracy=accuracy_score(y,pred),Precision=precision_score(y,pred,zero_division=0),Recall=recall_score(y,pred),F1=f1_score(y,pred),ROC_AUC=roc_auc_score(y,p),PR_AUC=average_precision_score(y,p),LogLoss=log_loss(y,p,labels=[0,1]),Brier=brier_score_loss(y,p))

def evaluate_cv(candidates,X,y,folds=None):
    if folds is None:folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(X,y))
    rows=[]
    for name,cfg in candidates.items():
        print('Training-only CV:',name,flush=True)
        for f,(itr,ival) in enumerate(folds):
            model=StudyModel(**cfg).fit(X.iloc[itr],np.asarray(y)[itr])
            p=model.predict_proba(X.iloc[ival])[:,1]
            rows.append(dict(Model=name,Fold=f,Features=len(model.names_),**metrics(np.asarray(y)[ival],p)))
    return pd.DataFrame(rows)

def fit_candidates(candidates,tr,te):
    rows=[]; predictions=te[['doc_id','source_model','is_ai']].reset_index(drop=True).copy(); fitted={}
    for name,cfg in candidates.items():
        print('Final fit:',name,flush=True)
        m=StudyModel(**cfg).fit(tr,tr.is_ai); p=m.predict_proba(te)[:,1]
        fitted[name]=m; predictions[name]=p
        rows.append(dict(Model=name,Features=len(m.names_),Train_removed=m.n_removed_,Converged=m.converged_,**metrics(te.is_ai,p)))
    return pd.DataFrame(rows),predictions,fitted

def save_json(path,obj):
    (ROOT/path).write_text(json.dumps(obj,indent=2,default=lambda v:v.item() if hasattr(v,'item') else str(v)))

LAB1={
 'Raw converged':dict(prep='raw'),
 'Scaling only':dict(prep='scale'),
 'Median scaled':dict(prep='full'),
 'Median indicator':dict(prep='full',indicator=True),
 'Delete incomplete train':dict(prep='full',impute='delete'),
 'Iterative imputation':dict(prep='full',impute='iterative'),
 'Clean median indicator':dict(prep='full',clean=True,indicator=True),
 'Winsor median indicator':dict(prep='full',clean=True,indicator=True,clip='winsor'),
 'IQR median indicator':dict(prep='full',clean=True,indicator=True,clip='iqr'),
}
for t in ['log','sqrt','yeo-johnson','box-cox']:
 LAB1[f'Full {t}']=dict(prep='full',clean=True,indicator=True,clip='winsor',transform=t)
for s in ['robust','minmax']:
 LAB1[f'YJ {s}']=dict(prep='full',clean=True,indicator=True,clip='winsor',transform='yeo-johnson',scaler=s)

def lab2_candidates(base):
    specs={'VIF':('vif',1.),'Mahalanobis':('mahal',1.),'PCA 95':('pca',1.),'Factor analysis':('fa',1.),'GMM':('gmm',1.),'Interactions':('interactions',1.),'Binning':('binning',1.),'Polynomial C10':('poly',10.),'Polynomial C1':('poly',1.),'Polynomial C01':('poly',.1),'Polynomial C001':('poly',.01),'L1 selected C03':('lasso',.3),'RFE':('rfe',1.),'BN blanket':('bn',1.),'BN augmentation':('bn_aug',1.),'Combined':('combined',.3)}
    return {name:{**base,'method':method,'C':c} for name,(method,c) in specs.items()}
