"""Targeted checks for leakage boundaries, row preservation and evidence integration."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.integrate import quad
from scipy.special import expit
from analysis.core import *
from analysis.inference import laplace_evidence

_,tr,te=load_data()
m=StudyModel(prep='full',clip='winsor',indicator=True,transform='yeo-johnson',clean=True).fit(tr,tr.is_ai)
lo=m.lo_.copy();mean=m.scale_.mean_.copy()
p=m.predict_proba(te)
changed=te.copy();changed['is_ai']=1-changed.is_ai;changed['source_model']='ignored'
assert np.array_equal(p,m.predict_proba(changed)), 'Metadata or targets leaked into prediction'
changed[FEATURES]=changed[FEATURES]*100
m.predict_proba(changed)
assert np.array_equal(mean,m.scale_.mean_) and lo.equals(m.lo_), 'Prediction refitted preprocessing'
assert p.shape==(390,2) and np.isfinite(p).all()
assert len(m.design(te))==390
# Zero-feature logistic model reduces to a one-dimensional intercept integral.
y=np.r_[np.zeros(20),np.ones(20)]
logz,diag=laplace_evidence(np.zeros((40,0)),y)
f=lambda b:np.exp(np.sum(y*b-np.logaddexp(0,b))-.5*(b/5)**2)/(5*np.sqrt(2*np.pi))
exact=np.log(quad(f,-40,40,epsabs=1e-20)[0])
assert abs(logz-exact)<.03, (logz,exact)
print('PASS: preprocessing frozen at prediction, metadata excluded, all test rows retained, finite probabilities, Laplace normalizer checked against quadrature.')
print('Intercept-only Laplace minus exact log evidence:',logz-exact)

# Check vectorized bootstrap metrics against independent sklearn implementations,
# including probability ties, which require average ranks for ROC-AUC.
from analysis.inference import _bootstrap_scores
from sklearn.metrics import f1_score,roc_auc_score,log_loss
rng=np.random.default_rng(8);y=np.tile([0,1],50);prob=np.round(rng.uniform(size=100),1)
ix=rng.integers(0,100,(20,100));scores=_bootstrap_scores(y,prob,ix)
for i,j in enumerate(ix):
    assert np.isclose(scores['F1'][i],f1_score(y[j],prob[j]>=.5))
    assert np.isclose(scores['ROC_AUC'][i],roc_auc_score(y[j],prob[j]))
    assert np.isclose(scores['LogLoss'][i],log_loss(y[j],prob[j]))
print('PASS: vectorized paired bootstrap agrees with sklearn, including ties and boundary probabilities.')

# Reconcile every published holdout score with the corresponding document IDs.
csv_dir=ROOT/'results'
if (csv_dir/'all_metrics.csv').exists():
    table=pd.read_csv(csv_dir/'all_metrics.csv').set_index('Model')
    count=0
    for lab in (1,2):
        predictions=pd.read_csv(csv_dir/f'lab{lab}_predictions.csv')
        assert predictions.doc_id.tolist()==te.doc_id.tolist()
        assert np.array_equal(predictions.is_ai,te.is_ai)
        for name in predictions.columns.difference(['doc_id','source_model','is_ai']):
            scores=metrics(te.is_ai,predictions[name].to_numpy())
            for key,score in scores.items():
                assert abs(score-table.loc[name,key])<1e-8, (name,key,score,table.loc[name,key])
            count+=1
    assert count==len(table)
    print(f'PASS: all eight metrics agree for {count} models on the same {len(te)} documents.')
