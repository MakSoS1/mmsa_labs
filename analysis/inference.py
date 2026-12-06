"""Paired exploratory tests and Laplace Bayesian logistic comparisons."""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score,roc_auc_score,log_loss
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.contingency_tables import mcnemar
import scikit_posthocs as sp

def block_tests(predictions,comparisons):
    y=predictions.is_ai.to_numpy(); names=[c for c in predictions if c not in ['doc_id','source_model','is_ai']]
    folds=list(StratifiedKFold(10,shuffle=True,random_state=42).split(np.zeros(len(y)),y))
    frames={}
    for metric in ['F1','ROC_AUC','NegLogLoss']:
        frame=pd.DataFrame(index=range(10))
        for name in names:
            p=predictions[name].to_numpy()
            frame[name]=[f1_score(y[ix],p[ix]>=.5) if metric=='F1' else roc_auc_score(y[ix],p[ix]) if metric=='ROC_AUC' else -log_loss(y[ix],p[ix],labels=[0,1]) for _,ix in folds]
        frames[metric]=frame
    omnibus=[];pair=[];nemenyi={}
    for metric,frame in frames.items():
        stat,p=stats.friedmanchisquare(*[frame[c] for c in frame]);omnibus.append(dict(Metric=metric,Statistic=stat,p=p))
        if p<.05:
            nem=sp.posthoc_nemenyi_friedman(frame.to_numpy());nem.index=nem.columns=frame.columns;nemenyi[metric]=nem
        for a,b in comparisons:
            d=(frame[a]-frame[b]).to_numpy();t,tp=stats.ttest_rel(frame[a],frame[b])
            w,wp=stats.wilcoxon(d) if not np.allclose(d,0) else (0.,1.)
            pair.append(dict(Metric=metric,A=a,B=b,Mean_difference=d.mean(),t_statistic=t,t_p=tp,Wilcoxon_statistic=w,Wilcoxon_p=wp,Shapiro_p=stats.shapiro(d).pvalue if np.std(d)>0 else 1.))
    pair=pd.DataFrame(pair)
    # One declared family for all reported t/Wilcoxon comparisons across metrics.
    ps=np.r_[pair.t_p.fillna(1),pair.Wilcoxon_p.fillna(1)]
    adjusted=multipletests(ps,method='holm')[1]
    pair['t_Holm']=adjusted[:len(pair)];pair['Wilcoxon_Holm']=adjusted[len(pair):]
    return pd.DataFrame(omnibus),pair,frames,nemenyi

def _bootstrap_scores(y,prob,indices):
    yy=y[indices];pp=prob[indices];pred=pp>=.5
    tp=np.sum(pred & (yy==1),axis=1);fp=np.sum(pred & (yy==0),axis=1);fn=np.sum(~pred & (yy==1),axis=1)
    f1=2*tp/(2*tp+fp+fn)
    pos=yy.sum(axis=1);neg=yy.shape[1]-pos
    ranks=stats.rankdata(pp,axis=1,method='average')
    auc=(np.sum(ranks*yy,axis=1)-pos*(pos+1)/2)/(pos*neg)
    pp=np.clip(pp,np.finfo(float).eps,1-np.finfo(float).eps)
    loss=-np.mean(yy*np.log(pp)+(1-yy)*np.log(1-pp),axis=1)
    return {'F1':f1,'ROC_AUC':auc,'LogLoss':loss}

def paired_bootstrap(predictions,comparisons,B=5000):
    y=predictions.is_ai.to_numpy();rng=np.random.default_rng(2026);indices=rng.integers(0,len(y),(B,len(y)))
    # Exclude undefined one-class AUC resamples; essentially impossible here.
    positive=y[indices].sum(axis=1);indices=indices[(positive>0)&(positive<len(y))]
    names=set(n for pair in comparisons for n in pair)
    scores={name:_bootstrap_scores(y,predictions[name].to_numpy(),indices) for name in names}
    rows=[];mc=[]
    for a,b in comparisons:
        pa,pb=predictions[a].to_numpy(),predictions[b].to_numpy()
        for label,fun in [('F1',lambda y,p:f1_score(y,p>=.5)),('ROC_AUC',roc_auc_score),('LogLoss',lambda y,p:log_loss(y,p,labels=[0,1]))]:
            delta=scores[a][label]-scores[b][label]
            lo,hi=np.quantile(delta,[.025,.975])
            rows.append(dict(A=a,B=b,Metric=label,Difference=fun(y,pa)-fun(y,pb),CI_low=lo,CI_high=hi,Resamples=len(indices)))
        ca=(pa>=.5)==y;cb=(pb>=.5)==y
        table=np.array([[(ca&cb).sum(),(ca&~cb).sum()],[(~ca&cb).sum(),(~ca&~cb).sum()]])
        result=mcnemar(table,exact=True)
        mc.append(dict(A=a,B=b,A_only_correct=table[0,1],B_only_correct=table[1,0],Statistic=result.statistic,p=result.pvalue))
    mc=pd.DataFrame(mc);mc['p_Holm']=multipletests(mc.p,method='holm')[1]
    return pd.DataFrame(rows),mc

def laplace_evidence(X,y,sd=2.5):
    """Log integral p(y|beta,X) Normal(beta;0,diag(prior_sd**2)) dbeta.

    Includes Gaussian prior normalizer and full Hessian determinant. MAP fit uses
    positive prior precision, including for collinear polynomial designs.
    """
    X=np.column_stack([np.ones(len(X)),X]);y=np.asarray(y,dtype=float)
    prior_sd=np.r_[5.,np.repeat(sd,X.shape[1]-1)];prec=1/prior_sd**2
    def objective(b):
        z=X@b
        return np.logaddexp(0,z).sum()-y@z+.5*np.sum(prec*b*b)
    def grad(b):return X.T@(expit(X@b)-y)+prec*b
    fit=minimize(objective,np.zeros(X.shape[1]),jac=grad,method='L-BFGS-B',options={'maxiter':10000,'ftol':1e-13,'gtol':1e-7})
    b=fit.x;p=expit(X@b);h=X.T@((p*(1-p))[:,None]*X)+np.diag(prec)
    sign,ld=np.linalg.slogdet(h)
    if not fit.success or sign!=1 or np.max(np.abs(grad(b)))>1e-3:raise RuntimeError(f'Laplace fit failed: {fit.message}')
    # log joint + d/2 log(2pi) - log|H|/2; constants cancel prior normalizer.
    logz=-objective(b)-np.log(prior_sd).sum()-.5*ld
    return logz,dict(converged=bool(fit.success),max_gradient=float(np.max(np.abs(grad(b)))),parameters=len(b))

def bayesian_comparison(model_a,model_b,tr,te,name_a,name_b):
    rows=[]
    for sd in [1.,2.5,5.]:
        evidence={}
        for name,model in [(name_a,model_a),(name_b,model_b)]:
            a,b=model.design(tr),model.design(te)
            # Same original training observations for both Bayesian counterparts.
            ltr,diag=laplace_evidence(a,tr.is_ai,sd)
            lall,_=laplace_evidence(np.vstack([a,b]),np.r_[tr.is_ai,te.is_ai],sd)
            evidence[name]=(ltr,lall-ltr,diag)
        train_bf=evidence[name_a][0]-evidence[name_b][0]
        test_bf=evidence[name_a][1]-evidence[name_b][1]
        rows.append(dict(A=name_a,B=name_b,Prior_SD=sd,Train_n=len(tr),Test_n=len(te),A_parameters=evidence[name_a][2]['parameters'],B_parameters=evidence[name_b][2]['parameters'],A_log_predictive=evidence[name_a][1],B_log_predictive=evidence[name_b][1],Log_predictive_BF_A_over_B=test_bf,Log_train_BF_A_over_B=train_bf,Max_MAP_gradient=max(evidence[name_a][2]['max_gradient'],evidence[name_b][2]['max_gradient'])))
    return pd.DataFrame(rows)
