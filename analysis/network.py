"""Discrete dependency learning; graph directions are not causal identification."""
import logging
logging.getLogger("pgmpy").setLevel(logging.WARNING)
import numpy as np
import pandas as pd
from pgmpy.estimators import HillClimbSearch, BIC, PC
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.sampling import BayesianModelSampling

def fit_network(a,names,y):
    d=pd.DataFrame(index=range(len(a)))
    for i,c in enumerate(names):
        x=pd.Series(a[:,i])
        if x.nunique()<=3: d[c]=pd.factorize(x,sort=True)[0]
        else:d[c]=pd.qcut(x,3,labels=False,duplicates='drop').astype(int)
    d['is_ai']=np.asarray(y,dtype=int)
    dag=HillClimbSearch(d).estimate(scoring_method=BIC(d),max_indegree=2,max_iter=500,show_progress=False)
    bn=DiscreteBayesianNetwork(dag.edges());bn.add_nodes_from(d.columns)
    from pgmpy.estimators import BayesianEstimator
    cpds=BayesianEstimator(bn,d).get_parameters(prior_type='BDeu',equivalent_sample_size=5)
    bn.add_cpds(*cpds)
    info={'edges':list(bn.edges()),'blanket':sorted(bn.get_markov_blanket('is_ai')),'excluded':sorted(set(names)-set(bn.get_markov_blanket('is_ai'))),'scope':'Associational graph from discretized training variables; not an identified causal graph.'}
    return bn,info,d

def augment(a,y,bn,d,names,seed):
    """Balance minority class in fold training data only using sampled BN profiles.

    Reverse quantization uses observed within-bin medians; synthetic profiles are
    approximations rather than new independent observations.
    """
    counts=np.bincount(y,minlength=2);minor=int(np.argmin(counts));n=int(abs(counts[0]-counts[1]))
    if n==0:return a,y
    samples=BayesianModelSampling(bn).forward_sample(size=max(1000,10*n),seed=seed,show_progress=False)
    samples=samples.loc[samples.is_ai==minor]
    if len(samples)<n:raise RuntimeError('Insufficient minority BN samples')
    samples=samples.iloc[:n];syn=np.zeros((n,len(names)))
    for j,c in enumerate(names):
        med=pd.Series(a[:,j]).groupby(d[c]).median()
        syn[:,j]=samples[c].map(med).fillna(np.median(a[:,j]))
    return np.vstack([a,syn]),np.r_[y,np.repeat(minor,n)]
