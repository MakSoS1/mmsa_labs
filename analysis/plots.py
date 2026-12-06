"""Readable figures and complete descriptive evidence."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from .core import ROOT, FEATURES, CONT, DISC
plt.rcParams.update({'figure.dpi':110,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
sns.set_palette('colorblind')

def savefig(name):
    plt.tight_layout();plt.savefig(ROOT/'figures'/f'{name}.png',dpi=180,bbox_inches='tight');plt.savefig(ROOT/'figures'/f'{name}.pdf',bbox_inches='tight');plt.show()

def descriptive(tr):
    d=tr[FEATURES].describe().T.rename(columns={'25%':'Q1','50%':'Median','75%':'Q3','std':'SD','mean':'Mean','min':'Min','max':'Max','count':'N'})
    d['Range']=d.Max-d.Min;d['Missing_pct']=tr[FEATURES].isna().mean()*100
    d['Skewness']=tr[FEATURES].skew();d['Excess_kurtosis']=tr[FEATURES].kurtosis()
    d['Type']=['continuous' if c in CONT else 'discrete' for c in d.index]
    d.to_csv(ROOT/'results/descriptive.csv',index_label='Feature')
    for kind in ['histogram','boxplot']:
        fig,axes=plt.subplots(6,4,figsize=(15,19))
        for ax,c in zip(axes.flat,FEATURES):
            if kind=='histogram':
                for label,col in [(0,'#0072B2'),(1,'#D55E00')]:
                    ax.hist(tr.loc[tr.is_ai==label,c].dropna(),bins=20,density=True,alpha=.5,label=['Human','Generated'][label],color=col)
            else:sns.boxplot(data=tr,x='is_ai',y=c,ax=ax,color='#56B4E9',fliersize=1)
            ax.set_title(c,fontsize=9);ax.set_xlabel('Class' if kind=='boxplot' else 'Feature value');ax.set_ylabel('Density' if kind=='histogram' else 'Value')
        for ax in list(axes.flat)[len(FEATURES):]:ax.axis('off')
        if kind=='histogram':axes.flat[0].legend(fontsize=7)
        fig.suptitle(f'Training data only: all 22 predictor {kind}s (full observed ranges)',y=1.002)
        savefig(f'lab1_all_{kind}s')
    # Report panels keep labels readable at A4 width.
    for start in range(0,len(FEATURES),6):
        fig,axes=plt.subplots(2,3,figsize=(10,7))
        for ax,c in zip(axes.flat,FEATURES[start:start+6]):
            for label,col in [(0,'#0072B2'),(1,'#D55E00')]:
                vals=tr.loc[tr.is_ai==label,c].dropna()
                ax.hist(vals,bins=20,density=True,alpha=.35,label=['Human','Generated'][label],color=col)
                if c in CONT and vals.nunique()>3:
                    sns.kdeplot(vals,ax=ax,color=col,linewidth=1,cut=0)
            ax.set_title(c,fontsize=11);ax.set_ylabel('Density');ax.set_xlabel('Value')
        for ax in list(axes.flat)[len(FEATURES[start:start+6]):]:ax.axis('off')
        axes.flat[0].legend(fontsize=9)
        savefig(f'lab1_distributions_panel_{start//6+1}')
    return d

def compare_plot(table,name):
    fig,axes=plt.subplots(1,2,figsize=(14,max(5,.3*len(table))))
    table=table.sort_values('LogLoss',ascending=False)
    axes[0].barh(table.Model,table.LogLoss,color='#0072B2');axes[0].set_xlabel('Holdout log-loss (lower is better)');axes[0].set_xlim(left=0)
    axes[1].barh(table.Model,table.F1,color='#D55E00');axes[1].set_xlabel('Holdout F1 (higher is better)');axes[1].set_xlim(0,1)
    savefig(name)

def relationships(tr,model):
    a=pd.DataFrame(model._base(tr),columns=model.names_base_,index=tr.index);a['is_ai']=tr.is_ai
    fig,axes=plt.subplots(1,2,figsize=(17,8))
    for ax,method in zip(axes,['pearson','spearman']):
        sns.heatmap(a.corr(method=method),vmin=-1,vmax=1,center=0,cmap='RdBu_r',ax=ax,cbar_kws={'shrink':.6});ax.set_title(f'{method.title()} correlations including target');ax.tick_params(labelsize=7)
    savefig('lab2_correlations_revised')
    for method in ['pearson','spearman']:
        fig,ax=plt.subplots(figsize=(10,9))
        sns.heatmap(a.corr(method=method),vmin=-1,vmax=1,center=0,cmap='RdBu_r',ax=ax,cbar_kws={'shrink':.7})
        ax.tick_params(labelsize=11);ax.set_title(method.title()+' training correlations including target')
        savefig('lab2_'+method+'_readable')
    fig,axes=plt.subplots(2,3,figsize=(13,8))
    for ax,(x,y) in zip(axes[0],[('ttr','hapax_ratio'),('comma_rate','words_per_comma'),('mean_word_len','long_word_ratio')]):
        sns.scatterplot(data=tr,x=x,y=y,hue='is_ai',alpha=.4,s=10,ax=ax,palette=['#0072B2','#D55E00']);ax.set_title('Training predictor relationship')
    for ax,c in zip(axes[1],['cliche_count','sent_len_std','digit_ratio']):
        d=tr[[c,'is_ai']].dropna().copy();d['bin']=pd.qcut(d[c],8,duplicates='drop');g=d.groupby('bin',observed=True).agg(x=(c,'median'),rate=('is_ai','mean'),n=('is_ai','size'))
        ax.plot(g.x,g.rate,'o-');ax.set_xlabel(c);ax.set_ylabel('Generated proportion');ax.set_ylim(0,1);ax.set_title('Target rate in training quantile bins')
    savefig('lab2_relationships')
    return a
