"""Reproduce the finite-pool experiment from Appendix A."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from metrics import eligible_mask, disagreement

folder = Path(__file__).resolve().parent
root = folder.parent
records = pd.read_csv(folder / 'titanic.csv')
features = records[['age','fare','sibsp','parch']].copy()
features['female'] = records.sex.eq('female').astype(int)
for level in [2,3]:
    features[f'class_{level}'] = records.pclass.eq(level).astype(int)
y = records.survived.to_numpy()
rows, passengers = [], []
for seed in range(10):
    train, hold = train_test_split(np.arange(len(y)), test_size=.4, stratify=y, random_state=seed)
    val, test = train_test_split(hold, test_size=.5, stratify=y[hold], random_state=seed)
    filled = features.fillna(features.iloc[train].median())
    x = StandardScaler().fit(filled.iloc[train]).transform(filled)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(train))
    draws = [np.arange(len(train))] + [rng.choice(len(train),len(train),replace=True) for _ in range(19)]
    for q in [0,.05,.1,.2,.3]:
        noisy = y[train].copy()
        noisy[order[:round(q*len(train))]] ^= 1
        val_preds, test_preds = [], []
        for draw in draws:
            for c in [.01,.1,1,10]:
                model = LogisticRegression(C=c,max_iter=1000).fit(x[train][draw],noisy[draw])
                val_preds.append(model.predict(x[val]))
                test_preds.append(model.predict(x[test]))
        err = (np.array(val_preds)!=y[val]).sum(axis=1)
        preds = np.array(test_preds)
        ref = err.argmin()
        for eps in [.01,.02,.03,.05]:
            keep = eligible_mask(err, len(val), eps)
            ambiguity, discrepancy = disagreement(preds, ref, keep)
            rows.append([seed,q,eps,keep.sum(),ambiguity,discrepancy,np.mean(preds[ref]==y[test]),err[ref]])
            if eps==.02 and seed==0:
                for ix, baseline, votes in zip(test,preds[ref],preds[keep].sum(0)):
                    passengers.append([ix+1,q,y[ix],baseline,votes,keep.sum()])
summary = pd.DataFrame(rows,columns=['seed','noise','epsilon','kept','ambiguity','discrepancy','accuracy','val_errors'])
summary.to_csv(folder/'results.csv',index=False)
examples = pd.DataFrame(passengers,columns=['row','noise','survived','reference','yes_votes','kept'])
examples.to_csv(folder/'split0_votes.csv',index=False)
figures = root/'figures'
figures.mkdir(exist_ok=True)
def save(fig,name):
    fig.tight_layout()
    for ext in ['png','pdf']:
        fig.savefig(figures/f'{name}.{ext}',dpi=160)
    plt.close(fig)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def plot(name,x,ys,xlabel,ylabel):
    fig,ax=plt.subplots(figsize=(5.8,2.8))
    for (label,values),color,marker in zip(ys,['#135f73','#a34726'],['o','s']):
        ax.plot(x,values,label=label,marker=marker,color=color)
    ax.set(xlabel=xlabel,ylabel=ylabel,xticks=x)
    ax.grid(axis='y',alpha=.18); ax.legend(frameon=False)
    save(fig,name)
main=summary.query('epsilon==.02')
by_noise=main.groupby('noise').mean()
plot('noise',by_noise.index*100,[('Ambiguity',100*by_noise.ambiguity),('Discrepancy',100*by_noise.discrepancy)],'Training labels flipped (%)','Test passengers (%)')
paired=main.pivot(index='seed',columns='noise',values='ambiguity')
change=100*(paired[.3]-paired[0])
fig,ax=plt.subplots(figsize=(5.8,2.8))
ax.bar(change.index,change,color=['#135f73' if v>0 else '#a34726' for v in change])
ax.axhline(0,color='black',lw=.75)
ax.set(xticks=range(10),xlabel='Split',ylabel='Change in ambiguity (pp)')
save(fig,'paired')
by_eps=summary.groupby(['noise','epsilon']).ambiguity.mean().unstack(0)*100
plot('tolerance',by_eps.index*100,[('Original labels',by_eps[0]),('30% flipped',by_eps[.3])],'Validation tolerance (percentage points)','Ambiguous test passengers (%)')
original=set(examples.query('noise==0 and yes_votes>0 and yes_votes<kept').row)
transitions=[]
for rate,group in examples.groupby('noise'):
    current=set(group.loc[(group.yes_votes>0)&(group.yes_votes<group.kept),'row'])
    transitions.append([rate,len(current&original),len(current-original),len(original-current)])
transitions=pd.DataFrame(transitions,columns=['rate','still_disputed','newly_disputed','no_longer_disputed'])
transitions.to_csv(folder/'split0_transitions.csv',index=False)
fig,ax=plt.subplots(figsize=(6.4,2.7))
bar_x=np.arange(len(transitions))
for offset,field,label,color in [(-.25,'still_disputed','Still disputed','#135f73'),(0,'newly_disputed','Newly disputed','#a34726'),(.25,'no_longer_disputed','No longer disputed','#6c7480')]:
    ax.bar(bar_x+offset,transitions[field],width=.24,label=label,color=color)
ax.set(xticks=bar_x,xticklabels=['0','5','10','20','30'],xlabel='Training labels flipped (%)',ylabel='Passengers in split 0')
ax.legend(frameon=False,fontsize=8)
save(fig,'turnover')
print(by_noise.to_string(),by_eps.to_string(),sep='\n')
print(examples.query('row==514').to_string(index=False))
