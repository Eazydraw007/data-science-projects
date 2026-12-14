import sys, numpy as np, pandas as pd, lightgbm as lgb, re
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score
D=sys.argv[1]
tr=pd.read_csv(D+'/Train (1).csv'); te=pd.read_csv(D+'/Test.csv')
y=tr.pop('liquidity_stress_next_30d').values
df=pd.concat([tr,te],ignore_index=True)
cats=['gender','region','smartphone','segment','earning_pattern']
for c in cats: df[c]=df[c].astype('category')
# feature engineering
pat=re.compile(r'm(\d)_(.+)')
groups={}
for c in df.columns:
    m=pat.match(c)
    if m: groups.setdefault(m.group(2),{})[int(m.group(1))]=c
F={}
for g,mc in groups.items():
    if len(mc)<6: continue
    M=df[[mc[i] for i in range(1,7)]].values.astype(float)
    F[g+'_mean']=M.mean(1); F[g+'_std']=M.std(1)
    F[g+'_r1_6']=M[:,0]-M[:,1:].mean(1)
    F[g+'_r13_46']=M[:,:3].mean(1)-M[:,3:].mean(1)
    F[g+'_ratio1']=M[:,0]/(M[:,1:].mean(1)+1)
    F[g+'_slope']=np.polyfit(np.arange(6),M.T,1)[0]*-1  # positive = rising toward recent
    F[g+'_nz']=(M>0).sum(1)
df=pd.concat([df,pd.DataFrame(F)],axis=1)
# inflow / outflow balance per month
inflow=[g for g in groups if any(k in g for k in ['from','received','deposit','in_']) and g.endswith('total_value')]
outflow=[g for g in groups if any(k in g for k in ['paybill','merchant','withdraw','sent','to_','airtime','repay']) and g.endswith('total_value')]
print('inflow',inflow); print('outflow',outflow)
for i in range(1,7):
    df[f'm{i}_in']=df[[groups[g][i] for g in inflow]].sum(1) if inflow else 0
    df[f'm{i}_out']=df[[groups[g][i] for g in outflow]].sum(1)
    df[f'm{i}_net']=df[f'm{i}_in']-df[f'm{i}_out']
df['net_recent']=df[['m1_net','m2_net']].mean(1); df['net_old']=df[['m4_net','m5_net','m6_net']].mean(1)
df['bal_over_out']=df['m1_daily_avg_bal']/(df['m1_out']+1)
X=df.drop(columns=['ID']); Xtr=X.iloc[:len(tr)]; Xte=X.iloc[len(tr):]
print(Xtr.shape)
P=dict(objective='binary',learning_rate=0.02,num_leaves=31,min_child_samples=50,feature_fraction=0.3,bagging_fraction=0.8,bagging_freq=1,lambda_l2=5,verbose=-1,n_jobs=2)
oof=np.zeros(len(tr)); pt=np.zeros(len(te)); imp=pd.Series(0.,index=Xtr.columns)
for seed in [0,1]:
  for f,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(Xtr,y)):
    m=lgb.train({**P,'seed':seed},lgb.Dataset(Xtr.iloc[a],y[a]),5000,valid_sets=[lgb.Dataset(Xtr.iloc[b],y[b])],callbacks=[lgb.early_stopping(200,verbose=False)])
    oof[b]+=m.predict(Xtr.iloc[b])/2; pt+=m.predict(Xte)/10; imp+=m.feature_importance('gain')
    print(seed,f,m.best_iteration,roc_auc_score(y[b],m.predict(Xtr.iloc[b])),flush=True)
print('OOF logloss',log_loss(y,oof),'AUC',roc_auc_score(y,oof))
print(imp.sort_values(ascending=False).head(20))
np.save('fs_oof.npy',oof); np.save('fs_test.npy',pt)
pd.DataFrame({'ID':te.ID,'liquidity_stress_next_30d':pt}).to_csv('financial_stress_submission.csv',index=False)
