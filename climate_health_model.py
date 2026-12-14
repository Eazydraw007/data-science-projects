import sys, numpy as np, pandas as pd, lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import log_loss, roc_auc_score
D=sys.argv[1]
tr=pd.read_csv(D+'/Train (1).csv'); te=pd.read_csv(D+'/Test.csv')
y=tr.pop('is_climate_sensitive').values
df=pd.concat([tr,te],ignore_index=True)
d=pd.to_datetime(df.deathdate)
df['year']=d.dt.year; df['month']=d.dt.month; df['doy']=d.dt.dayofyear
df['msin']=np.sin(2*np.pi*df.doy/365); df['mcos']=np.cos(2*np.pi*df.doy/365)
df['trange']=df.max_temperature-df.min_temperature
df['under5']=(df.age<5).astype(int); df['over65']=(df.age>=65).astype(int)
df['district']=df.location.str.split(',').str[-2].str.strip()
df['rain_flag']=(df.precipitation>1).astype(int)
cats=['zone','gender','location','district']
for c in cats: df[c]=df[c].astype('category')
X=df.drop(columns=['ID','deathdate']); Xtr=X.iloc[:len(tr)]; Xte=X.iloc[len(tr):]
print(pd.Series(y).groupby(pd.cut(tr.age,[-1,1,5,15,45,65,120])).agg(['mean','size']))
def run(split,name):
    o1=np.zeros(len(tr)); o2=np.zeros(len(tr)); p1=np.zeros(len(te)); p2=np.zeros(len(te)); n=0
    for a,b in split:
        n+=1
        m=lgb.LGBMClassifier(n_estimators=400,learning_rate=0.02,num_leaves=15,min_child_samples=30,colsample_bytree=0.7,subsample=0.8,subsample_freq=1,reg_lambda=5,verbose=-1,n_jobs=2)
        m.fit(Xtr.iloc[a],y[a]); o1[b]=m.predict_proba(Xtr.iloc[b])[:,1]; p1+=m.predict_proba(Xte)[:,1]
        c=CatBoostClassifier(iterations=800,learning_rate=0.03,depth=5,verbose=0,cat_features=cats,thread_count=2)
        Xa=Xtr.copy(); 
        for k in cats: Xa[k]=Xa[k].astype(str)
        Xt=Xte.copy()
        for k in cats: Xt[k]=Xt[k].astype(str)
        c.fit(Xa.iloc[a],y[a]); o2[b]=c.predict_proba(Xa.iloc[b])[:,1]; p2+=c.predict_proba(Xt)[:,1]
    for nm,o in [('lgb',o1),('cat',o2),('blend',(o1+o2)/2)]:
        print(name,nm,'LL %.4f AUC %.4f'%(log_loss(y,o),roc_auc_score(y,o)))
    return (o1+o2)/2,(p1+p2)/(2*n)
oof,pt=run(StratifiedKFold(5,shuffle=True,random_state=0).split(Xtr,y),'random')
run(GroupKFold(5).split(Xtr,y,tr.location),'by-location')
print('baseline LL',log_loss(y,np.full(len(y),y.mean())))
pd.DataFrame({'ID':te.ID,'is_climate_sensitive':pt}).to_csv('climate_health_submission.csv',index=False)
