"""Fraud detection - Elliot Cassem
Synthetic imbalanced transaction data generated in code (seeded, ~2% fraud).
Models: Logistic Regression vs Random Forest (class_weight balanced).
Precision/recall matter more than accuracy here.
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, json
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, RocCurveDisplay
rng=np.random.default_rng(99); n=20000
amount=np.exp(rng.normal(3.5,1.0,n)); hour=rng.integers(0,24,n)
merchant_risk=rng.beta(2,5,n); distance=rng.exponential(20,n); tx_1h=rng.poisson(1,n)
logit=-8.5+0.6*np.log(amount)+2.5*merchant_risk+0.02*distance+0.6*tx_1h+((hour<5)*1.0)
p=1/(1+np.exp(-logit)); fraud=(rng.random(n)<p).astype(int)
df=pd.DataFrame({"amount":amount,"hour":hour,"merchant_risk":merchant_risk,"distance_from_home_mi":distance,"transactions_last_hour":tx_1h,"fraud":fraud})
df.to_csv("data.csv",index=False); print("fraud rate",fraud.mean())
X,y=df.drop(columns="fraud"),df["fraud"]
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
results={}
for name,model in [("logistic_regression",make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight="balanced"))),
                   ("random_forest",RandomForestClassifier(n_estimators=300,random_state=42,n_jobs=-1,class_weight="balanced"))]:
    model.fit(Xtr,ytr); pred=model.predict(Xte); prob=model.predict_proba(Xte)[:,1]
    results[name]={"accuracy":round(float(accuracy_score(yte,pred)),4),"precision":round(float(precision_score(yte,pred,zero_division=0)),4),
                   "recall":round(float(recall_score(yte,pred)),4),"f1":round(float(f1_score(yte,pred)),4),"roc_auc":round(float(roc_auc_score(yte,prob)),4)}
    print(name,results[name]); print(classification_report(yte,pred))
best=RandomForestClassifier(n_estimators=300,random_state=42,n_jobs=-1,class_weight="balanced").fit(Xtr,ytr)
fig,ax=plt.subplots(1,2,figsize=(10,4))
RocCurveDisplay.from_estimator(best,Xte,yte,ax=ax[0]); ax[0].set_title("ROC Curve (Random Forest)")
pd.Series(best.feature_importances_,index=X.columns).sort_values().plot.barh(ax=ax[1]); ax[1].set_title("Feature Importance")
plt.tight_layout(); plt.savefig("charts.png",dpi=150)
json.dump(results,open("metrics.json","w"),indent=2); print(results)
