import json,joblib,numpy as np,pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold,cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler,FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier
from sklearn.metrics import *
from src.features import build_features
tr=pd.read_csv("data/train.csv"); te=pd.read_csv("data/test.csv"); y=tr.cancelled; yt=te.cancelled
freq=tr.restaurant_id.value_counts().to_dict(); X=build_features(tr,freq); cats=X.select_dtypes("object").columns.tolist(); nums=[c for c in X if c not in cats]
prep=ColumnTransformer([("n",Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler())]),nums),("c",Pipeline([("i",SimpleImputer(strategy="most_frequent")),("o",OneHotEncoder(handle_unknown="ignore"))]),cats)])
def pipe(model): return Pipeline([("features",FunctionTransformer(build_features,kw_args={"freq_counts":freq},validate=False)),("prep",prep),("model",model)])
models={"logistic":pipe(LogisticRegression(max_iter=1000,class_weight="balanced")),"forest":pipe(RandomForestClassifier(n_estimators=180,min_samples_leaf=5,class_weight="balanced",random_state=42,n_jobs=-1))}
cv=StratifiedKFold(5,shuffle=True,random_state=42); scores={}
for name,m in models.items():
 p=cross_val_predict(m,tr,y,cv=cv,method="predict_proba",n_jobs=-1)[:,1]
 scores[name]=average_precision_score(y,p)
best=max(scores,key=scores.get); model=models[best].fit(tr,y)
oof=cross_val_predict(models[best],tr,y,cv=cv,method="predict_proba",n_jobs=-1)[:,1]
costs=[]
for th in np.arange(.05,.951,.01):
 lab=oof>=th; tn,fp,fn,tp=confusion_matrix(y,lab,labels=[0,1]).ravel()
 costs.append((120*fn+15*fp)/len(y)*1000)
threshold=float(np.arange(.05,.951,.01)[int(np.argmin(costs))])
prob=model.predict_proba(te)[:,1]; lab=prob>=threshold
joblib.dump(model,"models/cancel_pipeline.joblib",compress=3)
json.dump({"threshold":threshold,"cost_inr_per_1000_oof":float(min(costs))},open("models/cancel_threshold.json","w"),indent=2)
cm=confusion_matrix(yt,lab,labels=[0,1]); ap=average_precision_score(yt,prob)
Path("reports/partB_cancel_risk.md").write_text(f"""# Part B Stage 2 — Cancellation risk
Positive class: cancelled=1. Train counts `{y.value_counts().to_dict()}`; test counts `{yt.value_counts().to_dict()}`. Never-cancelled accuracy={1-yt.mean():.4f}; no-skill PR-AUC={yt.mean():.4f}.
CV PR-AUC: `{scores}`. Chosen model `{best}` by mean CV PR-AUC. Cost-optimal training OOF threshold={threshold:.2f}; test PR-AUC={ap:.4f}, ROC-AUC={roc_auc_score(yt,prob):.4f}, precision={precision_score(yt,lab,zero_division=0):.4f}, recall={recall_score(yt,lab):.4f}, F1={f1_score(yt,lab):.4f}. Confusion matrix (TN,FP,FN,TP): `{cm.ravel().tolist()}`. Test cost INR/1000={(120*cm[1,0]+15*cm[0,1])/len(yt)*1000:.2f}.
Accuracy hides minority misses; ROC-AUC can look strong despite poor positive retrieval. PR-AUC focuses on positive-class precision and recall.
Saved `models/cancel_pipeline.joblib` and threshold JSON. `refund_issued` and `delivery_time_min` are post-outcome/unavailable at order time and excluded.
""")
print(f"Cancellation complete: model={best}; threshold={threshold:.2f}; PR_AUC={ap:.3f}; cost_per_1000={(120*cm[1,0]+15*cm[0,1])/len(yt)*1000:.2f}")
