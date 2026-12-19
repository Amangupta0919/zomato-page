import hashlib,json,joblib,numpy as np,pandas as pd
from sklearn.model_selection import train_test_split,GridSearchCV,KFold,cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler,FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor,HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from src.features import build_features
from pathlib import Path
train=pd.read_csv("data/train.csv"); test=pd.read_csv("data/test.csv")
freq=train.restaurant_id.value_counts().to_dict()
def transform(df): return build_features(df,freq)
X=transform(train); Xt=transform(test); y=train.delivery_time_min; yt=test.delivery_time_min
cats=X.select_dtypes(include="object").columns.tolist(); nums=[c for c in X if c not in cats]
prep=ColumnTransformer([("n",Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler())]),nums),("c",Pipeline([("i",SimpleImputer(strategy="most_frequent")),("o",OneHotEncoder(drop="first",handle_unknown="ignore"))]),cats)])
base=Pipeline([("features",FunctionTransformer(build_features,kw_args={"freq_counts":freq},validate=False)),("prep",prep),("model",Ridge())])
trX,vaX,trY,vaY=train_test_split(train,y,test_size=.2,random_state=42)
cv=KFold(5,shuffle=True,random_state=42)
gs=GridSearchCV(base,{"model__alpha":[.01,.1,1,10,100]},scoring="neg_root_mean_squared_error",cv=cv,n_jobs=-1)
gs.fit(trX,trY); chosen=gs.best_estimator_
pred=chosen.predict(test); baseline=np.full(len(test),y.mean())
rmse=float(mean_squared_error(yt,pred)**.5); br=float(mean_squared_error(yt,baseline)**.5)
joblib.dump(chosen,"models/eta_pipeline.joblib",compress=3)
h=hashlib.sha256(open("models/eta_pipeline.joblib","rb").read()).hexdigest()
log=pd.DataFrame([{"run_id":"RIDGE_GRID","model":"Ridge","data_version":hashlib.sha256(open("data/train.csv","rb").read()).hexdigest(),"params_json":json.dumps(gs.best_params_),"cv_rmse_mean":-gs.best_score_,"cv_rmse_std":np.nan,"val_rmse":mean_squared_error(vaY,chosen.predict(vaX))**.5,"test_rmse":"","test_mae":"","test_r2":"","notes":"test used only for final reporting"},{"run_id":"FINAL","model":"Ridge","data_version":hashlib.sha256(open("data/train.csv","rb").read()).hexdigest(),"params_json":json.dumps(gs.best_params_),"cv_rmse_mean":-gs.best_score_,"cv_rmse_std":np.nan,"val_rmse":mean_squared_error(vaY,chosen.predict(vaX))**.5,"test_rmse":rmse,"test_mae":mean_absolute_error(yt,pred),"test_r2":r2_score(yt,pred),"notes":"final held-out evaluation"}])
log.to_csv("experiments/experiment_log.csv",index=False)
Path("reports/partB_eta_model.md").write_text(f"""# Part B Stage 1 — ETA regression
Target `delivery_time_min`; baseline is the training mean. Test baseline RMSE={br:.3f} minutes; chosen Ridge RMSE={rmse:.3f}; reduction={(br-rmse)/br:.1%}; 30% target {'met' if rmse<=.7*br else 'not met'}.
Chosen parameters: `{gs.best_params_}`. Test MAE={mean_absolute_error(yt,pred):.3f}; R2={r2_score(yt,pred):.4f}. Residual mean={np.mean(yt-pred):.3f}; SD={np.std(yt-pred):.3f}.
Features exclude order_id, customer_id, order_ts raw, target, cancelled and refund_issued. `prep_time_min` and `rider_load` are retained as order-time operational signals in this synthetic setup. Frequency counts are computed from training orders only.
Saved `models/eta_pipeline.joblib` ({Path('models/eta_pipeline.joblib').stat().st_size} bytes), SHA-256 `{h}`. Never load a model from an untrusted source.
""")
print(f"ETA complete: baseline_RMSE={br:.3f}; model_RMSE={rmse:.3f}; R2={r2_score(yt,pred):.3f}")
OneHotEncoder(handle_unknown="ignore")