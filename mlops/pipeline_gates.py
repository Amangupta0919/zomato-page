import pandas as pd,joblib,numpy as np
def run_gates():
 tr=pd.read_csv("data/train.csv"); eta=joblib.load("models/eta_pipeline.joblib"); can=joblib.load("models/cancel_pipeline.joblib")
 te=pd.read_csv("data/test.csv"); p=eta.predict(te); q=can.predict_proba(te)[:,1]
 checks={"binary_target":set(tr.cancelled.unique())<={0,1},"eta_positive":bool((p>0).all()),"probability_finite":bool(np.isfinite(q).all()),"no_constant_raw_numeric":bool((tr.select_dtypes("number").nunique()>1).all())}
 for k,v in checks.items(): print(("PASS" if v else "FAIL"),k)
 return all(checks.values())
if __name__=="__main__": raise SystemExit(0 if run_gates() else 1)
