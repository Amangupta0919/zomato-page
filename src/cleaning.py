import numpy as np, pandas as pd
def clean_orders(df):
    log=[]
    def snap(step,x):
        cols=["distance_km","prep_time_min","rider_load","weather"]
        log.append({"step":step,"rows":len(x),"missing_cells":int(x[cols].isna().sum().sum())})
    x=df.copy(); snap("raw",x)
    x=x.drop_duplicates().copy(); snap("deduplicate",x)
    for c in x.select_dtypes("object").columns: x[c]=x[c].str.strip()
    x["city"]=x["city"].str.title().replace({"Bangalore":"Bengaluru"})
    x["weather"]=x["weather"].replace("NA",np.nan)
    snap("standardise strings",x)
    x["order_value_inr"]=pd.to_numeric(x["order_value_inr"].astype(str).str.replace(r"[^0-9.-]","",regex=True),errors="coerce")
    a=pd.to_datetime(x["order_ts"],format="%Y-%m-%d %H:%M",errors="coerce")
    b=pd.to_datetime(x["order_ts"],format="%d/%m/%Y %H:%M",errors="coerce")
    x["order_ts"]=a.fillna(b)
    snap("correct types",x)
    x=x[(x["items"]>=1)&(x.distance_km.isna()|(x.distance_km>=0))].copy()
    snap("remove impossible values",x)
    assert not x.duplicated().any()
    assert set(x.city.unique())=={"Bengaluru","Mumbai","Delhi","Hyderabad","Pune"}
    assert (x["items"]>=1).all() and (x.distance_km.dropna()>0).all()
    assert x.order_ts.notna().all()
    assert x.order_ts.between(pd.Timestamp("2026-01-01"),pd.Timestamp("2026-04-30 23:59")).all()
    assert pd.api.types.is_numeric_dtype(x.order_value_inr)
    return x,log
def flag_outliers(train,test):
    q1,q3=train.order_value_inr.quantile([.25,.75]); i=q3-q1
    lo,hi=q1-1.5*i,q3+1.5*i
    a,b=train.copy(),test.copy()
    for z in (a,b): z["is_value_outlier"]=((z.order_value_inr<lo)|(z.order_value_inr>hi)).astype(int)
    return a,b,(lo,hi)
def impute_train_test(train,test):
    a,b=train.copy(),test.copy()
    for c in ["distance_km","prep_time_min","rider_load","order_value_inr"]:
        v=a[c].median(); a[c]=a[c].fillna(v); b[c]=b[c].fillna(v)
    v=a.weather.mode().iloc[0]; a["weather"]=a.weather.fillna(v); b["weather"]=b.weather.fillna(v)
    return a,b
