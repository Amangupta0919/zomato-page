import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
def build_features(df,freq_counts):
    x=df.copy()
    if "order_ts" in x: x["order_ts"]=pd.to_datetime(x["order_ts"])
    rest=pd.read_csv("data/restaurants.csv")
    x=x.merge(rest[["restaurant_id","cuisine","rating","avg_prep_min","price_tier"]],on="restaurant_id",how="left")
    x["hour"]=x.order_ts.dt.hour
    x["peak_hour"]=x.hour.between(19,21).astype(int)
    x["hour_sin"]=np.sin(2*np.pi*x.hour/24); x["hour_cos"]=np.cos(2*np.pi*x.hour/24)
    x["restaurant_frequency"]=x.restaurant_id.map(freq_counts).fillna(0)
    x["distance_rain"]=x.distance_km*x.weather.isin(["rain","heavy_rain"]).astype(int)
    x["distance_band"]=pd.cut(x.distance_km,[-np.inf,3,7,np.inf],labels=["short","medium","long"]).astype(str)
    drop=["order_id","customer_id","order_ts","delivery_time_min","cancelled","refund_issued","is_value_outlier"]
    return x.drop(columns=[c for c in drop if c in x],errors="ignore")
def make_preprocessor(X,drop_first=True):
    cats=X.select_dtypes(include=["object","category"]).columns.tolist()
    nums=[c for c in X.columns if c not in cats]
    return ColumnTransformer([("num",Pipeline([("imp",SimpleImputer(strategy="median")),("scale",StandardScaler())]),nums),
      ("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent")),("ohe",OneHotEncoder(drop="first" if drop_first else None,handle_unknown="ignore"))]),cats)])
def make_pipeline(model,freq_counts,drop_first=True):
    from sklearn.pipeline import Pipeline
    return Pipeline([("features",FunctionTransformer(build_features,kw_args={"freq_counts":freq_counts},validate=False)),
      ("prep",make_preprocessor(build_features_dummy(),drop_first)),("model",model)])
def build_features_dummy():
    import pandas as pd
    # Schema is supplied by caller in the training script; placeholder not used.
    return pd.DataFrame()
