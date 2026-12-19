import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score,recall_score,f1_score,mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path
c=pd.read_csv("data/customers.csv"); cols=["monthly_orders","avg_order_value_inr","promo_share","late_night_share"]
z=StandardScaler().fit_transform(c[cols]); rows=[]
for k in range(2,8):
 km=KMeans(n_clusters=k,n_init=10,random_state=42).fit(z); rows.append((k,km.inertia_,np.nan))
k=3; km=KMeans(n_clusters=k,n_init=10,random_state=42).fit(z); c["segment"]=km.labels_
pca=PCA().fit(z)
o=pd.read_csv("data/train.csv"); te=pd.read_csv("data/test.csv"); orders=pd.concat([o,te])
truth=set(pd.read_csv("data/anomaly_truth.csv").order_id)
features=["items","order_value_inr","distance_km","prep_time_min","rider_load"]; X=orders[features].fillna(orders[features].median())
def metrics(pred):
 y=np.array([int(i in truth) for i in orders.order_id]); return (int(pred.sum()),int((pred&y.astype(bool)).sum()),precision_score(y,pred,zero_division=0),recall_score(y,pred,zero_division=0),f1_score(y,pred,zero_division=0))
zsc=(np.abs((orders.order_value_inr-orders.order_value_inr.mean())/orders.order_value_inr.std())>3).to_numpy()
q1,q3=orders.order_value_inr.quantile([.25,.75]); iqr=((orders.order_value_inr<q1-1.5*(q3-q1))|(orders.order_value_inr>q3+1.5*(q3-q1))).to_numpy()
iso=IsolationForest(contamination=.01,random_state=42).fit_predict(X)==-1
an=[("zscore",metrics(zsc)),("IQR",metrics(iqr)),("isolation_forest",metrics(iso))]
ints=pd.read_csv("data/interactions.csv"); a,b=train_test_split(ints,test_size=.2,random_state=42)
def matrix(data):
 return data.pivot_table(index="user_id",columns="restaurant_id",values="rating")
M=matrix(a); means=M.mean(axis=1); centered=M.sub(means,axis=0).fillna(0); sim=pd.DataFrame(cosine_similarity(centered.T),index=centered.columns,columns=centered.columns)
globalmean=a.rating.mean()
def predict(u,i):
 if u not in M.index:return globalmean
 rated=M.loc[u].dropna(); neigh=[(j,sim.loc[i,j]) for j in rated.index if i in sim.index and j in sim.columns and sim.loc[i,j]>0]
 neigh=sorted(neigh,key=lambda t:(-t[1],t[0]))[:10]
 if not neigh:return means[u]
 return means[u]+sum(s*(M.loc[u,j]-means[u]) for j,s in neigh)/sum(abs(s) for _,s in neigh)
pred=np.array([predict(u,i) for u,i in zip(b.user_id,b.restaurant_id)])
base=np.full(len(b),globalmean)
Path("reports/partC_customer_intelligence.md").write_text(f"""# Part C — Customer intelligence
K-means WCSS table: `{rows}`. Selected K=3 as a practical balance for the three latent behavioural patterns. Segment profiles:\\n\\n{c.groupby('segment')[cols].mean().to_markdown()}\\n\\nPCA explained variance `{pca.explained_variance_ratio_.tolist()}`.
Anomaly metrics (flagged, TP, precision, recall, F1): `{an}`.
Interactions sparsity={1-len(ints)/(3000*80):.4f}; global mean RMSE={mean_squared_error(b.rating,base)**.5:.4f}; item-based RMSE={mean_squared_error(b.rating,pred)**.5:.4f}.
""")
print(f"Part C complete: segments=3; interaction_RMSE={mean_squared_error(b.rating,pred)**.5}")
