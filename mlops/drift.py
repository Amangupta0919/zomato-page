import numpy as np
from scipy.stats import ks_2samp
def psi(ref,cur,bins=10):
 ref=np.asarray(ref,dtype=float); cur=np.asarray(cur,dtype=float); ref=ref[np.isfinite(ref)]; cur=cur[np.isfinite(cur)]
 edges=np.unique(np.quantile(ref,np.linspace(0,1,bins+1)))
 if len(edges)<2:return 0.0,max(1,len(edges)-1)
 edges[0]-=1e-9; edges[-1]+=1e-9
 a=np.histogram(ref,edges)[0]/len(ref); b=np.histogram(cur,edges)[0]/len(cur)
 a=np.maximum(a,1e-4); b=np.maximum(b,1e-4); return float(np.sum((b-a)*np.log(b/a))),len(a)
