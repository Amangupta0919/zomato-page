from collections import deque
import time
class Monitor:
 def __init__(self): self.total=0; self.errors=0; self.flags=deque(maxlen=100); self.latencies=deque(maxlen=1000)
 def record(self,latency,flag=False,error=False):
  self.total+=1; self.errors+=int(error); self.flags.append(int(flag)); self.latencies.append(float(latency))
 def metrics(self):
  import numpy as np
  return {"total":self.total,"errors":self.errors,"flag_share_last_100":sum(self.flags)/len(self.flags) if self.flags else 0,
   "p50":float(np.percentile(self.latencies,50)) if self.latencies else 0,"p95":float(np.percentile(self.latencies,95)) if self.latencies else 0,"p99":float(np.percentile(self.latencies,99)) if self.latencies else 0}
monitor=Monitor()
