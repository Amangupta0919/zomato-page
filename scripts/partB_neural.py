from pathlib import Path
import pandas as pd, numpy as np
try:
 import torch
 from torch import nn
 from sklearn.model_selection import train_test_split
 from sklearn.metrics import average_precision_score
 import joblib
 tr=pd.read_csv("data/train.csv"); y=tr.cancelled.to_numpy()
 pipe=joblib.load("models/cancel_pipeline.joblib")
 # use the fitted pipeline's preprocessing representation
 feat=pipe.named_steps["features"].transform(tr); X=pipe.named_steps["prep"].transform(feat)
 X=X.toarray() if hasattr(X,"toarray") else np.asarray(X)
 Xtr,Xv,ytr,yv=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
 torch.manual_seed(42); device="cpu"
 class Net(nn.Module):
  def __init__(self,n):
   super().__init__(); self.net=nn.Sequential(nn.Linear(n,64),nn.BatchNorm1d(64),nn.ReLU(),nn.Linear(64,32),nn.BatchNorm1d(32),nn.ReLU(),nn.Linear(32,1))
   for m in self.modules():
    if isinstance(m,nn.Linear): nn.init.kaiming_normal_(m.weight); nn.init.zeros_(m.bias)
  def forward(self,x): return self.net(x).squeeze(1)
 model=Net(X.shape[1]); pos_weight=torch.tensor([(ytr==0).sum()/max((ytr==1).sum(),1)],dtype=torch.float32)
 opt=torch.optim.Adam(model.parameters(),lr=.001); lossfn=nn.BCEWithLogitsLoss(pos_weight=pos_weight)
 xt=torch.tensor(Xtr,dtype=torch.float32); yt=torch.tensor(ytr,dtype=torch.float32); xv=torch.tensor(Xv,dtype=torch.float32)
 best=-1; patience=0; history=[]
 for epoch in range(1,61):
  model.train()
  for ix in torch.randperm(len(xt)).split(256):
   opt.zero_grad(); logits=model(xt[ix]); loss=lossfn(logits,yt[ix]); loss.backward(); opt.step()
  model.eval()
  with torch.no_grad(): vl=model(xv).numpy()
  score=average_precision_score(yv,1/(1+np.exp(-vl))); history.append((epoch,float(loss),score,opt.param_groups[0]["lr"]))
  if score>best: best=score; patience=0; torch.save(model.state_dict(),"models/cancel_mlp.pt")
  else: patience+=1
  if patience>=8: break
 model.load_state_dict(torch.load("models/cancel_mlp.pt",map_location="cpu",weights_only=True))
 Path("reports/partB_neural_challenger.md").write_text("# Neural challenger\\n\\nEpoch, loss, validation PR-AUC, learning rate:\\n\\n"+"\\n".join(map(str,history))+f"\\n\\nBest validation PR-AUC={best:.4f}; parameters={sum(p.numel() for p in model.parameters())}.")
 print(f"Neural challenger complete: epochs={len(history)}; best_val_PR_AUC={best:.3f}")
except ImportError as e:
 Path("reports/partB_neural_challenger.md").write_text(f"# Neural challenger\\n\\nPyTorch unavailable: {e}. Install requirements and rerun.")
 print("Neural challenger skipped: install PyTorch CPU from requirements.txt")
