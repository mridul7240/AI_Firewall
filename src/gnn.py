from dataclasses import dataclass
from typing import Optional
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from features import NUMERICAL_FEATURES
@dataclass
class GraphBatch:
    x: torch.Tensor
    edge_index: torch.Tensor
    y: Optional[torch.Tensor] = None

def build_graph(data: pd.DataFrame, scaler: Optional[StandardScaler] = None, fit_scaler: bool = False, max_nodes: int = 12000, neighbors_per_bucket: int = 4):
    frame=data.reset_index(drop=True)
    if len(frame)>max_nodes: frame=frame.iloc[np.linspace(0,len(frame)-1,max_nodes,dtype=int)].reset_index(drop=True)
    numeric=frame.reindex(columns=NUMERICAL_FEATURES).apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy(dtype=np.float32)
    if scaler is None: scaler=StandardScaler(); fit_scaler=True
    if not fit_scaler and not hasattr(scaler,"category_columns_"): raise ValueError("The scaler was not fitted by build_graph; categorical feature layout is missing")
    values=scaler.fit_transform(numeric) if fit_scaler else scaler.transform(numeric)
    proto=frame.get("proto",pd.Series("unknown",index=frame.index)).fillna("unknown").astype(str)
    state=frame.get("state",pd.Series("unknown",index=frame.index)).fillna("unknown").astype(str)
    categories=pd.DataFrame({"proto":proto,"state":state})
    if hasattr(scaler,"category_columns_"):
        cat=pd.get_dummies(categories,columns=["proto","state"],dtype=np.float32).reindex(columns=scaler.category_columns_,fill_value=0)
    else:
        cat=pd.get_dummies(categories,columns=["proto","state"],dtype=np.float32)
        scaler.category_columns_=cat.columns.tolist()
    x=np.concatenate([values.astype(np.float32),cat.to_numpy(dtype=np.float32)],axis=1)
    src=[]; dst=[]
    for _,group in frame.groupby([proto,state],sort=False).groups.items():
        ids=np.asarray(list(group),dtype=np.int64)
        for shift in range(1,neighbors_per_bucket+1):
            if len(ids)>shift:
                a,b=ids[:-shift],ids[shift:]; src.extend(a.tolist()+b.tolist()); dst.extend(b.tolist()+a.tolist())
    if not src: src=list(range(len(frame))); dst=list(range(len(frame)))
    edge_index=torch.tensor([src,dst],dtype=torch.long)
    labels=torch.tensor(pd.to_numeric(frame["label"],errors="coerce").fillna(0).to_numpy(),dtype=torch.long) if "label" in frame else None
    return GraphBatch(torch.from_numpy(x),edge_index,labels),scaler
class GraphConv(nn.Module):
    def __init__(self,inputs,outputs):
        super().__init__(); self.linear=nn.Linear(inputs,outputs)
    def forward(self,x,edge_index):
        src,dst=edge_index; agg=torch.zeros_like(x); degree=torch.zeros((x.shape[0],1),dtype=x.dtype,device=x.device)
        agg.index_add_(0,dst,x[src]); degree.index_add_(0,dst,torch.ones((dst.numel(),1),dtype=x.dtype,device=x.device))
        return self.linear(x+agg/degree.clamp_min(1.0))
class TrafficGNN(nn.Module):
    def __init__(self,input_dim,output_dim,hidden_dim=32):
        super().__init__(); self.input_dim=input_dim; self.output_dim=output_dim; self.conv1=GraphConv(input_dim,hidden_dim); self.conv2=GraphConv(hidden_dim,hidden_dim); self.drop=nn.Dropout(.2); self.output=nn.Linear(hidden_dim,output_dim)
    def forward(self,x,edge_index):
        x=torch.relu(self.conv1(x,edge_index)); x=self.drop(x); return self.output(torch.relu(self.conv2(x,edge_index)))
def train_gnn(training_data: pd.DataFrame,epochs: int=12,max_nodes: int=12000,task: str="binary"):
    frame=training_data.reset_index(drop=True)
    if len(frame)>max_nodes: frame=frame.iloc[np.linspace(0,len(frame)-1,max_nodes,dtype=int)].reset_index(drop=True)
    if task not in {"binary","attack_cat"}: raise ValueError("task must be binary or attack_cat")
    if task=="binary" and frame["label"].nunique()!=2: raise ValueError("binary training split must contain both labels")
    graph,scaler=build_graph(frame,fit_scaler=True,max_nodes=max_nodes)
    if task=="attack_cat":
        encoder=LabelEncoder(); y=torch.tensor(encoder.fit_transform(frame["attack_cat"].fillna("Unknown").astype(str)),dtype=torch.long)
    else:
        encoder=None; y=torch.tensor(pd.to_numeric(frame["label"],errors="raise").to_numpy(),dtype=torch.long)
    model=TrafficGNN(graph.x.shape[1],int(y.max())+1); optimizer=torch.optim.Adam(model.parameters(),lr=.003,weight_decay=1e-4)
    class_ids=np.unique(y.numpy())
    weights=compute_class_weight(class_weight="balanced",classes=class_ids,y=y.numpy())
    loss_fn=nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32))
    model.train()
    for _ in range(max(1,epochs)):
        optimizer.zero_grad(); loss=loss_fn(model(graph.x,graph.edge_index),y); loss.backward(); optimizer.step()
    model.eval()
    return model,scaler,{"encoder":encoder,"task":task,"classes":encoder.classes_.tolist() if encoder else ["Normal","Attack"],"input_dim":graph.x.shape[1]}
def predict_gnn(model: TrafficGNN,data: pd.DataFrame,scaler: StandardScaler,max_nodes: int=12000):
    graph,_=build_graph(data,scaler=scaler,max_nodes=max_nodes); model.eval()
    with torch.no_grad(): probs=torch.softmax(model(graph.x,graph.edge_index),dim=1).cpu().numpy()
    indices=np.linspace(0,len(data)-1,len(graph.x),dtype=int) if len(data)>len(graph.x) else np.arange(len(graph.x))
    return indices,probs
def binary_metrics(y_true,y_pred):
    cm=confusion_matrix(y_true,y_pred,labels=[0,1]); tn,fp,fn,tp=cm.ravel()
    return {"accuracy":accuracy_score(y_true,y_pred),"precision":precision_score(y_true,y_pred,zero_division=0),"recall":recall_score(y_true,y_pred,zero_division=0),"f1":f1_score(y_true,y_pred,zero_division=0),"fpr":fp/(fp+tn) if fp+tn else 0.0,"fnr":fn/(fn+tp) if fn+tp else 0.0,"confusion":cm}
