import argparse,json
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import TensorDataset,DataLoader
import robust
def main():
    p=argparse.ArgumentParser();p.add_argument('--data');p.add_argument('--synthetic',action='store_true');p.add_argument('--epochs',type=int,default=10);p.add_argument('--output',type=Path,default=Path('outputs/model.pt'));a=p.parse_args()
    if a.epochs<1:p.error('epochs must be positive')
    robust.device=torch.device('cpu');torch.set_num_threads(2);robust.seed_all(42);rng=np.random.default_rng(42)
    if a.synthetic:
        clean=np.repeat(np.arange(3),32);x=rng.normal(0,.1,(96,1,28,28)).astype('float32');x+=clean[:,None,None,None]*.4;y=clean.copy();flip=rng.random(96)<.3;y[flip]=rng.integers(0,3,flip.sum())
    elif a.data:
        with np.load(a.data,allow_pickle=False) as z:x,y=z['Xtr'],z['Str']
    else:p.error('Provide --data (Xtr,Str) or --synthetic')
    y=np.asarray(y).reshape(-1).astype(int)
    if len(x)<12 or len(x)!=len(y) or y.min()<0 or not np.isfinite(x).all():p.error('Invalid inputs')
    shape=robust.infer_image_shape(x);idx=rng.permutation(len(x));cut=int(len(x)*.8)
    data=robust.NumpyDataset(x,y,shape);train=DataLoader(torch.utils.data.Subset(data,idx[:cut]),batch_size=16,shuffle=True);val=DataLoader(torch.utils.data.Subset(data,idx[cut:]),batch_size=16)
    model=robust.SimpleCNN(shape[0],int(y.max())+1)
    robust.train_with_warmup_sce(model,train,val,epochs=a.epochs,warmup_epochs=min(1,a.epochs-1),device='cpu')
    a.output.parent.mkdir(parents=True,exist_ok=True);torch.save({'state_dict':model.state_dict(),'shape':shape,'num_classes':int(y.max())+1,'seed':42},a.output)
    print(json.dumps({'synthetic':a.synthetic,'epochs':a.epochs,'validation_samples':len(idx[cut:]),'seed':42,'note':'Smoke training only; not a reproduction of historical accuracy'}))
if __name__=='__main__':main()
