from __future__ import annotations
import os, random, math, time, copy
from pathlib import Path
from dataclasses import dataclass
from typing import Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset, random_split
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

def infer_image_shape(X: np.ndarray) -> Tuple[int,int,int]:
    X = np.asarray(X)
    if X.ndim == 4:
        # If channel-last with 1 or 3 channels, return (C, H, W)
        if X.shape[3] in (1,3): 
            return (X.shape[3], X.shape[1], X.shape[2])
        # Otherwise assume channel-first already
        return (X.shape[1], X.shape[2], X.shape[3])
    if X.ndim == 2:
        L = X.shape[1]
        # Prefer square RGB for 3*s*s, then square grayscale.
        for channels in (3, 1):
            side = math.isqrt(L // channels)
            if channels * side * side == L:
                return (channels, side, side)
    if X.ndim == 3:
        return (1, X.shape[1], X.shape[2])
    raise ValueError('Cannot infer square image dimensions; provide explicit shape')

def to_tensor_X(X: np.ndarray, shape: Tuple[int,int,int]) -> torch.Tensor:
    X = np.asarray(X) 
    C,H,W = shape
    # If channel-last, convert to channel-first
    if X.ndim == 4 and X.shape[1]!=C: 
        X = np.transpose(X,(0,3,1,2))
    # If flattened, reshape to (N, C, H, W)
    if X.ndim == 2: 
        X = X.reshape(-1,C,H,W)
    elif X.ndim == 3:
        X = X[:, None, :, :]
    x = torch.from_numpy(X).float()
    # If raw pixel range (0–255), normalize to [0,1]
    if x.max()>1.5: 
        x = x/255.0
    return x

class NumpyDataset(Dataset):
    def __init__(self, X, y, shape=None):
        y = np.asarray(y).astype(np.int64)
        self.shape = infer_image_shape(X) if shape is None else shape
        self.x = to_tensor_X(X, self.shape)
        self.y = torch.from_numpy(y).long()
    def __len__(self): 
        return len(self.y)
    def __getitem__(self,i): 
        return self.x[i], self.y[i]

def seed_all(seed=0):
    random.seed(seed) 
    np.random.seed(seed) 
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) 
    os.environ["PYTHONHASHSEED"]=str(seed)

class SimpleCNN(nn.Module):
    def __init__(self, in_ch, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1)
        )
        self.fc = nn.Linear(128, num_classes)
    def forward(self,x): 
        return self.fc(self.net(x).flatten(1))

def train_classifier(model, dtr, dval, epochs=60, lr=1e-3, wd=5e-4, patience=10):
    model = model.to(device) 
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best, best_loss, stall = None, 1e9, 0
    for _ in range(epochs):
        # Train one epoch
        model.train()
        for xb,yb in dtr:
            xb,yb = xb.to(device), yb.to(device)
            opt.zero_grad() 
            F.cross_entropy(model(xb), yb).backward() 
            opt.step()
        # Validate
        model.eval(); tot=n=0
        with torch.no_grad():
            for xb,yb in dval:
                xb,yb = xb.to(device), yb.to(device)
                tot += F.cross_entropy(model(xb), yb).item()*len(yb); n += len(yb)
        val_loss = tot/max(n,1)
        # Early stopping on validation loss
        if val_loss < best_loss-1e-4: 
            best, best_loss, stall = {k:v.cpu().clone() for k,v in model.state_dict().items()}, val_loss, 0
        else: 
            stall += 1
        if stall>=patience: 
            break
    # Load the best checkpoint
    if best is not None: 
        model.load_state_dict(best)
    model.eval()
    return model

class TempScaler(nn.Module):
    def __init__(self): 
        super().__init__()
        self.log_t = nn.Parameter(torch.zeros(1))
    @property
    def t(self):
        return self.log_t.clamp(-10, 10).exp()
    def forward(self,logits):
        return logits/self.t

def temperature_scale(model, dval):
    # Fit a single temperature parameter on validation to calibrate logits
    logits, ys = [], []
    with torch.no_grad():
        for xb,yb in dval:
            xb = xb.to(device) 
            logits.append(model(xb).cpu())
            ys.append(yb.long())
    logits = torch.cat(logits); y = torch.cat(ys)
    scaler = TempScaler().to(logits.device)
    opt = torch.optim.LBFGS(scaler.parameters(), max_iter=100)
    loss_fn = nn.CrossEntropyLoss()
    def closure():
        opt.zero_grad() 
        loss = loss_fn(scaler(logits), y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(scaler.t.detach().item())

def predict_proba(model, dset, bs=256, T=1.0):
    # Return calibrated class probabilities for the whole dataset
    dl = DataLoader(dset, batch_size=bs, shuffle=False)
    out=[]
    with torch.no_grad():
        for xb,_ in dl:
            xb = xb.to(device)
            out.append(F.softmax(model(xb)/T, dim=1).cpu().numpy())
    return np.vstack(out)

def _project_simplex(v,z=1.0):
    # Euclidean projection onto the probability simplex {x >= 0, sum x = z}
    v = np.asarray(v,float) 
    u=np.sort(v)[::-1]
    cssv=np.cumsum(u)
    rho = np.nonzero(u*np.arange(1,len(u)+1) > (cssv - z))[0][-1]
    theta = (cssv[rho]-z)/(rho+1.0)
    return np.maximum(v-theta,0.0)

def project_row_with_diag_floor(row, i, floor=0.05):
    # Ensure row is a valid probability vector with a minimum diagonal mass
    row = np.clip(row,0,1) 
    diag = max(row[i], floor)
    rest = 1-diag
    if rest<=0: 
        r = np.zeros_like(row) 
        r[i]=1 
        return r
    m = np.ones(len(row),bool)
    m[i]=False
    other = row[m] 
    other = other/(other.sum()+1e-12)
    other = _project_simplex(other*rest, rest)
    r = np.zeros_like(row)
    r[m]=other 
    r[i]=1-other.sum() 
    return r

@dataclass
class AnchorCfg:
    quantiles: Tuple[float,...] = (0.80,0.85,0.90,0.95)
    alpha: float = 1.0
    min_per_class: int = 200
    diag_floor: float = 0.05
    random_state: int = 0

def _topq_idx(p, q, kmin):
    # Indices of top-q probability mass; ensure at least kmin samples
    thr = np.quantile(p,q)
    idx = np.where(p>=thr)[0]
    if len(idx)<kmin: 
        idx = np.argsort(-p)[:min(len(p),kmin)]
    return idx

def estimate_T_with_CNN(X, y_tilde, batch_size=256, val_ratio=0.15, epochs=60, lr=1e-3, wd=5e-4, patience=10, cfg: Optional[AnchorCfg]=None):
    if cfg is None: 
        cfg = AnchorCfg()
    seed_all(cfg.random_state)
    y = np.asarray(y_tilde).astype(np.int64)
    C = int(y.max())+1
    shape = infer_image_shape(X)
    full = NumpyDataset(X, y, shape)
    # Split into train/val for classifier training and temperature scaling
    n_val = int(len(full)*val_ratio)
    n_tr = len(full)-n_val
    dtr,dval = random_split(full,[n_tr,n_val],generator=torch.Generator().manual_seed(cfg.random_state))
    dl_tr = DataLoader(dtr,batch_size=batch_size,shuffle=True) 
    dl_val = DataLoader(dval,batch_size=batch_size)
    # Train a small CNN to get class probabilities
    model = SimpleCNN(in_ch=shape[0], num_classes=C)
    model = train_classifier(model, dl_tr, dl_val, epochs, lr, wd, patience)
    # Temperature scaling on validation set
    Ttemp = temperature_scale(model, dl_val)
    # Predict calibrated probabilities for all samples
    P = predict_proba(model, full, bs=batch_size, T=Ttemp)
    y_pred = P.argmax(1)
    Ts=[]
    # Build T by anchor points at multiple confidence quantiles; then average
    for q in cfg.quantiles:
        Tq = np.zeros((C,C),float)
        for i in range(C):
            pool = np.where(y_pred==i)[0]
            if len(pool)==0: 
                pool = np.arange(len(y))
            p_i = P[pool,i]
            idx = pool[_topq_idx(p_i,q,cfg.min_per_class)]
            w = (P[idx,i]**cfg.alpha)
            if w.sum()<=1e-12: 
                w=np.ones_like(w)
            row = np.array([w[y[idx]==j].sum() for j in range(C)], float)
            if row.sum()>0: 
                row/=row.sum()
            Tq[i] = project_row_with_diag_floor(row, i, cfg.diag_floor)
        Ts.append(Tq)
    T_hat = np.mean(Ts,axis=0)
    T_hat = np.clip(T_hat,0,1)
    # Ensure row-stochastic
    T_hat /= (T_hat.sum(axis=1,keepdims=True)+1e-12)
    return T_hat, float(Ttemp), model

def frob(A,B): 
    return float(np.linalg.norm(A-B))

def pretty(M, nd=3): 
    return np.array2string(np.round(M, nd), separator=", ")

def make_kfold_splits(X, y, X_test=None, n_splits=10, random_state=42,for_model="cnn", image_scale="auto"):
    def _as_float32(a):
        a = np.asarray(a)
        return a.astype(np.float32, copy=False)

    X = np.asarray(X); y = np.asarray(y).ravel()

    # FNN: flatten + StandardScaler
    if for_model == "fnn":
        if X.ndim > 2:
            X = X.reshape(len(X), -1)
        X = X.astype(np.float64, copy=False)
        X_test_arr, X_test_std = None, None
        if X_test is not None:
            X_test_arr = np.asarray(X_test)
            if X_test_arr.ndim > 2:
                X_test_arr = X_test_arr.reshape(len(X_test_arr), -1)
            X_test_arr = X_test_arr.astype(np.float64, copy=False)

        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        folds = []
        for fold_id, (tr_idx, val_idx) in enumerate(skf.split(X, y), 1):
            X_tr, y_tr = X[tr_idx], y[tr_idx]
            X_val, y_val = X[val_idx], y[val_idx]

            # Fit scaler on the training subset of this fold only
            scaler_fold = StandardScaler().fit(X_tr)
            X_tr_std = scaler_fold.transform(X_tr).astype(np.float32, copy=False)
            X_val_std = scaler_fold.transform(X_val).astype(np.float32, copy=False)

            folds.append({
                "fold":    fold_id,
                "X_test": None if X_test_arr is None else scaler_fold.transform(X_test_arr).astype(np.float32),
                "X_train": X_tr_std,
                "y_train": y_tr.astype(np.int64, copy=False),
                "X_val":   X_val_std,
                "y_val":   y_val.astype(np.int64, copy=False),
            })

        # Process test set using a scaler fit on the entire training set
        if X_test is not None:
            scaler_full = StandardScaler().fit(X)
            X_test_std = scaler_full.transform(X_test_arr).astype(np.float32, copy=False)
        return folds, X_test_std

    # CNN: keep image shape
    # Do not flatten; by default, scale pixels to [0,1] if values look like 0–255
    def _normalize_image_block(x, mode):
        x = _as_float32(x)
        if mode == "none":
            return x
        if mode == "01" or (mode == "auto" and np.nanmax(x) > 1.0):
            # convert typical 0–255 pixels to 0–1
            return x / 255.0
        return x

    X_test_proc = None
    if X_test is not None:
        X_test_proc = _normalize_image_block(X_test, image_scale)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = []
    for fold_id, (tr_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        # For CNN: keep shape; apply chosen normalization
        X_tr_p = _normalize_image_block(X_tr, image_scale)
        X_val_p = _normalize_image_block(X_val, image_scale)

        folds.append({
            "fold":    fold_id,
            "X_train": X_tr_p,
            "y_train": y_tr.astype(np.int64, copy=False),
            "X_val":   X_val_p,
            "y_val":   y_val.astype(np.int64, copy=False),
        })

    return folds, X_test_proc

class ForwardCorrectionCE(nn.Module):
    def __init__(self, T: torch.Tensor):
        super().__init__()
        if T.ndim != 2 or T.shape[0] != T.shape[1] or not torch.isfinite(T).all() or (T < 0).any() or not torch.allclose(T.sum(1), torch.ones(T.shape[0], device=T.device), atol=1e-5):
            raise ValueError("T must be a finite, nonnegative row-stochastic square matrix")
        self.register_buffer("T", T.float())  #T: Noise transfer matrix[C, C]

    def forward(self, logits, noisy_targets):
        # logits: [B, C], noisy_targets: [B]
        probs_clean = F.softmax(logits, dim=1)   # p(y|x)
        probs_noisy = probs_clean @ self.T  # p(~y|x) = p(y|x) T
        # Prevent numerical overflow
        probs_noisy = torch.clamp(probs_noisy, 1e-8, 1.0)
        log_probs_noisy = torch.log(probs_noisy)
        loss = F.nll_loss(log_probs_noisy, noisy_targets, reduction="mean")
        return loss

class FNN(nn.Module):
    def __init__(self, input_dim=28*28, num_classes=3, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),   #The first layer: fully connected layer
            nn.ReLU(),  #Activation function ReLU
            nn.Linear(hidden, hidden),  #The second layer: fully connected layer
            nn.ReLU(),
            nn.Linear(hidden, num_classes)  #Output layer
        )
    def forward(self, x):
        return self.net(x)

def run_forward_correction_experiment_cv(folds, Xts, Yts, T_np, epochs=15, batch_size=256, lr=1e-3,
    device="cuda" if torch.cuda.is_available() else "cpu"):
    # Flatten images
    def _prep_x(x):
        x = np.asarray(x)
        if x.ndim >= 3:
            x = x.reshape(len(x), -1)
        return x.astype(np.float32)

    Xts_flat = _prep_x(Xts)
    y_test   = Yts.astype(np.int64)

    T_t = torch.from_numpy(T_np)          # [C, C] transition/noise matrix
    num_classes = T_np.shape[0]
    input_dim   = Xts_flat.shape[1]

    # Test DataLoader (clean labels)
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(Xts_flat), torch.from_numpy(y_test)),
        batch_size=1024, shuffle=False, drop_last=False
    )

    test_acc_list = []
    for split_id, f in enumerate(folds, 1):
        fold_test = f.get("X_test")
        if fold_test is not None:
            test_loader = DataLoader(TensorDataset(torch.from_numpy(_prep_x(fold_test)), torch.from_numpy(y_test)), batch_size=1024, shuffle=False)
        # Use the pre-built CV fold. Train on noisy labels; validation is optional.
        X_train = _prep_x(f["X_train"])
        y_train = f["y_train"].astype(np.int64)
        # If you need validation: X_val = _prep_x(f["X_val"]); y_val = f["y_val"].astype(np.int64)

        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
            batch_size=batch_size, shuffle=True, drop_last=False
        )

        # Model / loss / optimizer
        model = FNN(input_dim=input_dim, num_classes=num_classes, hidden=256).to(device)
        criterion = ForwardCorrectionCE(T_t.to(device))
        optim = torch.optim.Adam(model.parameters(), lr=lr)

        # Train
        model.train()
        for _ in range(epochs):
            for xb, yb in train_loader:
                xb = xb.to(device); yb = yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                optim.zero_grad()
                loss.backward()
                optim.step()

        # Evaluate on the clean test set
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb = xb.to(device); yb = yb.to(device)
                pred = model(xb).argmax(dim=1)
                correct += (pred == yb).sum().item()
                total   += yb.size(0)

        acc = 100.0 * correct / total
        test_acc_list.append(acc)
        print(f"[Fold {split_id:02d}] Test Acc = {acc:.2f}%")

    mean_acc = float(np.mean(test_acc_list))
    std_acc  = float(np.std(test_acc_list, ddof=1)) if len(test_acc_list) > 1 else 0.0
    print(f"\nTest Accuracy {len(folds)} folds: {mean_acc:.2f} ± {std_acc:.2f}%")
    return mean_acc, std_acc, test_acc_list

class SCELoss(nn.Module):
    def __init__(self, alpha: float = 0.1, beta: float = 1.0, eps: float = 1e-8):
        super().__init__()
        self.alpha, self.beta, self.eps = alpha, beta, eps
    def forward(self, logits, targets):
        p = torch.softmax(logits, dim=1).clamp_min(self.eps)
        ce  = F.nll_loss(torch.log(p), targets, reduction="none")
        y1  = torch.zeros_like(p).scatter_(1, targets.view(-1,1), 1.0).clamp_min(self.eps)
        rce = -(p * torch.log(y1)).sum(dim=1)
        return (self.alpha * ce + self.beta * rce).mean()

def train_with_warmup_sce(model, dl_tr, dl_val, epochs=30, warmup_epochs=5,
                          lr=3e-4, wd=1e-4, patience=8,
                          alpha=0.1, beta=1.0, device=None):
    device = next(model.parameters()).device if device is None else torch.device(device)
    model = model.to(device)
    # Optimizer: AdamW 
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    # Robust loss for the post-warmup stage
    sce = SCELoss(alpha=alpha, beta=beta)
    # Early-stopping bookkeeping
    best_state, best_val, stall = None, 1e9, 0
    for ep in range(epochs):
        model.train()
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            # Loss schedule: CE during warmup, then SCE
            loss = F.cross_entropy(logits, yb) if ep < warmup_epochs else sce(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for xb, yb in dl_val:
                xb, yb = xb.to(device), yb.to(device)
                # Use CE for validation even after switching to SCE in training
                tot += F.cross_entropy(model(xb), yb, reduction="sum").item()
                n   += yb.size(0)
        val = tot / max(n, 1)
        # Require a minimal improvement to avoid jitter
        if val < best_val - 1e-4:  
            best_val, stall = val, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stall += 1
        if stall >= patience:
            break

    # Load the best checkpoint
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model

def run_sce_cnn_warmup(folds, X_ts, Y_ts, epochs=30, warmup_epochs=5, batch_size=128, lr=3e-4, wd=1e-4, alpha=0.1, beta=1.0, base_seed=0,
    device="cuda" if torch.cuda.is_available() else "cpu"):
    # Infer (C, H, W) from the test set
    def _shape_from_X(x):
        x = np.asarray(x)
        if x.ndim == 2:  # flat (N, D)
            D = x.shape[1]
            # Try RGB first: D = 3 * h * w with h == w
            if D % 3 == 0:
                h2 = D // 3
                h = int(np.sqrt(h2))
                if h * h == h2:
                    return (3, h, h)
            h = int(np.sqrt(D))
            return (1, h, h)
        if x.ndim == 4:  # image batch (N, C, H, W) or (N, H, W, C)
            if x.shape[1] in (1, 3):   # channels-first
                return (x.shape[1], x.shape[2], x.shape[3])
            if x.shape[-1] in (1, 3):  # channels-last
                return (x.shape[-1], x.shape[1], x.shape[2])
            # Fallback: interpret as (N, C, H, W)
            return (x.shape[1], x.shape[2], x.shape[3])
    shape = _shape_from_X(X_ts)

    # No label remapping
    def _all_max_label(folds, Y):
        mx = np.max(np.asarray(Y).astype(np.int64))
        for fd in folds:
            mx = max(mx, int(np.max(np.asarray(fd["y_train"]).astype(np.int64))))
            mx = max(mx, int(np.max(np.asarray(fd["y_val"]).astype(np.int64))))
        return mx
    num_classes = _all_max_label(folds, Y_ts) + 1

    # Build the test DataLoader
    Y_ts_use = np.asarray(Y_ts).astype(np.int64)
    dl_ts = DataLoader(NumpyDataset(X_ts, Y_ts_use, shape=shape), batch_size=256, shuffle=False)

    # Train/evaluate per fold
    accs = []
    for i, f in enumerate(folds, 1):
        # Reproducible seed per fold
        seed_all(base_seed + (i - 1))

        # Fetch this fold's train/val subsets (labels kept as-is)
        X_tr = np.asarray(f["X_train"])
        y_tr = np.asarray(f["y_train"]).astype(np.int64)
        X_va = np.asarray(f["X_val"])
        y_va = np.asarray(f["y_val"]).astype(np.int64)

        # DataLoaders
        dl_tr = DataLoader(NumpyDataset(X_tr, y_tr, shape=shape), batch_size=batch_size, shuffle=True)
        dl_val = DataLoader(NumpyDataset(X_va, y_va, shape=shape), batch_size=batch_size, shuffle=False)

        # Initialize and train: CE warmup, then SCE; early stop by validation CE
        model = SimpleCNN(in_ch=shape[0], num_classes=num_classes).to(device)
        model = train_with_warmup_sce(
            model, dl_tr, dl_val,
            epochs=epochs, warmup_epochs=warmup_epochs,
            lr=lr, wd=wd, alpha=alpha, beta=beta, device=device
        )

        # Evaluate on the fixed test set
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for xb, yb in dl_ts:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb).argmax(1)
                correct += (pred == yb).sum().item()
                total += yb.size(0)
        acc = 100.0 * correct / total
        accs.append(acc)
        print(f"[Fold {i:02d}] Test Acc (Warmup-SCE) = {acc:.2f}%")

    # Aggregate test accuracy over all folds
    mean = float(np.mean(accs))
    std = float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0
    print(f"\nWarmup-SCE Test Accuracy ({len(accs)} folds): {mean:.2f} ± {std:.2f}%")
    return mean, std, accs
