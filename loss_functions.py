import torch
import numpy as np

def cosine_loss(y_pred, y, dim=0):
    if type(y[0]) != torch.Tensor:
        y_pred = torch.tensor(y_pred)
        y = torch.tensor(y)

    NaN_mask = torch.isnan(y).any(dim=1)
    if NaN_mask.all():
        return torch.tensor(np.nan)
    
    y = y[~NaN_mask]
    y_pred = y_pred[~NaN_mask]
    
    cosin_sim = torch.nn.functional.cosine_similarity(y_pred, y, dim=dim)
    if y.ndim == 1:
        cosin_sim = cosin_sim.mean()
    return 1-abs(cosin_sim.mean())
