import torch
import numpy as np

def cosine_loss(y_pred, y, dim=0):
    if type(y) != torch.Tensor:
        y_pred = torch.tensor(y_pred)
        y = torch.tensor(y)
    
    cosin_sim = torch.nn.functional.cosine_similarity(y_pred, y, dim=dim)
    if y.ndim == 1:
        cosin_sim = cosin_sim.mean()
    return 1-cosin_sim.mean()
