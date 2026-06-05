import torch
import torch.nn.functional as F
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
    return 1-cosin_sim.mean()


def pearson_correlation_loss(y_pred, y):
    NaN_mask = torch.isnan(y).any(dim=1)
    if NaN_mask.all():
        return torch.tensor(np.nan)
    
    y = y[~NaN_mask]
    y_pred = y_pred[~NaN_mask]
    
    pearson_corr_R = torch.corrcoef(torch.stack([y_pred[:,0],y[:,0]]))[0,1]
    pearson_corr_L = torch.corrcoef(torch.stack([y_pred[:,1],y[:,1]]))[0,1]
    
    joined_correlation = (pearson_corr_R + pearson_corr_L) / 2
    pearson_loss = 1- joined_correlation
    
    return pearson_loss


def mse_loss(y_pred, y): 
    y = y.to(torch.float32)
    return F.mse_loss(y_pred, y)
    

def direction_magnitude_loss(y_pred, y, w_magnitude=0.5, w_direction=0.5):
    y = y.to(torch.float32)
    magnitudal_loss = F.mse_loss(y_pred, y)

    cos_sim = F.cosine_similarity(y_pred, y, dim=-1)
    directional_loss = (1 - cos_sim).mean()
    
    return w_magnitude * magnitudal_loss + w_direction * directional_loss    
    
    
def binary_cross_entropy(y_pred: float, y: int|float):
    if y.dtype != torch.float32:
        y = y.to(torch.float)
        
    return F.binary_cross_entropy(y_pred, y)