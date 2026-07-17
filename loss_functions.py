import torch
import torch.nn.functional as F
import numpy as np


def cross_entroy(y_pred, y):
    if type(y[0]) != torch.Tensor:
        y_pred = torch.tensor(y_pred)
        y = torch.tensor(y)
        
    y_pred = y_pred.float()
    y = y.float()
    
    return F.cross_entropy(y_pred, y)


def cosine_loss(y_pred, y, dim=0):
    if type(y[0]) != torch.Tensor:
        y_pred = torch.tensor(y_pred)
        y = torch.tensor(y)
        
    y_pred = y_pred.float()
    y = y.float()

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


"""
alpha: class-balancing weight. When 0.5, classes are equally weighed. When 1.0, no weight is assigned to either class
gamma: focussing parameter. Controls how strongly the loss function down-weights easy examples and up-weights hard examples.
reduction: reduction method, either 'mean' or 'sum'
"""
def binary_focal_loss(y_pred, y, alpha: float = 0.5, gamma: float = 2.0, reduction: str = 'mean'):
    bce = F.binary_cross_entropy_with_logits(
        y_pred, y.float(), reduction="none"
    )
    
    pt = torch.exp(-bce)
    focal = alpha * (1 - pt)**gamma * bce

    match reduction:
        case 'mean': return focal.mean()
        case 'sum': return focal.sum()
        case _: raise NotImplementedError(f"Reduction method {reduction} is not supported. Use either 'mean' or 'sum'")