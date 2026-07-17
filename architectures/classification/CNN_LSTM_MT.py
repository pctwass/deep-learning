"""
WARNING
depricated file

This file has not been updated following a number of major changes to the repository and may not function as intended 
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

from collections import deque
from loss_functions import cosine_loss

class NNModule(pl.LightningModule):
    def __init__(
            self, 
            spatial_dim : tuple[int,int], # H x W
            n_channels : int,
            out_dim : int, 
            mt_length : int, # number of timesteps to recall when applying MT
            loss_funct : str = 'MSE',
            lr : float = 1e-3,
        ):
        super().__init__()
        self.hparams.lr = lr
        self.save_hyperparameters()

        self.label_train_stack = deque(maxlen=mt_length)
        self.input_train_stack = deque(maxlen=mt_length)

        self.loss_funct_name = loss_funct
        match loss_funct:
            case 'MSE': self.loss_funct = nn.MSELoss()
            case 'cross_entropy': self.loss_funct = F.cross_entropy
            case 'cosine_loss': self.loss_funct = cosine_loss

        # --- CNN layers ---
        # (B, Ch, SpW, SpH) -> (B, 32, SpH-2, SpW)
        self.conv1 = nn.Conv2d(n_channels, 32, kernel_size=3, padding=(1,1)) 
        self.bn1 = nn.BatchNorm2d(32)
        self.dropout1 = nn.Dropout(p=0.5)

        # (B, 32, SpW-2, SpH) -> (B, 64, SpH-4, SpW-2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=(0,0))
        self.dropout2 = nn.Dropout(p=0.5)
        # ------------

        # --- LSTM ---
        # (B, 64 * SpH-4 * SpW-2) -> (B, 50)
        self.lstm1 = nn.LSTM(64 * (spatial_dim[0]-2) * (spatial_dim[1]-2), 50, 
            batch_first=True
        )

        # (B, 50) -> (50, out_dim)
        self.lstm2 = nn.LSTM(50, out_dim, 
            batch_first=True
        )
        # ------------

    def forward(self, x):
        # -- CNN - Spatial --
        # conv L1
        x = F.relu(self.conv1(x))
        #x = self.bn1(x)
        x = self.dropout1(x)

        # conv L2
        x = F.relu(self.conv2(x))
        x = self.dropout2(x)
        # --------------------

        # flatten
        x = torch.flatten(x, 1)

        # --- LSTM - temporal ---
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        x = x[-1]
        # --------------------
        return x


    def training_step(self, batch, batch_idx):
        x, y = batch
        y = y[-1]

        self.input_train_stack.append(x)
        self.label_train_stack.append(y)

        x_window = self.get_stack_as_list(self.input_train_stack)
        y_window = self.get_stack_as_tensor(self.label_train_stack)
       
        if torch.isnan(y).any() or len(self.label_train_stack) < self.label_train_stack.maxlen:
            return None

        y_predict_window = []
        for x in x_window:
            y_predict_window.append(self(x))
        y_predict_window = torch.stack(y_predict_window, dim=0).to(self.device)

        loss = self.compute_loss(y_predict_window, y_window)
        while torch.isnan(loss).any():
            break
        self.log("train_loss", loss, prog_bar=True)

        return loss


    def validation_step(self, batch, batch_idx):
        x, y = batch
        y = y[-1]

        if torch.isnan(y).any(): 
            return None
        
        y_predict = self(x)
        loss = self.compute_loss(y_predict, y)
        self.log("val_loss", loss, prog_bar=True)

        return loss


    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
    

    def compute_loss(self, y_predict, y):
        if self.loss_funct_name == 'cosine_loss':
            loss = self.loss_funct(y_predict, y, dim=0)
        else:
            loss = self.loss_funct(y_predict, y)
        return loss


    def get_stack_as_list(self, stack):
        if len(stack) == 0: return []
        return list(stack)

    def get_stack_as_tensor(self, stack):
        if len(stack) == 0:
            return torch.empty(0)  
        return torch.stack(list(stack), dim=0).to(self.device)


