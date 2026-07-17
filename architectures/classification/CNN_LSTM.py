"""
WARNING
depricated file

This file has not been updated following a number of major changes to the repository and may not function as intended 
"""


import torch
import torch.nn as nn
import torch.nn.functional as F

import pytorch_lightning as pl
from loss_functions import cosine_loss


class NNModule(pl.LightningModule):
    def __init__(
            self, 
            spatial_dim : tuple[int,int], # H x W
            n_channels : int,
            out_dim : int, 
            loss_funct : str = 'MSE',
            lr : float = 1e-3,
            track_accuracy : bool = False
        ):
        super().__init__()
        self.hparams.lr = lr
        self.save_hyperparameters()
        self.track_accuracy = track_accuracy

        match loss_funct:
            case 'MSE': self.loss_funct = nn.MSELoss()
            case 'cross_entropy': self.loss_funct = F.cross_entropy
            case 'cosine_loss': self.loss_funct = cosine_loss

        # --- CNN layers ---
        # (B, Ch, SpW, SpH) -> (B, 32, SpH-2, SpW)
        self.conv1 = nn.Conv2d(n_channels, 32, kernel_size=3, padding=(0,1)) 
        self.bn1 = nn.BatchNorm2d(32)
        self.dropout1 = nn.Dropout(p=0.5)

        # (B, 32, SpW-2, SpH) -> (B, 64, SpH-4, SpW-2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=(0,0))
        self.dropout2 = nn.Dropout(p=0.5)
        # ------------

        # --- LSTM ---
        # (B, 64 * SpH-4 * SpW-2) -> (B, 50)
        self.lstm1 = nn.LSTM(64 * (spatial_dim[0]-4) * (spatial_dim[1]-2), 50, 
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
        x = self.bn1(x)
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
        y_predict = self(x)
        loss = self.loss_funct(y_predict, y[-1])
        while torch.isnan(loss).any():
            break
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_predict = self(x)
        loss = self.loss_funct(y_predict, y[-1])
        self.log("val_loss", loss, prog_bar=True)

        if self.track_accuracy:
            acc = (y_predict.argmax(dim=1) == y).float().mean()
            self.log("val_acc", acc, prog_bar=True)

        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)

