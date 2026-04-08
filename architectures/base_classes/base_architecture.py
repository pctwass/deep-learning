import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

from pathlib import Path
from loss_functions import cosine_loss 

sys.path.append(str(Path(__file__).resolve().parents[2]))
from label_schemes.label_maps import *


class BaseArchitecture(pl.LightningModule):
    def __init__(
            self, 
            loss_funct : str = 'MSE',
            lr : float = 1e-3,
        ):
        super().__init__()
        self.hparams.lr = lr
        self.save_hyperparameters()
        self._set_loss_function(loss_funct)
            
        
    def _set_loss_function(self, loss_funct : str):
        match loss_funct:
            case 'MSE': self.loss_funct = nn.MSELoss()
            case 'cross_entropy': self.loss_funct = F.cross_entropy
            case 'cosine_loss': self.loss_funct = cosine_loss
        
        
    def define_model(self):
        pass


    def training_step(self, batch, batch_idx):
        x, y = batch
        y_predict = self(x)
        loss = self.loss_funct(y_predict, y)
        self.update_train_metrics(y, y_predict)
        self.publish_train_step(loss, y, y_predict)
        return loss
    
    def update_train_metrics(self, y, y_predict):
        pass

    def publish_train_step(self, loss, y, y_predict):
        self.log("train_loss", loss, prog_bar=True)


    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_predict = self(x)
        loss = self.loss_funct(y_predict, y)
        self.update_val_metrics(y, y_predict)
        self.publish_val_step(loss, y, y_predict)
        return loss
    
    def update_val_metrics(self, y, y_predict):
        pass

    def publish_val_step(self, loss, y, y_predict):
        self.log("val_loss", loss, prog_bar=True)
        

    def test_step(self, batch, batch_idx):
        x, y = batch
        y_predict = self(x)
        self.update_test_metrixs(y, y_predict)
        return y_predict, y

    def update_test_metrixs(self, y, y_predict):
        pass

    def on_test_epoch_end(self):
        self.log_test_metrixs()

    def log_test_metrixs(self):
        pass


    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)