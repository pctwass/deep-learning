import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning.pytorch as lp

from pathlib import Path
from loss_functions import cosine_loss, pearson_correlation_loss, direction_magnitude_loss, mse_loss

sys.path.append(str(Path(__file__).resolve().parents[2]))
from label_schemes.label_maps import *


class BaseArchitecture(lp.LightningModule):
    def __init__(
            self, 
            loss_funct: str = 'MSE',
            lr: float = 1e-3,
            weight_decay: float =  0,
        ):
        super().__init__()
        self.hparams.lr = lr
        self.save_hyperparameters()
        self._set_loss_function(loss_funct)
            
        
    def _set_loss_function(self, loss_funct : str):
        match loss_funct:
            case 'MSE': self.loss_funct = mse_loss
            case 'cross_entropy': self.loss_funct = F.cross_entropy
            case 'cosine_loss': self.loss_funct = cosine_loss
            case 'pearson_corr_loss': self.loss_funct = pearson_correlation_loss
            case 'DM_loss': self.loss_funct = direction_magnitude_loss
        
        
    def define_model(self):
        pass


    def training_step(self, batch, batch_idx):
        x, y = batch
        y_predict = self(x)
        loss = self.loss_funct(y_predict, y)
        self.update_train_metrics(y, y_predict)
        self.log_train_step(loss, y, y_predict)
        return loss
    
    def update_train_metrics(self, y, y_predict):
        pass

    def log_train_step(self, loss, y, y_predict):
        self.log("train_loss", loss, prog_bar=True)


    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_predict = self(x)
        loss = self.loss_funct(y_predict, y)
        self.update_val_metrics(y, y_predict)
        self.log_val_step(loss, y, y_predict)
        return loss
    
    def update_val_metrics(self, y, y_predict):
        pass

    def log_val_step(self, loss, y, y_predict):
        self.log("val_loss", loss, prog_bar=True)
        

    def test_step(self, batch, batch_idx):
        x, y = batch
        y_predict = self(x)
        self.update_test_metrixs(y, y_predict)
        return y_predict, y

    def update_test_metrixs(self, y, y_predict):
        pass

    def on_test_epoch_end(self):
        self.publish_test_results()

    def publish_test_results(self):
        pass


    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)