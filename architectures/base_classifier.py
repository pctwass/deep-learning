import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

from torchmetrics import Accuracy
from loss_functions import cosine_loss


class BaseClassifier(pl.LightningModule):
    def __init__(
            self, 
            # Data Properties
            out_dim : int = 1, 
            
            # Training Properties
            loss_funct : str = 'MSE',
            lr : float = 1e-3,
            track_accuracy : bool = False,
        ):
        
        super().__init__()
        self.hparams.lr = lr
        self.save_hyperparameters()
        self.track_accuracy = track_accuracy

        match loss_funct:
            case 'MSE': self.loss_funct = nn.MSELoss()
            case 'cross_entropy': self.loss_funct = F.cross_entropy
            case 'cosine_loss': self.loss_funct = cosine_loss
            
        self.test_acc = Accuracy(task="multiclass", num_classes=out_dim)
        self.test_acc_per_class = Accuracy(
            task="multiclass",
            num_classes=out_dim,
            average=None  
        )
        
        
    def define_model(self):
        pass


    def training_step(self, batch, batch_idx):
        x, y = batch
        y_predict = self(x)
        loss = self.loss_funct(y_predict, y)
        self.log("train_loss", loss)
        return loss


    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_predict = self(x)
        loss = self.loss_funct(y_predict, y)
        self.log("val_loss", loss, prog_bar=True)

        if self.track_accuracy:
            acc = (y_predict.argmax(dim=1) == y).float().mean()
            self.log("val_acc", acc, prog_bar=True)

        return loss


    def test_step(self, batch, batch_idx):
        x, y = batch
        y_predict = self(x)
        preds = y_predict.argmax(dim=1)

        self.test_acc.update(preds, y)
        self.test_acc_per_class.update(preds, y)

        return {"preds": preds, "targets": y}


    def on_test_epoch_end(self):
        overall = self.test_acc.compute()
        per_class = self.test_acc_per_class.compute()

        self.log("test/accuracy", overall)
        for i, acc in enumerate(per_class):
            self.log(f"test/class_{i}_accuracy", acc)


    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
