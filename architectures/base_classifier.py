import sys
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

from pathlib import Path
from loss_functions import cosine_loss 
from torchmetrics import Accuracy, Precision, Recall, AUROC, ConfusionMatrix

sys.path.append(str(Path(__file__).resolve().parents[1]))
from global_variables import label_id_maps


class BaseClassifier(pl.LightningModule):
    def __init__(
            self, 
            task : str,
            
            # Data Properties
            out_dim : int,
            
            # Training Properties
            loss_funct : str = 'MSE',
            lr : float = 1e-3,
            track_val_metrics : bool = False,
            plot_test_confusion_matrix : bool = False
        ):
        
        super().__init__()
        self.hparams.lr = lr
        self.save_hyperparameters()
        self.track_val_metrics = track_val_metrics
        self.plot_test_confusion_matrix = plot_test_confusion_matrix
        self.label_id_map = label_id_maps[task] 

        match loss_funct:
            case 'MSE': self.loss_funct = nn.MSELoss()
            case 'cross_entropy': self.loss_funct = F.cross_entropy
            case 'cosine_loss': self.loss_funct = cosine_loss
            
        self.val_auc = AUROC(task="multiclass", num_classes=out_dim)
        self.init_test_metrixs(out_dim)
        
        
    def define_model(self):
        pass


    def training_step(self, batch, batch_idx):
        x, y = batch
        y_predict = self(x)
        loss = self.loss_funct(y_predict, y)
        self.log("train_loss", loss, prog_bar=False)
        
        # if self.track_accuracy:
        #     acc = (y_predict.argmax(dim=1) == y).float().mean()
        #     self.log("train_acc", acc, prog_bar=True)
        
        return loss


    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_predict = self(x)
        loss = self.loss_funct(y_predict, y)
        self.log("val_loss", loss, prog_bar=True)

        if self.track_val_metrics:
            predictions = y_predict.argmax(dim=1)
            acc = (predictions == y).float().mean()
            self.log("val_acc", acc, prog_bar=True)
            
            self.val_auc.update(y_predict, y.int())
        return loss


    def on_validation_epoch_end(self):
        if self.track_val_metrics:
            auc = self.val_auc.compute()
            self.log("val_auc", auc, prog_bar=True)
            self.val_auc.reset()


    def test_step(self, batch, batch_idx):
        x, y = batch
        y_predict = self(x)
        preds = y_predict.argmax(dim=1)
        self.update_test_metrixs(preds, y_predict, y)
        return {"preds": preds, "targets": y}


    def on_test_epoch_end(self):
        self.log_test_metrixs()
        self.log_and_show_confusion_matrix()


    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


    def init_test_metrixs(self, out_dim : tuple[int, int]):
        self.test_acc = Accuracy(task="multiclass", num_classes=out_dim)
        self.test_recall_per_class = Recall(task="multiclass", num_classes=out_dim,average=None)
        self.test_precision_per_class = Precision(task="multiclass", num_classes=out_dim,average=None)
        self.test_auc = AUROC(task="multiclass", num_classes=out_dim)
        self.test_confmatrix = ConfusionMatrix(task="multiclass", num_classes=out_dim)


    def update_test_metrixs(self, predictions, y_predict, y):
        self.test_acc.update(predictions, y)
        self.test_recall_per_class.update(predictions, y)
        self.test_precision_per_class.update(predictions, y)
        
        self.test_auc.update(y_predict, y)
        self.test_confmatrix.update(predictions, y)
        
    
    def log_test_metrixs(self):
        auc = self.test_auc.compute()
        self.log("test/auc", auc)
        
        accuracy = self.test_acc.compute()
        self.log("test/accuracy", accuracy)
        
        class_recall = self.test_recall_per_class.compute()
        for i, acc in enumerate(class_recall):
            class_id = self.label_id_map[i]
            self.log(f"test/recall_{i}_{class_id}", acc)
            
        class_precision = self.test_precision_per_class.compute()
        for i, acc in enumerate(class_precision):
            class_id = self.label_id_map[i]
            self.log(f"test/precision_{i}_{class_id}", acc)
        
            
    def log_and_show_confusion_matrix(self):
        confmatrix = self.test_confmatrix.compute()
        
        if self.plot_test_confusion_matrix:
            fig, ax = self.test_confmatrix.plot()
            ax.set_xticklabels(self.label_id_map.values(), rotation=45, ha="right") 
            ax.set_yticklabels(self.label_id_map.values())
            plt.show()
        
        print("Confusion Matrix:\n", confmatrix)