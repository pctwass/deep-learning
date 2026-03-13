import sys
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from pathlib import Path
from torchmetrics import ConfusionMatrix
from torchmetrics.classification import (
    MultilabelAccuracy, 
    MultilabelAUROC, 
    MultilabelRecall, 
    MultilabelPrecision)

sys.path.append(str(Path(__file__).resolve().parents[1]))
from architectures.base_classifier import BaseClassifier
from label_schemes.multilabel_maps import *


class BaseMultilabelClassifier(BaseClassifier):
    def __init__(
            self, 
            task : str,
            multi_label : bool = True,
            
            # Data Properties
            out_dim : int = 1,
            
            # Training Properties
            loss_funct : str = 'BCE',
            lr : float = 1e-3,
            threshold : float = 0.5,
            track_val_metrics : bool = False,
            plot_test_confusion_matrix : bool = False
        ):
        
        self.is_multi_label = multi_label
        self.threshold = threshold
        
        super().__init__(
            task=task,
            n_classes=out_dim,
            loss_funct=loss_funct,
            lr=lr,
            track_val_metrics=track_val_metrics,
            plot_test_confusion_matrix=plot_test_confusion_matrix
        )
        
        self.resolve_label_maps(label_scheme=task)
        self.val_auc = MultilabelAUROC(num_labels=out_dim)
        
        
    def _set_loss_function(self, loss_funct : str):
        match loss_funct:
            case 'BCE': self.loss_funct = F.binary_cross_entropy


    def _init_test_metrixs(self, out_dim : tuple[int, int]):
        self.test_acc = MultilabelAccuracy(num_labels=out_dim, threshold=self.threshold)
        self.test_recall_per_class = MultilabelRecall(num_labels=out_dim,average=None, threshold=self.threshold)
        self.test_precision_per_class = MultilabelPrecision(num_labels=out_dim,average=None, threshold=self.threshold)
        self.test_auc = MultilabelAUROC(num_labels=out_dim, average="macro")
        
        n_confmatrix_classes = 2**out_dim if self.is_multi_label else out_dim
        self.test_confmatrix = ConfusionMatrix(task="multiclass", num_classes=n_confmatrix_classes)
        
        
    def training_step(self, batch, batch_idx):
        x, y = batch
        y_predict = self(x)
        loss = self.loss_funct(y_predict, y.float())
        self.log("test_loss", loss, prog_bar=False)
        return loss
            
            
    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_predict = self(x)
        loss = self.loss_funct(y_predict, y.float())
        self.log("val_loss", loss, prog_bar=True)
        
        if self.is_multi_label:
            predictions = (y_predict > self.threshold).int()
        else:
            predictions = y_predict.argmax(dim=1)

        if self.track_val_metrics:
            acc = (predictions == y).float().mean()
            self.log("val_acc", acc, prog_bar=True)
            self.val_auc.update(y_predict, y.int()) 
            
        return loss


    def test_step(self, batch, batch_idx):
        x, y = batch
        y_predict = self(x)
        
        if self.is_multi_label:
            predictions = (y_predict > self.threshold).int()
        else:
            predictions = y_predict.argmax(dim=1)
        
        self.update_test_metrixs(predictions, y_predict, y)
        return {"predictions": predictions, "targets": y}
    
    
    def update_test_metrixs(self, predictions, y_predict, y):
        self.test_acc.update(predictions, y)
        self.test_recall_per_class.update(predictions, y)
        self.test_precision_per_class.update(predictions, y)
        self.test_auc.update(y_predict, y)
        
        if self.is_multi_label:
            extened_preds = self.get_extended_labels(predictions)
            extended_y = self.get_extended_labels(y)
            self.test_confmatrix.update(extened_preds, extended_y)
        else:
            self.test_confmatrix.update(predictions, y)

    
    def get_extended_labels(self, label_encoding : torch.Tensor):
        binary_powers = 2 ** torch.arange(label_encoding.shape[1]).to(label_encoding.device)
        return (label_encoding * binary_powers).sum(dim=1)
    
        
    def show_confusion_matrix(self):
        confmatrix = self.test_confmatrix.compute()
        
        if self.plot_test_confusion_matrix:
            fig, ax = self.test_confmatrix.plot()
            ax.set_xticklabels(self.conf_matrix_label_id_map.values(), rotation=45, ha="right") 
            ax.set_yticklabels(self.conf_matrix_label_id_map.values())
            plt.show()
        
        print("Confusion Matrix:\n", confmatrix)
    
    
    def resolve_label_maps(self, label_scheme : str):
        match label_scheme:
            case 'lateral_3classes_pure': 
                self.label_id_map = label_encoding_possitions_lateral_3classes
                self.conf_matrix_label_id_map = extended_label_map_lateral_3classes_pure
            case 'lateral_3classes_mixed': 
                self.label_id_map = label_encoding_possitions_lateral_3classes
                self.conf_matrix_label_id_map = extended_label_map_lateral_3classes_mixed
            case 'lateral_4classes': 
                self.label_id_map = label_encoding_possitions_lateral_4classes
                self.conf_matrix_label_id_map = extended_label_map_lateral_4classes
            case _: raise Exception(f"Warning: could not find an extended label encoding map for label scheme {label_scheme}")
                