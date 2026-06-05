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

sys.path.append(str(Path(__file__).resolve().parents[2]))
from architectures.base_classes.classification_architecture import ClassificationArchitecture
from label_schemes.label_maps import label_map_index
from label_schemes.multilabel_maps import multilabel_map_index, extended_multilabel_map_index


class MultilabelClassificationArchitecture(ClassificationArchitecture):
    def __init__(
            self, 
            task : str,
            multi_label : bool = True,
            
            # Data Properties
            out_dim : int = 1,
            
            # Training Properties
            loss_funct : str = 'BCE',
            lr : float = 1e-3,
            weight_decay: float = 0,
            threshold : float = 0.5,
            plot_test_confusion_matrix : bool = False
        ):
        
        self.is_multi_label = multi_label
        self.threshold = threshold
        
        super().__init__(
            task=task,
            n_classes=out_dim,
            loss_funct=loss_funct,
            lr=lr,
            weight_decay=weight_decay,
            plot_test_confusion_matrix=plot_test_confusion_matrix
        )
        
            
    def _init_val_metrixs(self, n_classes : tuple[int, int]):
        if not self.is_multi_label:
            super()._init_val_metrixs(n_classes)
            return
            
        self.val_auc = MultilabelAUROC(num_labels=n_classes)
        
    def _init_test_metrixs(self, n_classes : tuple[int, int]):
        if not self.is_multi_label:
            super()._init_test_metrixs(n_classes)
            return
        
        self.test_acc = MultilabelAccuracy(num_labels=n_classes, threshold=self.threshold)
        self.test_recall_per_class = MultilabelRecall(num_labels=n_classes,average=None, threshold=self.threshold)
        self.test_precision_per_class = MultilabelPrecision(num_labels=n_classes,average=None, threshold=self.threshold)
        self.test_auc = MultilabelAUROC(num_labels=n_classes, average="macro")
        
        n_confmatrix_classes = 2**n_classes if self.is_multi_label else n_classes
        self.test_confmatrix = ConfusionMatrix(task="multiclass", num_classes=n_confmatrix_classes)
        

    def update_val_metrics(self, y, y_predict):
        if self.is_multi_label:
            predictions = (y_predict > self.threshold).int()
        else:
            predictions = y_predict.argmax(dim=1)
            y = y.argmax(dim=1)

        acc = (predictions == y).float().mean()
        self.log("val_acc", acc, prog_bar=True)
        self.val_auc.update(y_predict, y.int()) 


    def test_step(self, batch, batch_idx):
        x, y = batch
        y_predict = self(x)
        
        if self.is_multi_label:
            predictions = (y_predict > self.threshold).int()
        else:
            predictions = y_predict.argmax(dim=1)
            y = y.argmax(dim=1)
        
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
        # Resolve label_id_map
        if label_scheme in label_map_index:
            self.label_id_map = label_map_index[label_scheme]
            self.conf_matrix_label_id_map = label_map_index[label_scheme]
        elif label_scheme in multilabel_map_index:
            self.label_id_map = multilabel_map_index[label_scheme]
            self.conf_matrix_label_id_map = extended_multilabel_map_index[label_scheme]
        else:
            print(f"Warning: could not find a label map for label scheme {label_scheme}")
            self.label_id_map = None
            self.conf_matrix_label_id_map = None
            
                