import sys
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from pathlib import Path
from torchmetrics import ConfusionMatrix
from torchmetrics.classification import (
    MultilabelAccuracy, 
    MultilabelExactMatch,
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
            
            # Data Properties
            out_dim : int = 1,
            multi_label : bool = True,
            has_rest_label_bit : bool = False, # True if the one-hot encoded labels have a bit dedicated to the rest class, otherwise False
            
            # Training Properties
            loss_funct : str = 'BCE',
            lr : float = 1e-3,
            weight_decay: float = 0,
            threshold : float = 0.5,
            plot_test_confusion_matrix : bool = False
        ):
        
        self.is_multi_class = multi_label
        self.has_rest_label_bit = has_rest_label_bit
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
        if not self.is_multi_class:
            super()._init_val_metrixs(n_classes)
            return
        
        if self.has_rest_label_bit:
            n_class_w_rest = n_classes
        else:
            n_class_w_rest = n_classes + 1
        
        # Some metrics account for the rest class, if so, increase their labels by 1
        self.val_auc = MultilabelAUROC(num_labels=n_classes, average="macro")
        self.val_acc = MultilabelExactMatch(num_labels=n_class_w_rest, multidim_average='global', threshold=self.threshold)
        self.val_recall_per_class = MultilabelRecall(num_labels=n_class_w_rest,average=None, threshold=self.threshold)
        self.val_precision_per_class = MultilabelPrecision(num_labels=n_class_w_rest,average=None, threshold=self.threshold)
        
        
    def _init_test_metrixs(self, n_classes : tuple[int, int]):
        if not self.is_multi_class:
            super()._init_test_metrixs(n_classes)
            return
        
        if self.has_rest_label_bit:
            n_class_w_rest = n_classes
        else:
            n_class_w_rest = n_classes + 1

        # Some metrics account for the rest class, if so, increase their labels by 1
        self.test_auc = MultilabelAUROC(num_labels=n_classes, average="macro")
        self.test_acc = MultilabelExactMatch(num_labels=n_class_w_rest, multidim_average='global', threshold=self.threshold)
        self.test_recall_per_class = MultilabelRecall(num_labels=n_class_w_rest, average=None, threshold=self.threshold)
        self.test_precision_per_class = MultilabelPrecision(num_labels=n_class_w_rest, average=None, threshold=self.threshold)

        # The rest class should not be counted when preparing the confusion matrix, even if it has its own bit (due to redundancy intoroduced by dedicated bit)
        n_confmatrix_classes = 2**(n_class_w_rest-1) 
        self.test_confmatrix = ConfusionMatrix(task="multiclass", num_classes=n_confmatrix_classes)
        
        
    def update_val_metrics(self, y, y_predict):
        target, prediction = self.get_concrete_y_values(y, y_predict)
        self.val_acc.update(prediction, target)
        self.val_recall_per_class.update(prediction, target)
        self.val_precision_per_class.update(prediction, target)
        
        if self.is_multi_class:
            self.val_auc.update(y_predict, y) 
        else:
            self.val_auc.update(y_predict, target) 


    def update_test_metrixs(self, y, y_predict):
        target, prediction = self.get_concrete_y_values(y, y_predict)
        self.test_acc.update(prediction, target)
        self.test_recall_per_class.update(prediction, target)
        self.test_precision_per_class.update(prediction, target)
        
        if self.is_multi_class:
            self.test_auc.update(y_predict, y) 
        else:
            self.test_auc.update(y_predict, target) 
        
        if self.is_multi_class:
            extened_predictions = self.get_extended_labels(prediction)
            extended_targets = self.get_extended_labels(target)
            self.test_confmatrix.update(extened_predictions, extended_targets)
        else:
            self.test_confmatrix.update(prediction, target)


    # Expresses the on-hot label encoding as a class intiger through binary conversion 
    def get_extended_labels(self, label_encoding: torch.Tensor, drop_first_bit: bool = True):
        if drop_first_bit:
            # The rest class bit represents the remaining bits being 0, this redundancy is an issue when creating the confusion matrix,
            # therefore, drop the rest class bit (index 0)
            label_encoding = label_encoding[:, 1:]
        binary_powers = 2 ** torch.arange(label_encoding.shape[1]).to(label_encoding.device)
        return (label_encoding * binary_powers).sum(dim=1)
    
        
    def show_confusion_matrix(self):
        confmatrix = self.test_confmatrix.compute()
        
        if self.plot_test_confusion_matrix:
            fig, ax = self.test_confmatrix.plot()
            if self.conf_matrix_label_id_map is not None:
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
            
            
    def get_concrete_y_values(self, y, y_predict):
        if self.is_multi_class:
            targets, predictions = self.get_concrete_multiclass_y_values(y, y_predict)
        elif len(y.shape) > 1:
            predictions = y_predict.argmax(dim=1)
            targets = y.argmax(dim=1)
        else:
            predictions = y_predict
            targets = y
            
        return targets, predictions
            
            
    def get_concrete_multiclass_y_values(self, y, y_predict):
        predictions = (y_predict > self.threshold).int()
        
        if self.has_rest_label_bit:
            targets = y
            return targets, predictions
        
        # If there is no bit dedicated to the rest class in the provided labels, 
        # extend the predictions and targets such that they do have a dedicated bit
        true_rest_class_bits = (y == 0).all(dim=1).int()
        predicted_rest_class_bits = (predictions == 0).all(dim=1).int()
        
        targets = torch.cat([true_rest_class_bits.unsqueeze(1), y], dim=1)
        predictions = torch.cat([predicted_rest_class_bits.unsqueeze(1), predictions], dim=1)
        return targets, predictions
        
                