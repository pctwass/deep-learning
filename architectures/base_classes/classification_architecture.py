import sys
import matplotlib.pyplot as plt

from pathlib import Path
from torchmetrics import Accuracy, Precision, Recall, AUROC, ConfusionMatrix

sys.path.append(str(Path(__file__).resolve().parents[2]))
from architectures.base_classes.base_architecture import BaseArchitecture
from label_schemes.label_maps import label_map_index


class ClassificationArchitecture(BaseArchitecture):
    def __init__(
            self, 
            task : str,
            
            # Data Properties
            n_classes : int = 1,
            
            # Training Properties
            loss_funct : str = 'MSE',
            lr : float = 1e-3,
            weight_decay: float = 0,
            plot_test_confusion_matrix : bool = False
        ):
        
        super().__init__(loss_funct,lr,weight_decay)
        self.plot_test_confusion_matrix = plot_test_confusion_matrix
        self.resolve_label_maps(task)

        self._init_val_metrixs(n_classes)
        self._init_test_metrixs(n_classes)


    def _init_val_metrixs(self, n_classes : int):
        task = 'multiclass' if n_classes > 1 else 'binary'
        self.val_auc = AUROC(task=task, num_classes=n_classes)

    def _init_test_metrixs(self, n_classes : int):
        task = 'multiclass' if n_classes > 1 else 'binary'
        self.test_acc = Accuracy(task=task, num_classes=n_classes)
        self.test_recall_per_class = Recall(task=task, num_classes=n_classes,average=None)
        self.test_precision_per_class = Precision(task=task, num_classes=n_classes,average=None)
        self.test_auc = AUROC(task=task, num_classes=n_classes)
        self.test_confmatrix = ConfusionMatrix(task=task, num_classes=n_classes)
        

    def update_val_metrics(self, y, y_predict):
        predictions = y_predict.argmax(dim=1)
        acc = (predictions == y).float().mean()
        self.log("val_acc", acc, prog_bar=True)
        self.val_auc.update(y_predict, y.int())
    
    def on_validation_epoch_end(self):
        auc = self.val_auc.compute()
        self.log("val_auc", auc, prog_bar=True)
        self.val_auc.reset()


    def test_step(self, batch, batch_idx):
        x, y = batch
        y_predict = self(x)
        predictions = y_predict.argmax(dim=1)
        self.update_test_metrixs(y, y_predict, predictions)
        return {"preds": predictions, "targets": y}
    
    def update_test_metrixs(self, y, y_predict, predictions):
        self.test_acc.update(predictions, y)
        self.test_recall_per_class.update(predictions, y)
        self.test_precision_per_class.update(predictions, y)
        self.test_auc.update(y_predict, y)
        self.test_confmatrix.update(predictions, y)

    def on_test_epoch_end(self):
        self.publish_test_results()
        self.show_confusion_matrix()


    def publish_test_results(self):
        auc = self.test_auc.compute()
        self.log("test/auc", auc)
        
        accuracy = self.test_acc.compute()
        self.log("test/accuracy", accuracy)
        
        class_recall = self.test_recall_per_class.compute()
        for i, acc in enumerate(class_recall):
            if self.label_id_map is not None:
                class_id = self.label_id_map[i]
                self.log(f"test/recall_{i}_{class_id}", acc)
            else:
                self.log(f"test/recall_{i}", acc)
            
        class_precision = self.test_precision_per_class.compute()
        for i, acc in enumerate(class_precision):
            if self.label_id_map is not None:
                class_id = self.label_id_map[i]
                self.log(f"test/precision_{i}_{class_id}", acc)
            else:
                self.log(f"test/precision_{i}", acc)
        
            
    def show_confusion_matrix(self):
        confmatrix = self.test_confmatrix.compute()
        
        if self.plot_test_confusion_matrix:
            fig, ax = self.test_confmatrix.plot()
            ax.set_xticklabels(self.label_id_map.values(), rotation=45, ha="right") 
            ax.set_yticklabels(self.label_id_map.values())
            plt.show()
        
        print("Confusion Matrix:\n", confmatrix)
        
        
    def resolve_label_maps(self, label_scheme : str):
        if label_scheme in label_map_index:
            self.label_id_map = label_map_index[label_scheme]
        else:
            print(f"Warning: could not find a label map for label scheme {label_scheme}")
            self.label_id_map = None