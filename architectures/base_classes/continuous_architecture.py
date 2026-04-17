import sys
import torch

from pathlib import Path
from torchmetrics import PearsonCorrCoef, CosineSimilarity

sys.path.append(str(Path(__file__).resolve().parents[2]))
from architectures.base_classes.base_architecture import BaseArchitecture
from label_schemes.label_maps import *
from dataset_classes.dataset_enums import SampleContext


class ContinuousArchitecture(BaseArchitecture):
    def __init__(
            self, 
            task: str,
            
            # Training Properties
            loss_funct: str = 'cosine_loss',
            lr: float = 1e-3,
            use_premovements: bool = False,
            use_blocks: bool = False
        ):
        
        super().__init__(loss_funct,lr)
        self.use_premovements = use_premovements
        self.use_blocks = use_blocks

        self.test_ground_truth = []
        self.test_predicitons = []
        
        
    def training_step(self, batch, batch_idx):
        batch = self._step_preperation(batch)
        loss = super().training_step(batch, batch_idx)
        if self.is_NaN_tensor(loss): return None
        return loss

    def log_train_step(self, loss, y, y_predict):
        if not self.is_NaN_tensor(loss):
            self.log("training_loss", loss, prog_bar=False)
        
        
    def validation_step(self, batch, batch_idx):
        batch = self._step_preperation(batch)
        loss = super().validation_step(batch, batch_idx)
        if self.is_NaN_tensor(loss): return None
        return loss

    def log_val_step(self, loss, y, y_predict):
        if not self.is_NaN_tensor(loss):
            self.log("val_loss", loss, prog_bar=True)
        
        
    def test_step(self, batch, batch_idx):
        data, labels = self._step_preperation(batch)
        y_predict = self(data)
        loss = self.loss_funct(y_predict, labels)
        self.update_test_metrixs(labels, y_predict)
        return loss

    def update_test_metrixs(self, y, y_predict):
        NaN_mask = torch.isnan(y).any(dim=1)
        if NaN_mask.all():
            return
        
        y = y[~NaN_mask]
        y_predict = y_predict[~NaN_mask]
        
        self.test_ground_truth.append(y)
        self.test_predicitons.append(y_predict)

    def publish_test_results(self):
        y = torch.cat(self.test_ground_truth)
        y_predict = torch.cat(self.test_predicitons)
        
        NaN_mask = torch.isnan(y).any(dim=1)
        if NaN_mask.all(): return
        y = y[~NaN_mask]
        y_predict = y_predict[~NaN_mask]
        
        cosine_sim = torch.nn.functional.cosine_similarity(y_predict, y, dim=0)
        self.log("test/cosine_simularity", cosine_sim.mean(), prog_bar=True)
            
        pearson_corr_R = torch.corrcoef(torch.stack([y_predict[:,0],y[:,0]]))[0,1]
        self.log("test/pearson_correlation_r", pearson_corr_R, prog_bar=True)
            
        pearson_corr_L = torch.corrcoef(torch.stack([y_predict[:,1],y[:,1]]))[0,1]
        self.log("test/pearson_correlation_l", pearson_corr_L, prog_bar=True)
    

    def _step_preperation(self, batch) -> tuple[torch.tensor]:
        data, labels, context = batch
        
        filler_maks = (context == SampleContext.FILLER.value)
        data = data[~filler_maks]
        labels = labels[~filler_maks]
        
        if self.use_premovements:
            if context[0] == SampleContext.MOVEMENT_START.value or context[0] == SampleContext.BLOCK_START.value:
                if self.use_blocks:
                    self.reset_block_state()
                    
                data = data[0]
                premovement_data = data[0]
                self.provide_movement_context(premovement_data)
        
        return data, labels
        
        
    def reset_block_state(self):
        pass
    
    
    def provide_movement_context(self, premovement_data: torch.tensor):
        self(premovement_data) # Show the model the premovement data


    def is_NaN_tensor(self, tensor):
        return torch.isnan(tensor).all()