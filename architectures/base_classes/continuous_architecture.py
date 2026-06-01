import sys
import torch

from pathlib import Path
from statistics import mean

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
            batch_size:int = 10,
            lr: float = 1e-3,
            weight_decay: float = 0,
            
            # Network Properties
            use_blocks: bool = False,
            use_premovements: bool = False,
            has_resetable_hidden_states: bool = False # when True, calls reset hidden_hidden_state() at the start of every epoch or when a batch starts with MOVEMENT_START (default) or BLOCK_START (use_blocks = True)
        ):
        
        super().__init__(loss_funct,lr, weight_decay)
        self.batch_size = batch_size
        self.use_premovements = use_premovements
        self.use_blocks = use_blocks
        self.has_resetable_hidden_states = has_resetable_hidden_states

        self.test_loss = []
        self.test_loss_abs = []
        self.test_cosine_simularities = []
        self.test_correlation_x = []
        self.test_correlation_y = []
        
        
    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        if self.has_resetable_hidden_states:
            self.reset_hidden_states()
        
    def training_step(self, batch, batch_idx):
        try:
            if self.use_blocks:
                batch = self._general_block_step(batch)
            loss = super().training_step(batch, batch_idx)
            if self.is_NaN_tensor(loss): return None
            return loss
        except Exception as ex:
            raise ex

    def log_train_step(self, loss, y, y_predict):
        if not self.is_NaN_tensor(loss):
            self.log("training_loss", loss, prog_bar=False)
        
        
    def validation_step(self, batch, batch_idx):
        try:
            if self.use_blocks:
                batch = self._general_block_step(batch)
            loss = super().validation_step(batch, batch_idx)
            if self.is_NaN_tensor(loss): return None
            return loss
        except Exception as ex:
            raise ex

    def log_val_step(self, loss, y, y_predict):
        if not self.is_NaN_tensor(loss):
            self.log("val_loss", loss, prog_bar=True)
        
        
    def test_step(self, batch, batch_idx):
        if self.use_blocks:
            batch = self._general_block_step(batch)
        data, labels = batch 
        y_predict = self(data)
        self.update_test_metrixs(labels, y_predict)
        return None

    def update_test_metrixs(self, y, y_predict):
        NaN_mask = torch.isnan(y).any(dim=1)
        if NaN_mask.all():
            return
        
        y = y[~NaN_mask]
        y_predict = y_predict[~NaN_mask]
        
        loss = self.loss_funct(y_predict, y)
        if not loss.isnan():
            self.test_loss.append(loss)
            loss = torch.abs(1-loss)
            self.test_loss_abs.append(loss)
        
        cosine_sim = torch.nn.functional.cosine_similarity(y_predict, y, dim=0)
        if not cosine_sim.mean().isnan():
            self.test_cosine_simularities.append(cosine_sim.mean())
        
        pearson_corr_X = torch.corrcoef(torch.stack([y_predict[:,0],y[:,0]]))[0,1]
        if not pearson_corr_X.isnan():
            self.test_correlation_x.append(pearson_corr_X)
        
        pearson_corr_Y = torch.corrcoef(torch.stack([y_predict[:,1],y[:,1]]))[0,1]
        if not pearson_corr_Y.isnan():
            self.test_correlation_y.append(pearson_corr_Y)
            
        
    def publish_test_results(self):
        n_predictions = len(self.test_loss)
        self.log("test/n_predictions", n_predictions, prog_bar=True)
        
        loss = torch.stack(self.test_loss).mean()
        self.log("test/loss", loss, prog_bar=True)
        
        loss_abs = torch.stack(self.test_loss_abs).mean()
        self.log("test/loss_abs", loss_abs, prog_bar=True)
        
        cosine_sim = torch.stack(self.test_cosine_simularities).mean()
        self.log("test/cosine_simularity", cosine_sim, prog_bar=True)
            
        pearson_corr_X = torch.stack(self.test_correlation_x).mean()
        self.log("test/pearson_correlation_x", pearson_corr_X, prog_bar=True)
            
        pearson_corr_Y = torch.stack(self.test_correlation_y).mean()
        self.log("test/pearson_correlation_y", pearson_corr_Y, prog_bar=True)
    

    def _general_block_step(self, batch) -> tuple[torch.tensor]:
        data, labels, context, premovement_data = batch
        
        filler_maks = (context == SampleContext.FILLER.value)
        data = data[~filler_maks]
        labels = labels[~filler_maks]
        
        if self.use_premovements:
            if context[0] == SampleContext.MOVEMENT_START.value or context[0] == SampleContext.BLOCK_START.value:
                self.provide_movement_context(premovement_data)
                
        if self.has_resetable_hidden_states:
            if self.use_blocks and context[0] == SampleContext.BLOCK_START.value:
                self.reset_hidden_states()
                if self.use_premovements:
                    self.provide_movement_context()
                
            elif context[0] == SampleContext.MOVEMENT_START.value:
                self.reset_hidden_states()
                if self.use_premovements:
                    self.provide_movement_context()
        
        return data, labels
        
        
    def reset_hidden_states(self):
        pass
    
    
    def provide_movement_context(self, premovement_data: torch.tensor):
        self(premovement_data) # Show the model the premovement data


    def is_NaN_tensor(self, tensor):
        return torch.isnan(tensor).all()