import sys
import torch

from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from architectures.base_classes.base_architecture import BaseArchitecture
from label_schemes.label_maps import *


class ContinuousArchitecture(BaseArchitecture):
    def __init__(
            self, 
            task : str,
            
            # Data Properties
            is_block_design : bool = True,
            block_lengths : list[int] = None,
            
            # Training Properties
            loss_funct : str = 'cosine_loss',
            lr : float = 1e-3,
            batch_size : int = 10,
        ):
        
        super().__init__(loss_funct,lr)
        self.batch_size = batch_size

        self.is_block_design = is_block_design
        self.block_lengths = iter(block_lengths)
        self.next_block_start_idx = block_lengths[0] 
        
        
    def training_step(self, batch, batch_idx):
        if self.is_block_design:
            loss = self.run_block_design_step(batch, batch_idx, super().training_step)
        else:
            loss = super().training_step(batch, batch_idx)

        if self.is_NaN_loss(loss): return None
        return loss

    def publish_train_step(self, loss, y, y_predict):
        if not self.is_NaN_loss(loss):
            self.log("training_loss", loss, prog_bar=False)
        
        
    def validation_step(self, batch, batch_idx):
        if self.is_block_design:
            loss = self.run_block_design_step(batch, batch_idx, super().validation_step)
        else:
            loss = super().validation_step(batch, batch_idx)

        if self.is_NaN_loss(loss): return None
        return loss

    def publish_val_step(self, loss, y, y_predict):
        if not self.is_NaN_loss(loss):
            self.log("val_loss", loss, prog_bar=True)
        
        
    def test_step(self, batch, batch_idx):
        if self.is_block_design:
            return self.run_block_design_step(batch, batch_idx, self.test_step_secondary)
        return self.test_step_secondary(batch, batch_idx)

    def test_step_secondary(self, batch, batch_idx):
        if self.is_block_design:
            batch = self.get_block_from_batch(batch)
        
        x, y = batch
        y_predict = self(x)
        loss = self.loss_funct(y_predict, y)
        cosine_sim = -loss + 1
        
        if not self.is_NaN_loss(loss):
            self.log("cosine simularity", cosine_sim, prog_bar=True)
        
        self.update_test_metrixs(y, y_predict)
        return loss
    

    def run_block_design_step(self, batch, batch_idx, step_funciton) -> float:
        first_window_idx = batch_idx * self.batch_size
        last_window_idx = first_window_idx + self.batch_size - 1 

        # The batch belongs entirely to the current block => run the step function as normal
        if last_window_idx < self.next_block_start:
            return step_funciton(batch, batch_idx)
            
        # The batch contains windows the next block => run the step function for both block (if needed) and do whatever the model needs to do when switching blocks
        start_next_block_local_idx = last_window_idx - self.next_block_start_idx
        self.next_block_start_idx += next(self.block_lengths)

        # If start_next_block_local_idx is 0, all windows in the batch are of the next block => switch no next block and run the step function as normal
        if start_next_block_local_idx == 0: 
            self.prepare_for_next_block()
            return step_funciton(batch, batch_idx)
        
        # If the batch has windows of both blocks => run the step function on the windows of the current block -> switch to the next block -> run the step function on the remaining windows
        batch1 = [batch[0][:start_next_block_local_idx],batch[1][:start_next_block_local_idx]]
        batch2 = [batch[0][start_next_block_local_idx:],batch[1][start_next_block_local_idx:]]

        loss = step_funciton(batch1, batch_idx)
        self.prepare_for_next_block()
        _ = step_funciton(batch2, batch_idx) # the loss is (probably) NaN or None at the start of a block (due to the premovement period), so no need to use the returned values
        return loss
        
    
    def prepare_for_next_block(self):
        pass

    def is_NaN_loss(self, loss):
        return not loss or torch.isnan(loss).all()