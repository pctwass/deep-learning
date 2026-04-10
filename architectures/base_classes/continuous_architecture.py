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
            block_lengths : list[int]
            
            # Training Properties
            loss_funct : str = 'cosine_loss',
            lr : float = 1e-3,
        ):
        
        super().__init__(loss_funct,lr)
        self.is_block_design = is_block_design
        self.block_lengths = iter(block_lengths)
        self.next_block_start_idx = block_lengths[0] 
        
        
    def training_step(self, batch, batch_idx):
        if self.is_block_design:
            batch = self.get_block_from_batch(batch)

        loss = super().training_step(batch, batch_idx)
        if self.is_NaN_loss(loss): return None
        return loss

    def publish_train_step(self, loss, y, y_predict):
        if not self.is_NaN_loss(loss):
            self.log("training_loss", loss, prog_bar=False)
        
        
    def validation_step(self, batch, batch_idx):
        if self.is_block_design:
            first_window_idx = batch_idx * batch_size
            last_window_idx = first_window_idx + batch_size - 1 

            if last_window_idx >= self.next_block_start:
                start_next_block_local_idx = last_window_idx - self.next_block_start_idx
                self.next_block_start_idx += next(self.block_lengths)

                if start_next_block_local_idx == 0: # if 0, the entire batch belongs to the next block
                    # reset state
                else:
                    batch1 = [batch[0][:start_next_block_local_idx],batch[1][:start_next_block_local_idx]]
                    batch2 = [batch[0][start_next_block_local_idx:],batch[1][start_next_block_local_idx:]]

                    loss = super().validation_step(batch1, batch_idx)
                    # reset internal state
                    _ = super().validation_step(batch2, batch_idx) # the loss is (probably) NaN at the start of a block regardless, due to the premovement period
                    if self.is_NaN_loss(loss): return None

            batch = self.get_block_from_batch(batch)

        loss = super().validation_step(batch, batch_idx)
        if self.is_NaN_loss(loss): return None
        return loss

    def publish_val_step(self, loss, y, y_predict):
        if not self.is_NaN_loss(loss):
            self.log("val_loss", loss, prog_bar=True)
        
        
    def test_step(self, batch, batch_idx):
        if self.is_block_design:
            batch = self.get_block_from_batch(batch)
        return super().test_step(batch, batch_idx)
        

    def test_step(self, batch, batch_idx):
        if self.is_block_design:
            batch = self.get_block_from_batch(batch)
        
        x, y = batch
        y_predict = self(x)
        loss = self.loss_funct(y_predict, y)
        cosine_sim = -loss + 1
        
        if not self.is_NaN_loss(loss):
            self.log("cosine simularity", cosine_sim, prog_bar=True)
        
        self.update_test_metrixs(y, y_predict)
        return y_predict, y
            
            
    def get_block_from_batch(self, batch):
        data, labels = batch
        if len(data) > 1:
            self.log("Received a batch of size greater than 1. When using block design, set the batch size to 1 to avoid data loss.") 
        return [data[0], labels[0]]
    

    def is_NaN_loss(self, loss):
        return not loss or torch.isnan(loss).all()
            