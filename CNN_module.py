import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import pytorch_lightning as pl


class CNNModule(pl.LightningModule):
    def __init__(
            self, 
            spacial_dim : tuple[int,int], # H x W
            num_classes : int, 
            lr : float = 1e-3
        ):
        super().__init__()
        self.save_hyperparameters()

        # --- CNN layers ---
        # (B, Ch, SpW, SpH) -> (B, 32, SpH-2, SpW)
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=(0,1)) 
        self.bn1 = nn.BatchNorm2d(32)
        self.dropout1 = nn.Dropout(p=0.5)

        # (B, 32, SpW-2, SpH) -> (B, 64, SpH-4, SpW-2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=(0,0))
        self.dropout2 = nn.Dropout(p=0.5)

        # --- Fully connected layers ---
        # (B, 64 * SpH-4 * SpW-2) -> (B, num_classes)
        self.fc1 = nn.Linear(64 * (spacial_dim[0]-4) * (spacial_dim[1]-2), 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        # -- CNN - Spatial --
        # conv L1
        x = F.relu(self.conv1(x))
        x = self.bn1(x)
        x = self.dropout1(x)

        # conv L2
        x = F.relu(self.conv2(x))  # (B, 64, 7, 7)
        x = self.dropout2(x)

        # flatten
        x = torch.flatten(x, 1)
        # --------------------

        # FC
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", acc, prog_bar=True)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)

