import torch
import torch.nn as nn
import torch.nn.functional as F

import pytorch_lightning as pl


class NNModule(pl.LightningModule):
    def __init__(
            self, 
            spacial_dim : tuple[int,int], # H x W
            n_channels : int,
            out_dim : int, 
            loss_funct : str = 'MSE',
            lr : float = 1e-3,
            track_accuracy : bool = False
        ):
        super().__init__()
        self.hparams.lr = lr
        self.save_hyperparameters()
        self.track_accuracy = track_accuracy

        match loss_funct:
            case 'MSE': self.loss_funct = nn.MSELoss()
            case 'cross_entropy': self.loss_funct = F.cross_entropy

        # --- CNN layers ---
        # (B, Ch, SpW, SpH) -> (B, 32, SpH-2, SpW)
        self.conv1 = nn.Conv2d(n_channels, 32, kernel_size=3, padding=(0,1)) 
        self.bn1 = nn.BatchNorm2d(32)
        self.dropout1 = nn.Dropout(p=0.5)

        # (B, 32, SpW-2, SpH) -> (B, 64, SpH-4, SpW-2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=(0,0))
        self.dropout2 = nn.Dropout(p=0.5)
        # ------------

        # --- Fully connected layers ---
        # (B, 64 * (spacial_dim[0]-4) * (spacial_dim[1]-2)) -> (B, out_dim)
        self.fc1 = nn.Linear(64 * (spacial_dim[0]-4) * (spacial_dim[1]-2), 128)
        self.fc2 = nn.Linear(128, out_dim)

    def forward(self, x):
        # -- CNN - Spatial --
        # conv L1
        x = F.relu(self.conv1(x))
        x = self.bn1(x)
        x = self.dropout1(x)

        # conv L2
        x = F.relu(self.conv2(x))
        x = self.dropout2(x)
        # --------------------

        # flatten
        x = torch.flatten(x, 1)

        # # FC
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_predict = self(x)
        loss = self.loss_funct(y_predict, y)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_predict = self(x)
        loss = self.loss_funct(y_predict, y)
        self.log("val_loss", loss, prog_bar=True)

        if self.track_accuracy:
            acc = (y_predict.argmax(dim=1) == y).float().mean()
            self.log("val_acc", acc, prog_bar=True)

        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)

