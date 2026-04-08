import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from architectures.base_classes.classification_architecture import ClassificationArchitecture


class NNModule(ClassificationArchitecture):
    def __init__(
            self, 
            # Data Properties
            spatial_dim : tuple[int,int], # H x W
            n_channels : int,
            out_dim : int = 1, 
            
            # Training Properties
            loss_funct : str = 'MSE',
            lr : float = 1e-3,
            track_accuracy : bool = False,
        ):
        
        super().__init__(
            out_dim,
            loss_funct,
            lr,
            track_accuracy
        )

        self.define_model(
            spatial_dim,
            n_channels,
            out_dim
        )
        
        
    def define_model(
        self, 
        spatial_dim : tuple[int,int], # H x W
        n_channels : int,
        out_dim : int, 
    ):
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
        # (B, 64 * (spatial_dim[0]-4) * (spatial_dim[1]-2)) -> (B, out_dim)
        self.fc1 = nn.Linear(64 * (spatial_dim[0]-4) * (spatial_dim[1]-2), 128)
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

