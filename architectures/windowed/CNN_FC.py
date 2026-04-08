import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from architectures.base_classes.classification_architecture import ClassificationArchitecture


class NNModule(ClassificationArchitecture):
    def __init__(
            self, 
            # Data Properties
            spatial_dim : tuple[int,int], # H x W
            n_channels : int,
            window_size : int,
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
            window_size,
            out_dim
        )
        
        
    def define_model(
        self, 
        spatial_dim : tuple[int,int], # H x W
        n_channels : int,
        window_size : int,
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
        # (B, 64 * (SpW-4) * (SpH-2)) -> (B, out_dim)
        self.fc1 = nn.Linear(64 * window_size * (spatial_dim[0]-4) * (spatial_dim[1]-2), 128)
        self.fc2 = nn.Linear(128, out_dim)
        

    def forward(self, x):
        # -- CNN - Spatial --
        cnn_outputs = []
        for i in range(x.size(1)):
            x_partial = x[:,i]
            
            # conv L1
            x_partial = F.relu(self.conv1(x_partial))
            x_partial = self.bn1(x_partial)
            x_partial = self.dropout1(x_partial)

            # conv L2
            x_partial = F.relu(self.conv2(x_partial))
            x_partial = self.dropout2(x_partial)
            
            x_partial = x_partial.unsqueeze(1)
            cnn_outputs.append(x_partial)
        x  = torch.cat(cnn_outputs, dim=1)
        # --------------------

        # flatten
        x = torch.flatten(x, 1)

        # # FC
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

