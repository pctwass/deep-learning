import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from architectures.base_classes.continuous_architecture import ContinuousArchitecture


class CNN_FC(ContinuousArchitecture):
    def __init__(
            self, 
            task : str,
            
            # Data Properties
            spatial_dim : tuple[int,int], # H x W
            n_freq_channels : int,
            window_size : int = 25,
            out_dim : int = 1, 
            
            # Training Properties
            loss_funct: str = 'cosine_loss',
            lr: float = 1e-3,
            use_premovements: bool = False,
            use_blocks: bool = False
        ):
        
        super().__init__(
            task,
            loss_funct,
            lr,
            use_premovements,
            use_blocks
        )

        self.define_model(
            spatial_dim,
            window_size,
            n_freq_channels,
            out_dim
        )
        
        
    def define_model(
        self, 
        spatial_dim : tuple[int,int], # H x W
        window_size : int,
        n_freq_channels : int,
        out_dim : int, 
    ):
        # - Reshape -
        # (B, Freq, Ch, T) -> (B, Freq, SpW, SpH, T)
        self.reshape1 = lambda x: x.reshape(x.shape[0], n_freq_channels, spatial_dim[0], spatial_dim[1], window_size)
        
        # --- CNN layers ---
        # (B, Freq, SpW, SpH, T) -> (B, Freq*32, SpH-2, SpW, T)
        self.conv1 = nn.Conv3d(
            in_channels = n_freq_channels, 
            out_channels = n_freq_channels * 32, 
            kernel_size = (3,3,1), 
            padding = (0,1,0), 
            groups = n_freq_channels
        ) 
        self.bn1 = nn.BatchNorm3d(n_freq_channels*32)
        self.dropout1 = nn.Dropout(p=0.5)

        # (B, F*32, SpW-2, SpH) -> (B, F*64, SpH-4, SpW-2)
        self.conv2 = nn.Conv3d(
            in_channels = n_freq_channels * 32, 
            out_channels = n_freq_channels * 64, 
            kernel_size = (3,3,1), 
            padding = (0,0,0), 
            groups = n_freq_channels
        ) 
        self.dropout2 = nn.Dropout(p=0.5)
        # ------------

        # --- Fully connected layers ---
        # (B, F * 64 * (spatial_dim[0]-4) * (spatial_dim[1]-2) * T) -> (B, out_dim)
        self.fc1 = nn.Linear(n_freq_channels * 64 * (spatial_dim[0]-4) * (spatial_dim[1]-2) * window_size, 32)
        self.fc2 = nn.Linear(32, out_dim)
        
    

    def forward(self, x: torch.Tensor):
        # -- CNN - Spatial --
        # conv L1
        x = self.reshape1(x)
        x = self.conv1(x)
        x = F.relu(x)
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

