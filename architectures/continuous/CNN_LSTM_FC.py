import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from architectures.base_classes.continuous_architecture import ContinuousArchitecture


class CNN_LSTM_FC(ContinuousArchitecture):
    def __init__(
            self, 
            task : str,
            
            # Data Properties
            spatial_dim : tuple[int,int], # H x W
            n_freq_channels : int,
            window_size : int = 25,
            out_dim : int = 1, 
            
            # Network properties
            n_freq_filters : int = 8,
            freq_filter_length : int = 63,
            n_spatial_filters : int = 2,
            n_hidden_connections: int = 32,
            
            # Training Properties
            loss_funct: str = 'cosine_loss',
            lr: float = 1e-3,
            weight_decay: float = 0,
            batch_size: int = 100,
            use_premovements: bool = False,
            use_blocks: bool = False
        ):
        
        self.batch_size = batch_size
        super().__init__(
            task,
            loss_funct,
            lr,
            weight_decay,
            use_premovements,
            use_blocks
        )

        self.define_model(
            spatial_dim,
            window_size,
            n_freq_channels,
            n_freq_filters,
            freq_filter_length,
            n_spatial_filters,
            n_hidden_connections,
            out_dim
        )
        
        
    def define_model(
        self, 
        spatial_dim : tuple[int,int], # H x W
        window_size : int,
        n_freq_channels : int,
        n_freq_filters : int,
        freq_filter_length : int,
        n_spatial_filters : int,
        n_hidden_connections : int,
        out_dim : int, 
    ):
        # - Reshape -
        # (B, Freq, Ch, T) -> (B, Freq, SpW, SpH, T)
        self.reshape1 = lambda x: x.reshape(x.shape[0], n_freq_channels, spatial_dim[0], spatial_dim[1], window_size)
        
        # --- CNN layers ---
        # -- Freq filters --
        # (B, Freq, SpW, SpH, T) -> (B, Freq*Freq_filters, SpH, SpW, T)
        # Kernel shape:(1 x 1 x freq_filter_length) -> applies frequency filters per electrode, retains timepoints
        self.conv1 = nn.Conv3d(
            in_channels = n_freq_channels, 
            out_channels = n_freq_channels * n_freq_filters, 
            kernel_size =  (1,1,freq_filter_length), 
            padding = (0,0,int(freq_filter_length/2)),
            groups = n_freq_channels
        ) 
        self.bn1 = nn.BatchNorm3d(n_freq_channels * n_freq_filters)
        self.dropout1 = nn.Dropout(p=0.3)
        # -----

        # (B, Freq * Freq_filters, SpW, SpH, T) -> (B, T, Freq * Pointwise_filters)
        # -- Spatial filters --
        # Kernel shape:(SpW x SpH x 1) -> applies spatial filters on entire grid, retains timepoints
        n_pointwise_filters = n_freq_filters * n_spatial_filters
        self.conv2 = nn.Conv3d(
            in_channels = n_freq_channels * n_freq_filters, 
            out_channels = n_freq_channels * n_pointwise_filters, 
            kernel_size = (spatial_dim[0],spatial_dim[1],1), 
            padding = (0,0,0), 
            groups = n_freq_channels
        ) 
        self.dropout2 = nn.Dropout(p=0.4)
        self.reshape2 = lambda x: x.squeeze((2,3)).transpose(2,1) # squeeze and swap dim 1 and 2; (B, Freq * Pointwise_filters, 1, 1, T) -> (B, T, Freq * Pointwise_filters)
        # =======

        # (B, T, Freq * Pointwise_filters) -> (B, T * n_hidden_connections)
        # -- Recurrent learning --
        self.lstm = nn.LSTM(
            input_size = n_freq_channels * n_pointwise_filters,
            hidden_size = n_hidden_connections,
            batch_first = True,
            # dropout=0.5
        )
        self.lstm_hidden = None
        self.reshape3 = lambda x: torch.flatten(x, 1) # flatten; (B, T, n_hidden_connections) -> (B, T * n_hidden_connections)
        # -------

        # --- Fully connected layers ---
        # (B, T * n_hidden_connections) -> (B, out_dim)
        self.fc1 = nn.Linear(window_size * n_hidden_connections, n_hidden_connections)
        self.fc2 = nn.Linear(n_hidden_connections, out_dim)
        # -------
    
    
    def reset_hidden_states(self):
        self.lstm_hidden = None
        

    def forward(self, x: torch.Tensor):
        # -- CNN - Temporal --
        # conv L1
        x = self.reshape1(x)
        x = self.conv1(x)
        x = F.relu(x)
        x = self.bn1(x)
        x = self.dropout1(x)

        # -- CNN - Spatial --
        # conv L2
        x = self.conv2(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.reshape2(x)

        # LSTM
        if self.lstm_hidden is not None and len(x) < self.lstm_hidden[0].shape[1]:
            n_batches = len(x)
            hidden_state_h = self.lstm_hidden[0][:,-n_batches:,:] 
            hidden_state_c = self.lstm_hidden[1][:,-n_batches:,:] 
            self.lstm_hidden = (hidden_state_h, hidden_state_c)
        
        x, self.lstm_hidden = self.lstm(x, self.lstm_hidden)
        self.lstm_hidden = (self.lstm_hidden[0].detach(), self.lstm_hidden[1].detach())
        x = self.reshape3(x)

        # FC
        x = self.fc1(x)
        x = self.fc2(x)
        return x

