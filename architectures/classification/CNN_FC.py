import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from architectures.base_classes.multilabel_classification_architecture import MultilabelClassificationArchitecture


class CNN_FC(MultilabelClassificationArchitecture):
    def __init__(
            self, 
            task: str,
            
            # Data Properties
            spatial_dim: tuple[int,int], # H x W
            n_freq_channels: int,
            window_size: int = 25,
            out_dim: int = 1, 
            multi_label: bool = True,
            has_rest_label_bit: bool = False,
            dataset_str: str = None,
            
            # Network properties
            n_freq_filters: int = 8,
            freq_filter_length: int = 63,
            n_spatial_filters: int = 2,
            n_hidden_fc_connections: int = 32,
            dropout_rates: tuple[int] = (0.5,0.5,0.5),
            
            # Training Properties
            loss_funct: str = 'MSE',
            batch_size: int = 10,
            max_epochs: int = 100, 
            lr: float = 1e-3,
            weight_decay: float = 0,
            classification_threshold : float = 0.5,
            plot_test_confusion_matrix : bool = False
        ):
        
        super().__init__(
            task=task,
            out_dim=out_dim,
            multi_label=multi_label,
            has_rest_label_bit=has_rest_label_bit,
            loss_funct=loss_funct,
            lr=lr,
            weight_decay=weight_decay,
            threshold=classification_threshold,
            plot_test_confusion_matrix=plot_test_confusion_matrix
        )

        self.is_multi_label = multi_label
        self.define_model(
            spatial_dim,
            window_size,
            n_freq_channels,
            n_freq_filters,
            freq_filter_length,
            n_spatial_filters,
            n_hidden_fc_connections,
            dropout_rates,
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
        n_hidden_fc_connections : int,
        dropout_rates: tuple[int],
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
        self.dropout1 = nn.Dropout(p=dropout_rates[0])
        # -----

        # (B, Freq*Freq_filters, SpW, SpH, T) -> (B, Freq*Pointwise_filters, T)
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
        self.bn2 = nn.BatchNorm3d(n_freq_channels * n_pointwise_filters)
        self.dropout2 = nn.Dropout(p=dropout_rates[1])
        self.reshape2 = lambda x: torch.flatten(x, 1) # flatten dim 2 (SpW), 3 (SpH), and 4 (T)
        # =======

        # --- Fully connected layers ---
        # (B, Freq*Pointwise_filters * T) -> (B, out_dim)
        self.fc1 = nn.Linear(n_freq_channels * n_pointwise_filters * window_size, n_hidden_fc_connections)
        self.dropout3 = nn.Dropout(p=dropout_rates[2])
        self.fc2 = nn.Linear(n_hidden_fc_connections, out_dim)
        # -------
        

    def forward(self, x: torch.Tensor):
        # -- CNN - Spatial --
        # conv L1
        x = self.reshape1(x)
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout1(x)

        # conv L2
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.reshape2(x)
        # --------------------

        # FC
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout3(x)
        x = self.fc2(x)
        
        if self.is_multi_label:
            x = F.sigmoid(x)
        else:
            x = F.softmax(x, dim=1)
            
        return x

