import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from architectures.base_classes.classification_architecture import ClassificationArchitecture
from architectures.layers.separable_conv import SeparableConv1d


class EEGNet(ClassificationArchitecture):
    def __init__(
            self, 
            task : str,
            
            # Data Properties
            spatial_dim : tuple[int,int], # H x W
            n_channels : int,
            window_size : int,
            out_dim : int = 1, 
            
            # Network Properties
            n_freq_filters : int = 8,
            n_spatial_filters : int = 2,
            kernal_length : int = 63,
            dropout_rate : float = 0.5,
            
            # Training Properties
            loss_funct : str = 'MSE',
            lr : float = 1e-3,
            track_accuracy : bool = False,
        ):
        
        try:
            assert kernal_length % 2 != 0
        except AssertionError:
            raise ValueError("ERROR: kernLength must be odd number")
        
        super().__init__(
            task,
            loss_funct,
            lr,
            track_accuracy
        )

        self.define_model(
            n_channels,
            out_dim,
            window_size,
            n_freq_filters,
            n_spatial_filters,
            kernal_length,
            dropout_rate
        )
        
        
    def define_model(
            self, 
            # Data Properties
            n_channels : int,
            out_dim : int, 
            window_size : int,
            
            # Network Properties
            n_freq_filters : int = 8,
            n_spatial_filters : int = 2,
            kernal_length : int = 63,
            dropout_rate : float = 0.5, # original EEGNet paper: 0.5 for within-subject, 0.25 for cross-subject
    ):
        n_pointwise_filters = n_freq_filters * n_spatial_filters
        
        # In: (B, Chans, Samples, 1)
        # Out: (B, F1, Samples, 1)
        self.conv1 = nn.Conv1d(n_channels, n_freq_filters, kernal_length, padding=(kernal_length // 2))
        self.bn1 = nn.BatchNorm1d(n_freq_filters) # (B, F1, Samples, 1)
        
        # In: (B, F1, Samples, 1)
        # Out: (B, F2, Samples - Chans + 1, 1)
        self.conv2 = nn.Conv1d(n_freq_filters, n_pointwise_filters, n_channels, groups=n_freq_filters)
        self.bn2 = nn.BatchNorm1d(n_pointwise_filters) # (B, F2, Samples - Chans + 1, 1)
        
        # In: (B, F2, Samples - Chans + 1, 1)
        # Out: (B, F2, (Samples - Chans + 1) / 4, 1)
        self.avg_pool = nn.AvgPool1d(4)
        self.dropout = nn.Dropout(dropout_rate)

        # In: (B, F2, (Samples - Chans + 1) / 4, 1)
        # Out: (B, F2, (Samples - Chans + 1) / 4, 1)
        self.conv3 = SeparableConv1d(n_pointwise_filters, n_pointwise_filters, kernel_size=15, padding=7)
        self.bn3 = nn.BatchNorm1d(n_pointwise_filters)
        
        # In: (B, F2, (Samples - Chans + 1) / 4, 1)
        # Out: (B, F2, (Samples - Chans + 1) / 32, 1)
        self.avg_pool2 = nn.AvgPool1d(8)
        
        # In: (B, F2 *  (Samples - Chans + 1) / 32)
        self.fc = nn.Linear(n_pointwise_filters * ((window_size - n_channels + 1) // 32), out_dim)
    

    def forward(self, x: torch.Tensor):
        # Block 1
        y1 = self.conv1(x)
        #print("conv1: ", y1.shape)
        y1 = self.bn1(y1)
        #print("bn1: ", y1.shape)
        y1 = self.conv2(y1)
        #print("conv2", y1.shape)
        y1 = F.relu(self.bn2(y1))
        #print("bn2", y1.shape)
        y1 = self.avg_pool(y1)
        #print("avg_pool", y1.shape)
        y1 = self.dropout(y1)
        #print("dropout", y1.shape)

        # Block 2
        y2 = self.conv3(y1)
        #print("conv3", y2.shape)
        y2 = F.relu(self.bn3(y2))
        #print("bn3", y2.shape)
        y2 = self.avg_pool2(y2)
        #print("avg_pool2", y2.shape)
        y2 = self.dropout(y2)
        #print("dropout", y2.shape)
        y2 = torch.flatten(y2, 1)
        #print("flatten", y2.shape)
        y2 = self.fc(y2)
        #print("fc", y2.shape)

        return y2

