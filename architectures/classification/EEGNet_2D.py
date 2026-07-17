import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from architectures.base_classes.multilabel_classification_architecture import MultilabelClassificationArchitecture
from architectures.layers.separable_conv import SeparableConv1d


class EEGNet(MultilabelClassificationArchitecture):
    def __init__(
            self, 
            task : str,
            
            # Data Properties
            spatial_dim : tuple[int,int], # H x W
            window_size : int,
            out_dim : int = 1,
            multi_label : bool = True,
            has_rest_label_bit : bool = False, 
            
            # Network Properties
            n_freq_filters : int = 8,
            n_spatial_filters : int = 2,
            freq_kernal_length : int = 63,
            dropout_rate : float = 0.5,
            
            # Training Properties
            loss_funct : str = 'MSE',
            lr : float = 1e-3,
            weight_decay: float = 0,
            classification_threshold : float = 0.5,
            plot_test_confusion_matrix : bool = False
        ):
        try:
            assert freq_kernal_length % 2 != 0
        except AssertionError:
            raise ValueError("ERROR: kernLength must be odd number")
        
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

        self.define_model(
            spatial_dim,
            out_dim,
            window_size,
            n_freq_filters,
            n_spatial_filters,
            freq_kernal_length,
            dropout_rate
        )
        
        
    def define_model(
            self, 
            # Data Properties
            spatial_dim : tuple[int,int], # H x W
            out_dim : int, 
            window_size : int,
            
            # Network Properties
            n_freq_filters : int = 8,
            n_spatial_filters : int = 2,
            freq_kernal_length : int = 63,
            dropout_rate : float = 0.5, # original EEGNet paper: 0.5 for within-subject, 0.25 for cross-subject
    ):
        n_pointwise_filters = n_freq_filters * n_spatial_filters
        
        # --- Block 1 ---
        # - Frequencial Conv -
        # (B, 1, Ch, T) -> (B, Freq, Ch, T)
        # Kernel shape: (1 x kernal_length) -> applies freq filters, retains channels
        self.conv1 = nn.Conv2d(1, n_freq_filters, (1, freq_kernal_length), padding=(0, freq_kernal_length // 2))
        self.bn1 = nn.BatchNorm2d(n_freq_filters)
        
        # - Reshape -
        # (B, Freq, Ch, T) -> (B, Freq, SpW, SpH, T)
        self.reshape1 = lambda x: x.reshape(x.shape[0], n_freq_filters, spatial_dim[0], spatial_dim[1], window_size)
        
        # - Spatial Conv -
        # (B, Freq, SpW, SpH, T) -> (B, PoWi, T // 4)
        # Kernel shape:(SpW x SpH x 1) -> applies spatial filters, retains timepoints
        spatial_kernel_shape = (spatial_dim[0], spatial_dim[1], 1)
        self.conv2 = nn.Conv3d(n_freq_filters, n_pointwise_filters, spatial_kernel_shape, groups=n_freq_filters)
        self.bn2 = nn.BatchNorm3d(n_pointwise_filters)
        self.reshape2 = lambda x: x.reshape(x.shape[0], n_pointwise_filters, window_size) # flatten
        self.avg_pool1 = nn.AvgPool1d(4)
        self.dropout = nn.Dropout(dropout_rate)
        
        # --- Block 2 ---
        # - Seperal Conv -
        # (B, PoWi, T // 4) -> (B, PoWi, T // 32)
        self.conv3 = SeparableConv1d(n_pointwise_filters, n_pointwise_filters, kernel_size=15, padding=7)
        self.bn3 = nn.BatchNorm1d(n_pointwise_filters)
        self.avg_pool2 = nn.AvgPool1d(8)
        # ------------
        
        # --- Classifier ---
        # In: (B, PoWi * T // 32)
        self.fc = nn.Linear(n_pointwise_filters * (window_size // 32), out_dim)
        # ------------
    

    def forward(self, x: torch.Tensor):
        # --- Block 1 ---
        # - Frequencial Conv -
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.dropout(x)
        x = self.reshape1(x)

        # - Spatial Conv -
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.reshape2(x)
        x = self.avg_pool1(x)
        x = self.dropout(x)
        # ---------------

        # --- Block 2 ---
        # - Seperal Conv -
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.avg_pool2(x)
        x = self.dropout(x)
        # ---------------

        x = x.flatten(1)

        # # FC
        x = self.fc(x)
        if self.is_multi_class:
            x = F.sigmoid(x)
        else:
            x = F.softmax(x, dim=1)
            
        return x

