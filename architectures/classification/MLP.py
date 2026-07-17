import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from architectures.base_classes.multilabel_classification_architecture import MultilabelClassificationArchitecture


class MLP(MultilabelClassificationArchitecture):
    def __init__(
            self, 
            task : str,
            
            # Data Properties
            freq_dim: int,
            spatial_dim: tuple[int,int], # H x W
            window_size: int,
            out_dim: int = 1,
            multi_label : bool = True,
            has_rest_label_bit: bool = False,
            
            # Network Properties
            hidden_dim_1: int = 64,
            hidden_dim_2: int = 16,
            
            # Training Properties
            loss_funct : str = 'MSE',
            batch_size: int = 10,
            max_epochs: int = 100, 
            lr : float = 1e-3,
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
            classification_threshold=classification_threshold,
            plot_test_confusion_matrix=plot_test_confusion_matrix
        )

        self.define_model(
            freq_dim,
            spatial_dim,
            out_dim,
            window_size,
            hidden_dim_1,
            hidden_dim_2,
        )
        
        
    def define_model(
            self, 
            
            # Data Properties
            freq_dim: int,
            spatial_dim : tuple[int,int], # H x W
            out_dim : int, 
            window_size : int,
            
            # Network Properties
            hidden_dim_1 : int = 8,
            hidden_dim_2 : int = 8,
    ):
        input_dim = freq_dim * spatial_dim[0] * spatial_dim[1] * window_size
        self.layer1 = nn.Linear(input_dim, hidden_dim_1)
        self.layer2 = nn.Linear(hidden_dim_1, hidden_dim_2)
        self.layer3 = nn.Linear(hidden_dim_2, out_dim)
    

    def forward(self, x: torch.Tensor):
        x = x.reshape(x.shape[0], -1)
        x = self.layer1(x)
        x = F.relu(x)
        x = self.layer2(x)
        x = F.relu(x)
        x = self.layer3(x)
        
        if self.is_multi_class:
            x = F.sigmoid(x)
        else:
            x = F.softmax(x, dim=1)
            
        return x

