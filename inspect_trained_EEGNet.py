import os
import sys
import math
import yaml
import torch
import numpy as np
import pytorch_lightning as pl
import matplotlib.pyplot as plt

from pathlib import Path
from architectures.classification.EEGNet_2D import EEGNet


def main():
    project_dir = '/home/peter/Scripts/deep-learning/'
    architecture = 'EEGNet_2D'
    dataset_key = 'signal/high gamma'
    task = 'lateral_4classes'
    
    date_time_model = '26-03-05-12-08'
    hparam_path = os.path.join(project_dir, 'saved_models', architecture, f"hparams_{task}_{date_time_model}.yaml")
    model_path = os.path.join(project_dir, 'saved_models', architecture, f"model_weights_{task}_{date_time_model}.pt")
                              
    with open(hparam_path, 'r') as f:
        hparams = yaml.load(f, Loader=yaml.FullLoader)
    hparams['plot_test_confusion_matrix'] = True
    model = EEGNet(**hparams)
    model.load_state_dict(torch.load(model_path))
    
    temporal_conv_weights = model.conv1.weight.detach().cpu()    
    spatial_conv_weights = model.conv2.weight.detach().cpu()    
    # seperable_conv_weights = model.conv3.weight.detach().cpu()    
    
    plot_weights(spatial_conv_weights)


def plot_weights(conv_weights):
    weights = conv_weights.numpy()
    weights = np.squeeze(weights) # (filters, channels horizontal, channels vertical)
    weights = np.swapaxes(weights, 1, 2)
    num_filters = weights.shape[0]
    
    n_rows = math.ceil(math.sqrt(num_filters))
    n_cols = math.ceil(num_filters/n_rows)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_rows * 3, n_cols * 5))

    for i in range(num_filters):
        rows_idx = int(i/n_rows)
        col_idx = int(i%n_cols)
        
        # assuming single-channel input
        filt = weights[i, :, :]
        axes[rows_idx, col_idx].imshow(filt, cmap='viridis')
        axes[rows_idx, col_idx].set_title(f"Filter {i}")
        axes[rows_idx, col_idx].axis("off")

    plt.show()


if __name__ == "__main__":
    main()
