import os
import sys
import yaml
import ast
import torch
import pandas as pd
import lightning.pytorch as lp

from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import transforms
from lightning.pytorch import loggers as pl_loggers

sys.path.append(str(Path(__file__).resolve().parents[2]))
from dataset_classes.getters import get_mf_wnd_h5_datasets
from architectures.continuous.CNN_FC import CNN_FC
from global_variables import *
from utils import transform_float_to_string
from dataset_classes.dataset_enums import LabelType


transform = transforms.Compose([
    # (T, Ch) --> (1, Ch, T)
    transforms.Lambda(lambda x: x.T),
    # transforms.Lambda(lambda x: x.reshape(1 , x.shape[0], x.shape[1])),
    # transforms.Normalize((0.5,), (0.5,))
])


if __name__ == "__main__":
    print("Starting..")
    load_from_checkpoint = True
    use_last_checkpoint = False         # for loading from checkpoint
    checkpoint_version = 42             # for loading from checkpoint
    date_time_model = '26-05-22-19-54'  # for loading model

    # Info
    architecture = 'CNN_FC'
    task = 'velocity'
    
    # Data properties
    dataset_key = 'signal'
    timestamps_key = 'timestamps_full_band'
    freq_ranges = ['full'] # ['high gamma', 'delta']
    target_bodypart = 'Wrist_R'
    spatial_dim = (8,4)
    neural_window_size = 50
    amplitude_cutoff = 0.5
    
    # Testing properties
    data_split = (0.7,0.1,0.2) # train - val - test
    batch_size = 10
    
    # Velocity labeling properties
    velocity_window_length_ms = 200
    window_step_size_ms = 80
    velocity_properties_str = f'wl_{int(velocity_window_length_ms)}ms-ss_{int(window_step_size_ms)}ms-ac_{transform_float_to_string(amplitude_cutoff)}'

    # Workspace paths
    workspace_dir = '/home/peter/Documents/NIMBLE/ECoG_preprocessing'
    run_name = f"p_cutoff_o8_window_1o2_stepsize_o4_itter2"
    label_set_dir = os.path.join(workspace_dir, 'windowed_labeled', run_name)
    h5_dir = os.path.join(label_set_dir, task, velocity_properties_str)
    
    # Model paths
    project_dir = '/home/peter/Scripts/deep-learning/'
    log_folder = os.path.join('lightning_logs', 'train', task)
    if load_from_checkpoint:
        checkpoint_to_load = 'last' if use_last_checkpoint else 'best'
        checkpoint_path = os.path.join(project_dir, log_folder, 'lightning_logs', f'version_{checkpoint_version}', 'checkpoints', f'{checkpoint_to_load}.ckpt')
        model = CNN_FC.load_from_checkpoint(checkpoint_path)
    else:
        hparam_path = os.path.join(project_dir, 'saved_models', architecture, f"hparams_{task}_{date_time_model}.yaml")
        model_path = os.path.join(project_dir, 'saved_models', architecture, f"model_weights_{task}_{date_time_model}.pt")
        
    if load_from_checkpoint:
        model = CNN_FC.load_from_checkpoint(checkpoint_path)
    else:                      
        with open(hparam_path, 'r') as f:
            hparams = yaml.load(f, Loader=yaml.FullLoader)
        del hparams['has_resetable_hidden_states']
        model = CNN_FC(**hparams)
        model.load_state_dict(torch.load(model_path))
    
    data_keys = [f'{dataset_key}/{freq_key}' for freq_key in freq_ranges]
    _, _, test_loader = get_mf_wnd_h5_datasets(
        h5_dir=h5_dir,
        data_keys=data_keys,
        timestamps_key=timestamps_key,
        data_split=data_split,
        batch_size=batch_size,
        label_type=LabelType.MultiCoordinate,
        target_label=target_bodypart,
        filter_NaN_labels=True,
        shuffle=True,
        transform=transform
    )
    
    tb_logger = pl_loggers.TensorBoardLogger(save_dir=f"lightning_logs/test/{task}")
    trainer = lp.Trainer(
        accelerator="auto",
        devices=[0],
        logger=tb_logger
    )
    trainer.test(model, dataloaders=test_loader)
    