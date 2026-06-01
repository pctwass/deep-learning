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
from dataset_classes.getters import get_blck_mf_wnd_h5_datasets
from architectures.continuous.CNN_FC import CNN_FC
from global_variables import *


transform = transforms.Compose([
    # (T, Ch) --> (1, Ch, T)
    transforms.Lambda(lambda x: x.T),
    # transforms.Lambda(lambda x: x.reshape(1 , x.shape[0], x.shape[1])),
    # transforms.Normalize((0.5,), (0.5,))
])


if __name__ == "__main__":
    print("Starting..")
    load_from_checkpoint = False

    # Info
    architecture = 'CNN_FC'
    task = 'velocity'
    
    # Data properties
    dataset_key = 'signal'
    freq_ranges = ['high gamma', 'delta']
    target_bodypart = 'Wrist_R'
    spatial_dim = (8,4)
    neural_window_size = 25
    
    # Workspace paths
    workspace_dir = '/home/peter/Documents/NIMBLE/ECoG_preprocessing'
    run_name = f"p_cutoff_o8_window_1o2_stepsize_o4_itter2"
    label_set_dir = os.path.join(workspace_dir, 'windowed_labeled', run_name)
    h5_dir = os.path.join(label_set_dir, task)
    data_split_path = os.path.join(label_set_dir, f'block_split_{target_bodypart}.csv')

    # Model paths
    project_dir = '/home/peter/Scripts/deep-learning/'
    if load_from_checkpoint:
        version = 7
        epoch = 65
        step = 486618
        checkpoint_path = os.path.join(
            project_dir, 'lightning_logs', 'train', task, 'lightning_logs', f'version_{version}', 'checkpoints', f'epoch={epoch}-step={step}.ckpt'
        )
    else:
        date_time_model = '26-05-22-19-54'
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
    _, test_loader, _ = get_blck_mf_wnd_h5_datasets(
        h5_dir=h5_dir,
        data_keys=data_keys,
        data_shape=(len(freq_ranges),spatial_dim[0]*spatial_dim[1],neural_window_size),
        data_split_path=data_split_path,
        batch_size=model.batch_size,
        target_label=target_bodypart,
        include_premovement=False,
        transform=transform
    )
    
    tb_logger = pl_loggers.TensorBoardLogger(save_dir=f"lightning_logs/test/{task}")
    trainer = lp.Trainer(
        accelerator="auto",
        devices=[0],
        logger=tb_logger
    )
    trainer.test(model, dataloaders=test_loader)
    