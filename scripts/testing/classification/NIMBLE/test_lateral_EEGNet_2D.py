import os
import sys
import yaml
import torch
import lightning.pytorch as lp

from pathlib import Path
from torchvision import transforms
from lightning.pytorch import loggers as pl_loggers

sys.path.append(str(Path(__file__).resolve().parents[3]))
from dataset_classes.getters import get_mf_wnd_h5_datasets
from architectures.classification.EEGNet_2D import EEGNet
from global_variables import *


transform = transforms.Compose([ 
    # (T, Ch) --> (1, Ch, T)                            
    transforms.Lambda(lambda x: x.T),
    # transforms.Normalize((0.5,), (0.5,))
])


if __name__ == "__main__":
    print("Starting..")
    load_from_checkpoint = True
    use_last_checkpoint = False         # for loading from checkpoint
    checkpoint_version = 3             # for loading from checkpoint
    date_time_model = '26-05-22-19-54'  # for loading model
    
    # Info
    architecture = 'EEGNet_2D'
    task = 'lateral_4classes'
    
    # Data properties
    dataset_key = 'signal'
    timestamps_key = 'timestamps_full_band'
    freq_ranges = ['full']
    spatial_dim = (4,8)
    sample_freq = 250
    window_length_ms = 1000
    window_step_size = 400
    
    # Test properties
    data_split = (0.7,0.1,0.2) # train - val - test
    batch_size = 10

    # Data file locations
    label_set_string = f'wl_{int(window_length_ms)}ms-ss_{int(window_step_size)}ms'
    workspace_dir = '/home/peter/Documents/NIMBLE/ECoG_preprocessing'
    run_name = f"p_cutoff_o8_window_1o2_stepsize_o4_itter2"
    label_set_dir = os.path.join(workspace_dir, 'windowed_labeled', run_name)
    h5_dir = os.path.join(label_set_dir, task, label_set_string)
        
    
    # Model paths
    project_dir = '/home/peter/Scripts/deep-learning/'
    log_folder = os.path.join('lightning_logs', 'train', task)
    if load_from_checkpoint:
        checkpoint_to_load = 'last' if use_last_checkpoint else 'best'
        checkpoint_path = os.path.join(project_dir, log_folder, 'lightning_logs', f'version_{checkpoint_version}', 'checkpoints', f'{checkpoint_to_load}.ckpt')
    else:
        hparam_path = os.path.join(project_dir, 'saved_models', architecture, f"hparams_{task}_{date_time_model}.yaml")
        model_path = os.path.join(project_dir, 'saved_models', architecture, f"model_weights_{task}_{date_time_model}.pt")
        
    # Load model
    if load_from_checkpoint:
        model = EEGNet.load_from_checkpoint(checkpoint_path)
    else:
        with open(hparam_path, 'r') as f:
            hparams = yaml.load(f, Loader=yaml.FullLoader)
        del hparams['n_classes']
        del hparams['weight_decay']
        model = EEGNet(**hparams)
        model.load_state_dict(torch.load(model_path))
    
    data_keys = [f'{dataset_key}/{freq_key}' for freq_key in freq_ranges]
    train_loader, val_loader, test_loader = get_mf_wnd_h5_datasets(
        h5_dir=h5_dir,
        data_keys=data_keys,
        timestamps_key=timestamps_key,
        batch_size=batch_size,
        filter_NaN_labels=False,
        shuffle=True,
        transform=transform
    )
    
    trainer = lp.Trainer(
        accelerator="auto",
        devices=[0],
        logger=None
    )
    trainer.test(model, dataloaders=test_loader)
    