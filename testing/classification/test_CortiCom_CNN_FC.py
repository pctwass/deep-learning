import os
import sys
import yaml
import torch
import lightning.pytorch as lp

from pathlib import Path
from datetime import datetime
from torchvision import transforms
from lightning.pytorch import loggers as pl_loggers

sys.path.append(str(Path(__file__).resolve().parents[2]))
from dataset_classes.getters import get_wnd_h5_datasets
from architectures.classification.CNN_FC import CNN_FC
from global_variables import *


transform = transforms.Compose([ 
    # (T, Ch) --> (1, Ch, T)                            
    transforms.Lambda(lambda x: x.T),
    # transforms.Normalize((0.5,), (0.5,))
])


if __name__ == "__main__":
    print("Starting..")
    
    # Info
    architecture = 'CNN_FC'
    task = 'selecteer_rest'
    
    # Continue from checkpoint
    load_from_checkpoint = False
    use_last_checkpoint = True
    checkpoint_version = 30
    
    # Data properties
    dataset_key = 'signal'
    timestamps_key = 'timestamps'
    freq_ranges = ['beta', 'low-gamma', 'high-gamma']
    
    # Test properties
    data_split = (0.7,0.1,0.2) # train - val - test
    batch_size = 5

    h5_dir = '/home/peter/Documents/CortiCom/h5_files/labeled'
    h5_path = os.path.join(h5_dir, f'{task}-all_sessions.h5')

    project_dir = '/home/peter/Scripts/deep-learning/'
    log_folder = os.path.join('lightning_logs', 'test', task)
    model_load_dir = os.path.join(project_dir, 'saved_models', task, architecture)

    # Model paths parameters
    project_dir = '/home/peter/Scripts/deep-learning/'
    if load_from_checkpoint:
        version = 7
        epoch = 65
        step = 486618
    else:
        date_time_model = '26-06-15-17-16'
        
        
    # Load model
    if load_from_checkpoint:
        checkpoint_path = os.path.join(
            project_dir, 'lightning_logs', 'train', task, 'lightning_logs', f'version_{version}', 'checkpoints', f'epoch={epoch}-step={step}.ckpt'
        )
        model = CNN_FC.load_from_checkpoint(checkpoint_path)
    else:
        hparam_path = os.path.join(model_load_dir, f"hparams_{date_time_model}.yaml")
        model_path = os.path.join(model_load_dir, f"model_weights_{date_time_model}.pt")                      
        with open(hparam_path, 'r') as f:
            hparams = yaml.load(f, Loader=yaml.FullLoader)
        del hparams['n_classes']
        del hparams['weight_decay']
        model = CNN_FC(**hparams)
        model.load_state_dict(torch.load(model_path))
    
    
    data_keys = [f'{dataset_key}/{freq_key}' for freq_key in freq_ranges]
    _, _, test_loader = get_wnd_h5_datasets(
        h5_path=h5_path, 
        data_split=data_split,
        batch_size=batch_size,
        data_keys=data_keys,
        shuffle=True,
        transform=transform
    )
    
    tb_logger = pl_loggers.TensorBoardLogger(save_dir=log_folder)
    trainer = lp.Trainer(
        accelerator="auto",
        devices=[0],
        logger=tb_logger
    )
    trainer.test(model, dataloaders=test_loader)
    