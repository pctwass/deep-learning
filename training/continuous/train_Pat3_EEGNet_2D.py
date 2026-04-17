import os
import sys
import yaml
import ast
import torch
import pandas as pd
import pytorch_lightning as pl

from pathlib import Path
from datetime import datetime
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from lightning.pytorch import loggers as pl_loggers

sys.path.append(str(Path(__file__).resolve().parents[2]))
from dataset_classes.h5_datasets.blck_mf_wnd_h5_dataset import BlockedMultiFileWindowedH5Dataset
from architectures.continuous.EEGNet_2D import EEGNet
from global_variables import *


def get_dataloaders(h5_dir, dataset_key: str, data_split : tuple[float,float,float] = (.7,.1,.2), batch_size=10):
    transform = transforms.Compose([ 
        # (T, Ch) --> (1, Ch, T)                            
        transforms.Lambda(lambda x: x.T),
        transforms.Lambda(lambda x: x.reshape( 1 , x.shape[0], x.shape[1])),
        # transforms.Normalize((0.5,), (0.5,))
    ])
    
    print("Loading data..")
    dataset = BlockedMultiFileWindowedH5Dataset(file_dir=h5_dir, dataset_key=dataset_key, transform=transform) 
    
    train_size = int(data_split[0] * len(dataset))
    val_size = int(data_split[1] * len(dataset))
    test_size = len(dataset) - train_size - val_size
    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size], generator=generator)
    
    # VALIDATION: for checkign if the Datasets work as expected
    # sample1 = train_dataset[0]
    # sample2 = train_dataset[int(len(train_dataset)/2)]
    # sample3 = train_dataset[len(train_dataset)-1]
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=40) 
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=40)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=40)

    return train_loader, val_loader, test_loader

def get_datasets(h5_dir, dataset_key: str, data_split_path: str, window_blocks_path: str, batch_size=10, target_bodypart: str = None):
    transform = transforms.Compose([ 
        # (T, Ch) --> (1, Ch, T)                            
        transforms.Lambda(lambda x: x.T),
        transforms.Lambda(lambda x: x.reshape( 1 , x.shape[0], x.shape[1])),
        # transforms.Normalize((0.5,), (0.5,))
    ])
    
    print("Loading data..")
    data_split_df = pd.read_csv(data_split_path, converters={"blocks": ast.literal_eval}, header=0, index_col=0)
    # data_split_df['blocks'] = [[blocks[0]] for blocks in data_split_df['blocks']]
    window_blocks_df = pd.read_csv(window_blocks_path, converters={"window_indices": ast.literal_eval}, dtype={'block_id': int}, header=0, index_col=None)
    
    val_window_blocks = window_blocks_df[window_blocks_df['block_id'].isin(data_split_df.loc['validation', 'blocks'])]['window_indices']
    test_window_blocks = window_blocks_df[window_blocks_df['block_id'].isin(data_split_df.loc['test', 'blocks'])]['window_indices']
    train_window_blocks = window_blocks_df[window_blocks_df['block_id'].isin(data_split_df.loc['train', 'blocks'])]['window_indices']
    
    val_dataset = BlockedMultiFileWindowedH5Dataset(file_dir=h5_dir, window_blocks=val_window_blocks, dataset_key=dataset_key, target_bodypart=target_bodypart, transform=transform) 
    test_dataset = BlockedMultiFileWindowedH5Dataset(file_dir=h5_dir, window_blocks=test_window_blocks, dataset_key=dataset_key, target_bodypart=target_bodypart, transform=transform) 
    train_dataset = BlockedMultiFileWindowedH5Dataset(file_dir=h5_dir, window_blocks=train_window_blocks, dataset_key=dataset_key, target_bodypart=target_bodypart, transform=transform) 
    
    block_lengths = {
        'val': val_dataset.windows_per_block,
        'test': test_dataset.windows_per_block,
        'train': train_dataset.windows_per_block,
    }
    
    # VALIDATION: for checkign if the Datasets work as expected
    data1, labels1 = train_dataset[0]
    sample2 = train_dataset[int(len(train_dataset)/2)]
    sample3 = train_dataset[len(train_dataset)-1]
    
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=40)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=40)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=40) 

    return val_loader, test_loader, train_loader, block_lengths


if __name__ == "__main__":
    print("Starting..")
    architecture = 'EEGNet_2D'
    dataset_key = 'signal/high gamma'
    task = 'velocity'
    target_bodypart = 'Wrist_L'
    batch_size = 100
    
    workspace_dir = '/home/peter/Documents/NIMBLE/ECoG_preprocessing'
    run_name = f"p_cutoff_o8_window_1o2_stepsize_o4_itter2"
    label_set_dir = os.path.join(workspace_dir, 'windowed_labeled', run_name)
    h5_dir = os.path.join(label_set_dir, task)
    data_split_path = os.path.join(label_set_dir, 'block_split.csv') 
    window_blocks_path = os.path.join(label_set_dir, 'global_window_blocks.csv') 

    project_dir = '/home/peter/Scripts/deep-learning/'
    model_save_dir = os.path.join(project_dir, 'saved_models', architecture)
    os.makedirs(model_save_dir, exist_ok=True)

    val_loader, test_loader, train_loader, block_lengths = get_datasets(
        h5_dir=h5_dir, 
        dataset_key=dataset_key,
        data_split_path=data_split_path,
        window_blocks_path=window_blocks_path,
        target_bodypart=target_bodypart,
        batch_size=batch_size
    )
    
    model = EEGNet(
        task=task,
        spatial_dim=(8,4), 
        window_size=25, 
        out_dim=2, 
        is_block_design=True,
        block_lengths=block_lengths,
        n_freq_filters = 32,
        n_spatial_filters = 8,
        freq_kernal_length = 63,
        dropout_rate = 0.5,
        loss_funct='cosine_loss',
        lr=1e-3, 
        batch_size=batch_size
    )

    tb_logger = pl_loggers.TensorBoardLogger(save_dir=f"lightning_logs/train/{task}")
    trainer = pl.Trainer(
        max_epochs=10,
        accelerator="auto",
        devices=[0],
        logger=tb_logger
    )
    
    trainer.fit(model, train_loader, val_loader)
    
    model_save_name = f"model_weights_{task}_{datetime.now().strftime('%y-%m-%d-%H-%M')}.pt"
    hparams_save_name = f"hparams_{task}_{datetime.now().strftime('%y-%m-%d-%H-%M')}.yaml"
    
    torch.save(model.state_dict(), os.path.join(model_save_dir, model_save_name))
    with open(os.path.join(model_save_dir, hparams_save_name), 'w') as f:
        yaml.dump(dict(model.hparams), f)
    
    trainer.test(model, dataloaders=test_loader)
    