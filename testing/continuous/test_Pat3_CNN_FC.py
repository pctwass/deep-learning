import os
import sys
import yaml
import ast
import torch
import pandas as pd
import pytorch_lightning as pl

from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import transforms
from lightning.pytorch import loggers as pl_loggers

sys.path.append(str(Path(__file__).resolve().parents[2]))
from dataset_classes.h5_datasets.blck_mf_wnd_h5_dataset_v2 import BlockedMultiFileWindowedH5Dataset
from architectures.continuous.CNN_FC import CNN_FC
from global_variables import *


def get_datasets(h5_dir, dataset_key: str, data_split_path: str, data_shape: tuple[int], batch_size: int = 10):
    transform = transforms.Compose([
        # (T, Ch) --> (1, Ch, T)
        transforms.Lambda(lambda x: x.T),
        transforms.Lambda(lambda x: x.reshape(1 , x.shape[0], x.shape[1])),
        # transforms.Normalize((0.5,), (0.5,))
    ])

    print("Loading data..")
    data_split_df = pd.read_csv(data_split_path, converters={"blocks": ast.literal_eval}, header=0, index_col=0)

    val_window_blocks = data_split_df.loc['validation', 'blocks']
    test_window_blocks = data_split_df.loc['test', 'blocks']
    train_window_blocks = data_split_df.loc['train', 'blocks']

    val_dataset = BlockedMultiFileWindowedH5Dataset(
        file_dir=h5_dir, data_shape=data_shape, block_selection=val_window_blocks, data_keys=dataset_key, target_bodypart='Wrist_L', expected_batch_size=batch_size, include_premovement=False, transform=transform
    )
    test_dataset = BlockedMultiFileWindowedH5Dataset(
        file_dir=h5_dir, data_shape=data_shape, block_selection=test_window_blocks, data_keys=dataset_key, target_bodypart='Wrist_L', expected_batch_size=batch_size, include_premovement=False, transform=transform
    )
    train_dataset = BlockedMultiFileWindowedH5Dataset(
        file_dir=h5_dir, data_shape=data_shape, block_selection=train_window_blocks, data_keys=dataset_key, target_bodypart='Wrist_L', expected_batch_size=batch_size, include_premovement=False, transform=transform
    )
    
    # VALIDATION: for checkign if the Datasets work as expected
    data1, labels1, context1 = train_dataset[0]
    data2, labels2, context2 = train_dataset[int(len(train_dataset)/2)]
    data3, labels3, context3 = train_dataset[len(train_dataset)-1]

    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=40)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=40)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, num_workers=40)

    return val_loader, test_loader, train_loader


if __name__ == "__main__":
    print("Starting..")
    load_from_checkpoint = False

    # Info
    architecture = 'CNN_FC'
    task = 'velocity'
    
    # Data properties
    dataset_key = 'signal/high gamma'
    target_bodypart = 'Wrist_L'
    spatial_dim = (8,4)
    window_size = 25
    
    # Network properties
    batch_size = 250
    n_freq_filters = 24
    freq_filter_length = 63
    n_spatial_filters = 16
    n_hidden_fc_connections = 32
    
    # Workspace paths
    workspace_dir = '/home/peter/Documents/NIMBLE/ECoG_preprocessing'
    run_name = f"p_cutoff_o8_window_1o2_stepsize_o4_itter2"
    label_set_dir = os.path.join(workspace_dir, 'windowed_labeled', run_name)
    h5_dir = os.path.join(label_set_dir, task)
    data_split_path = os.path.join(label_set_dir, 'block_split.csv') 

    # Model paths
    project_dir = '/home/peter/Scripts/deep-learning/'
    if load_from_checkpoint:
        version = 14
        epoch = 237
        step = 568106
        checkpoint_path = os.path.join(
            project_dir, 'lightning_logs', 'train', task, 'lightning_logs', f'version_{version}', 'checkpoints', f'epoch={epoch}-step={step}.ckpt'
        )
    else:
        date_time_model = '26-04-24-16-28'
        hparam_path = os.path.join(project_dir, 'saved_models', architecture, f"hparams_{task}_{date_time_model}.yaml")
        model_path = os.path.join(project_dir, 'saved_models', architecture, f"model_weights_{task}_{date_time_model}.pt")

    _, test_loader, _ = get_datasets(
        h5_dir=h5_dir,
        dataset_key=dataset_key,
        data_split_path=data_split_path,
        data_shape=(1,spatial_dim[0]*spatial_dim[1],window_size),
        batch_size=batch_size
    )
        
    if load_from_checkpoint:
        model = CNN_FC.load_from_checkpoint(checkpoint_path)
    else:                      
        with open(hparam_path, 'r') as f:
            hparams = yaml.load(f, Loader=yaml.FullLoader)
        # del hparams['batch_size']
        model = CNN_FC(**hparams)
        model.load_state_dict(torch.load(model_path))
    
    tb_logger = pl_loggers.TensorBoardLogger(save_dir=f"lightning_logs/test/{task}")
    trainer = pl.Trainer(
        accelerator="auto",
        devices=[0],
        logger=tb_logger
    )
    trainer.test(model, dataloaders=test_loader)
    