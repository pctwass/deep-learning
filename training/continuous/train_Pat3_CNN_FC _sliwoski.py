import os
import sys
import yaml
import ast
import torch
import pandas as pd
import pytorch_lightning as pl

from pathlib import Path
from datetime import datetime
from torch.utils.data import DataLoader
from torchvision import transforms
from lightning.pytorch import loggers as pl_loggers

sys.path.append(str(Path(__file__).resolve().parents[2]))
from dataset_classes.h5_datasets.blck_mf_wnd_h5_dataset_v2 import BlockedMultiFileWindowedH5Dataset
from architectures.continuous.CNN_FC_Sliwowski import CNN_FC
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
    # data_split_df['blocks'] = [[blocks[0]] for blocks in data_split_df['blocks']]
    # window_blocks_df = pd.read_csv(window_blocks_path, converters={"window_indices": ast.literal_eval}, dtype={'block_id': int}, header=0, index_col=None)

    val_window_blocks = data_split_df.loc['validation', 'blocks']
    test_window_blocks = data_split_df.loc['test', 'blocks']
    train_window_blocks = data_split_df.loc['train', 'blocks']

    val_dataset = BlockedMultiFileWindowedH5Dataset(
        file_dir=h5_dir, data_shape=data_shape, block_selection=val_window_blocks, data_keys=dataset_key, target_bodypart='Wrist_L', expected_batch_size=0, include_premovement=False, transform=transform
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

    # Info
    architecture = 'CNN_FC_Sliwoski'
    task = 'velocity'
    
    # Data properties
    dataset_key = 'signal/high gamma'
    target_bodypart = 'Wrist_L'
    spatial_dim = (8,4)
    window_size = 25
    
    # Network properties
    batch_size = 100
    n_freq_filters = 24
    freq_filter_length = 63
    n_spatial_filters = 16
    n_hidden_fc_connections = 32

    workspace_dir = '/home/peter/Documents/NIMBLE/ECoG_preprocessing'
    run_name = f"p_cutoff_o8_window_1o2_stepsize_o4_itter2"
    label_set_dir = os.path.join(workspace_dir, 'windowed_labeled', run_name)
    h5_dir = os.path.join(label_set_dir, task)
    data_split_path = os.path.join(label_set_dir, 'block_split.csv')
    window_blocks_path = os.path.join(label_set_dir, 'global_window_blocks.csv')

    project_dir = '/home/peter/Scripts/deep-learning/'
    model_save_dir = os.path.join(project_dir, 'saved_models', architecture)
    os.makedirs(model_save_dir, exist_ok=True)

    val_loader, test_loader, train_loader = get_datasets(
        h5_dir=h5_dir,
        dataset_key=dataset_key,
        data_split_path=data_split_path,
        data_shape=(1,spatial_dim[0]*spatial_dim[1],window_size),
        batch_size=batch_size
    )
    
    model = CNN_FC(
        task=task,
        spatial_dim=spatial_dim,
        n_freq_channels=1,
        window_size=window_size,
        out_dim=2,
        loss_funct='cosine_loss',
        lr=1e-4,
        use_premovements=False,
        use_blocks=False
    )

    tb_logger = pl_loggers.TensorBoardLogger(save_dir=f"lightning_logs/train/{task}")
    trainer = pl.Trainer(
        max_epochs=100,
        accelerator="auto",
        devices=[0],
        logger=tb_logger
    )

    trainer.fit(
        model, 
        train_dataloaders=train_loader, 
        val_dataloaders=val_loader
    )

    model_save_name = f"model_weights_{task}_{datetime.now().strftime('%y-%m-%d-%H-%M')}.pt"
    hparams_save_name = f"hparams_{task}_{datetime.now().strftime('%y-%m-%d-%H-%M')}.yaml"

    torch.save(model.state_dict(), os.path.join(model_save_dir, model_save_name))
    with open(os.path.join(model_save_dir, hparams_save_name), 'w') as f:
        yaml.dump(dict(model.hparams), f)

    trainer.test(model, dataloaders=test_loader)
