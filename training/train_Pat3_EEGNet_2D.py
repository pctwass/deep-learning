import os
import sys
import yaml
import torch
import pytorch_lightning as pl

from pathlib import Path
from datetime import datetime
from torch.utils.data import DataLoader
from torchvision import transforms
from lightning.pytorch import loggers as pl_loggers

sys.path.append(str(Path(__file__).resolve().parents[1]))
from dataset_classes.h5_datasets.multi_file_windowed_h5_dataset import MultiFileWindowedH5Dataset
from architectures.EEGNet_2D import EEGNet
from global_variables import *


def get_dataloaders(train_numbers, val_numbers, test_numbers, h5_dir, dataset_key: str, batch_size=10):
    transform = transforms.Compose([ 
        # (T, Ch) --> (1, Ch, T)                            
        transforms.Lambda(lambda x: x.T),
        transforms.Lambda(lambda x: x.reshape( 1 , x.shape[0], x.shape[1])),
        # transforms.Normalize((0.5,), (0.5,))
    ])
    
    train_data_paths = [os.path.join(h5_dir, f'preprocessed_trc_{num}.h5') for num in train_numbers]
    val_data_paths = [os.path.join(h5_dir, f'preprocessed_trc_{num}.h5') for num in val_numbers]
    test_data_paths = [os.path.join(h5_dir, f'preprocessed_trc_{num}.h5') for num in test_numbers]

    print("Loading data..")
    train_dataset = MultiFileWindowedH5Dataset(file_paths=train_data_paths, dataset_key=dataset_key, transform=transform) 
    val_dataset = MultiFileWindowedH5Dataset(file_paths=val_data_paths, dataset_key=dataset_key, transform=transform) 
    test_dataset = MultiFileWindowedH5Dataset(file_paths=test_data_paths, dataset_key=dataset_key, transform=transform) 
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=40) 
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=40)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=40)

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    print("Starting..")
    architecture = 'EEGNet_2D'
    dataset_key = 'signal/full'
    task = 'limb_rest'
    
    workspace_dir = '/home/peter/Documents/NIMBLE/ECoG_preprocessing'
    run_name = f"p_cutoff_o8_window_1o2_stepsize_o4"
    h5_dir = os.path.join(workspace_dir, 'windowed_labeled', run_name, task)

    project_dir = '/home/peter/Scripts/deep-learning/'
    model_save_dir = os.path.join(project_dir, 'saved_models', architecture)
    os.makedirs(model_save_dir, exist_ok=True)

    train_loader, val_loader, test_loader = get_dataloaders(
        training_recordings, validation_recordings, test_recordings, 
        h5_dir, 
        dataset_key,
        batch_size=100
    )
    
    model = EEGNet(
        task=task,
        spatial_dim=(8,4), 
        window_size=125, 
        out_dim=2, 
        n_freq_filters = 8,
        n_spatial_filters = 2,
        freq_kernal_length = 63,
        dropout_rate = 0.5,
        loss_funct='cross_entropy',
        lr=5e-4, 
        track_accuracy=True,
        plot_test_confusion_matrix=True
    )

    tb_logger = pl_loggers.TensorBoardLogger(save_dir=f"lightning_logs/train/{task}")
    trainer = pl.Trainer(
        max_epochs=15,
        accelerator="auto",
        devices=[2],
        logger=tb_logger
    )
    
    trainer.fit(model, train_loader, val_loader)
    
    model_save_name = f"model_weights_{task}_{datetime.now().strftime('%y-%m-%d-%H-%M')}.pt"
    hparams_save_name = f"hparams_{task}_{datetime.now().strftime('%y-%m-%d-%H-%M')}.yaml"
    
    torch.save(model.state_dict(), os.path.join(model_save_dir, model_save_name))
    with open(os.path.join(model_save_dir, hparams_save_name), 'w') as f:
        yaml.dump(dict(model.hparams), f)
    
    trainer.test(model, dataloaders=test_loader)
    