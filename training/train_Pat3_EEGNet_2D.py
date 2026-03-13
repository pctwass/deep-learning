import os
import sys
import yaml
import torch
import pytorch_lightning as pl

from pathlib import Path
from datetime import datetime
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from lightning.pytorch import loggers as pl_loggers

sys.path.append(str(Path(__file__).resolve().parents[1]))
from dataset_classes.h5_datasets.multi_file_windowed_h5_dataset import MultiFileWindowedH5Dataset
from architectures.EEGNet_2D import EEGNet
from global_variables import *


def get_dataloaders(h5_dir, dataset_key: str, data_split : tuple[float,float,float] = (.7,.1,.2), batch_size=10):
    transform = transforms.Compose([ 
        # (T, Ch) --> (1, Ch, T)                            
        transforms.Lambda(lambda x: x.T),
        transforms.Lambda(lambda x: x.reshape( 1 , x.shape[0], x.shape[1])),
        # transforms.Normalize((0.5,), (0.5,))
    ])
    
    print("Loading data..")
    dataset = MultiFileWindowedH5Dataset(file_dir=h5_dir, dataset_key=dataset_key, transform=transform) 
    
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


if __name__ == "__main__":
    print("Starting..")
    architecture = 'EEGNet_2D'
    dataset_key = 'signal/high gamma'
    task = 'lateral_4classes'
    
    workspace_dir = '/home/peter/Documents/NIMBLE/ECoG_preprocessing'
    run_name = f"p_cutoff_o8_window_1o2_stepsize_o4"
    h5_dir = os.path.join(workspace_dir, 'windowed_labeled', run_name, task)

    project_dir = '/home/peter/Scripts/deep-learning/'
    model_save_dir = os.path.join(project_dir, 'saved_models', architecture)
    os.makedirs(model_save_dir, exist_ok=True)

    train_loader, val_loader, test_loader = get_dataloaders(
        h5_dir, 
        dataset_key,
        batch_size=100
    )
    
    model = EEGNet(
        task=task,
        multi_label=True,
        spatial_dim=(8,4), 
        window_size=125, 
        out_dim=3, 
        n_freq_filters = 32,
        n_spatial_filters = 8,
        freq_kernal_length = 63,
        dropout_rate = 0.5,
        loss_funct='BCE',
        lr=5e-4, 
        track_val_metrics=True,
        plot_test_confusion_matrix=True
    )

    tb_logger = pl_loggers.TensorBoardLogger(save_dir=f"lightning_logs/train/{task}")
    trainer = pl.Trainer(
        max_epochs=100,
        accelerator="auto",
        devices=[3],
        logger=tb_logger
    )
    
    trainer.fit(model, train_loader, val_loader)
    
    model_save_name = f"model_weights_{task}_{datetime.now().strftime('%y-%m-%d-%H-%M')}.pt"
    hparams_save_name = f"hparams_{task}_{datetime.now().strftime('%y-%m-%d-%H-%M')}.yaml"
    
    torch.save(model.state_dict(), os.path.join(model_save_dir, model_save_name))
    with open(os.path.join(model_save_dir, hparams_save_name), 'w') as f:
        yaml.dump(dict(model.hparams), f)
    
    trainer.test(model, dataloaders=test_loader)
    