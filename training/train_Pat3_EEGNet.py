import os
import pandas as pd
import pytorch_lightning as pl

from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split

from dataset_classes.h5_datasets.multi_file_windowed_h5_dataset import MultiFileWindowedH5Dataset
from architectures.windowed.CNN_FC import NNModule
from architectures.EEGNet import EEGNet


def get_dataloaders(train_numbers, val_numbers, test_numbers, h5_dir, batch_size=10):
    transform = transforms.Compose([ 
        transforms.Lambda(lambda x: x.reshape(x.shape[0], 1, 8, 4)),
        # transforms.Normalize((0.5,), (0.5,))
    ])
    
    train_data_paths = [os.path.join(h5_dir, f'preprocessed_trc_{num}.h5') for num in train_numbers]
    val_data_paths = [os.path.join(h5_dir, f'preprocessed_trc_{num}.h5') for num in val_numbers]
    test_data_paths = [os.path.join(h5_dir, f'preprocessed_trc_{num}.h5') for num in test_numbers]

    print("Loading data..")
    train_dataset = MultiFileWindowedH5Dataset(file_paths=train_data_paths, dataset_key='signal/high gamma', transform=transform) 
    val_dataset = MultiFileWindowedH5Dataset(file_paths=val_data_paths, dataset_key='signal/high gamma', transform=transform) 
    test_dataset = MultiFileWindowedH5Dataset(file_paths=test_data_paths, dataset_key='signal/high gamma', transform=transform) 
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=40) 
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=40)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=40)

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    workspace_dir = '/home/peter/Documents/NIMBLE/ECoG_preprocessing'
    h5_dir = os.path.join(workspace_dir, 'windowed_labeled')
    
    train_numbers = [495,544,248,551,30,392,246,250,465,64,27,114,86,120]
    val_numbers = [224,316,230,236,126]
    test_numbers = [258,490,78,240,222,322,70]

    train_loader, val_loader, test_loader = get_dataloaders(train_numbers, val_numbers, test_numbers, h5_dir, batch_size=10)

    model = NNModule(
        spacial_dim=(8,4), 
        n_channels=1,
        window_size=125, 
        out_dim=4, 
        loss_funct='cross_entropy',
        lr=1e-4, 
        track_accuracy=True
    )
    
    model = EEGNet(
        spacial_dim=(8,4), 
        n_channels=1,
        window_size=125, 
        out_dim=4, 
        loss_funct='cross_entropy',
        lr=1e-4, 
        track_accuracy=True
    )

    trainer = pl.Trainer(
        max_epochs=5,
        accelerator="auto",
        devices=[2]
    )
    
    trainer.fit(model, train_loader, val_loader)
    trainer.test(model, dataloaders=test_loader)
    

