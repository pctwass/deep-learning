import os
import pandas as pd
import pytorch_lightning as pl

from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split

from dataset_classes.h5_datasets.multi_file_windowed_h5_dataset import MultiFileWindowedH5Dataset
from architectures.windowed.CNN_FC import NNModule


def get_dataloaders(test_numbers, batch_size=10):
    transform = transforms.Compose([ 
        transforms.Lambda(lambda x: x.reshape(x.shape[0], 1, 8, 4)),
        # transforms.Normalize((0.5,), (0.5,))
    ])
    
    test_data_paths = [os.path.join(h5_dir, f'preprocessed_trc_{num}.h5') for num in test_numbers]

    print("Loading data..")
    test_dataset = MultiFileWindowedH5Dataset(file_paths=test_data_paths, dataset_key='signal/high gamma', transform=transform) 
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=40)

    return test_loader


if __name__ == "__main__":
    workspace_dir = '/home/peter/Documents/NIMBLE/ECoG_preprocessing'
    h5_dir = os.path.join(workspace_dir, 'windowed_labeled')
    
    test_numbers = [258,490,78,240,222,322,70]
    test_loader = get_dataloaders(test_numbers, batch_size=10)

    trainer = pl.Trainer(
        max_epochs=50,
        accelerator="auto",
        devices=[1]
    )
    
    project_dir = '/home/peter/Scripts/deep-learning/'
    model_path = os.path.join(project_dir, 'lightning_logs/version_41/checkpoints/epoch=6-step=20475.ckpt')
    print(os.path.exists(model_path))
    model = NNModule.load_from_checkpoint(model_path)
    trainer.test(model, dataloaders=test_loader)
    

