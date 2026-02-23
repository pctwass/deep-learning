import os
import sys
import pandas as pd
import pytorch_lightning as pl

from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from lightning.pytorch import loggers as pl_loggers

sys.path.append(str(Path(__file__).resolve().parents[1]))
from dataset_classes.h5_datasets.multi_file_windowed_h5_dataset import MultiFileWindowedH5Dataset
from architectures.windowed.CNN_FC import NNModule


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
    task = 'lateral_4classes'
    workspace_dir = '/home/peter/Documents/NIMBLE/ECoG_preprocessing'
    h5_dir = os.path.join(workspace_dir, 'windowed_labeled')
    
    train_numbers = [495, 130, 465, 250, 316, 236, 258, 78, 222, 70, 234, 374, 266, 260, 134, 487, 432, 74, 24, 270, 555, 226, 
                     152, 254, 274, 232, 156, 379, 42, 82, 502, 381, 262, 369, 542, 504, 272, 64, 27, 114, 276, 510, 158, 481, 
                     252, 139, 377, 166, 244, 485, 21, 549, 172, 326, 512, 174, 220, 86, 120, 516, 540, 514, 256, 242, 39, 264, 
                     90, 142, 30, 508, 33, 538, 530, 122, 320, 278, 483, 534, 314, 47, 124, 522, 150, 532, 536, 66, 479, 547, 
                     436, 528, 308, 170, 60, 118, 36, 68, 424, 469, 520, 304, 144, 164, 168, 526, 506, 106, 306, 524, 312,
                     518, 440, 200, 180, 182]
    val_numbers = [544, 388, 246, 224]
    test_numbers = [551, 392, 248, 238, 230, 126, 490, 240, 322, 268]

    train_loader, val_loader, test_loader = get_dataloaders(train_numbers, val_numbers, test_numbers, h5_dir, batch_size=100)

    model = NNModule(
        spatial_dim=(8,4), 
        n_channels=1,
        window_size=125, 
        out_dim=4, 
        loss_funct='cross_entropy',
        lr=1e-4, 
        track_accuracy=True
    )

    tb_logger = pl_loggers.TensorBoardLogger(save_dir=f"lightning_logs/train/{task}")
    trainer = pl.Trainer(
        max_epochs=250,
        accelerator="auto",
        devices=[2],
        logger=tb_logger
    )
    
    trainer.fit(model, train_loader, val_loader)
    trainer.test(model, dataloaders=test_loader)
    

