import os
import sys
import pandas as pd
import pytorch_lightning as pl

from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split

sys.path.append(str(Path(__file__).resolve().parents[1]))
from dataset_classes.image_coordinate_dataset import ImageCoordDataset
from architectures.classification.CNN_LSTM import NNModule


def get_dataloaders(labels_df_path, frames_dir_path, batch_size=64):
    transform = transforms.Compose([ 
        transforms.Resize((8, 4)), # resize for consistency 
        transforms.ToTensor(), # convert to tensor 
        transforms.Normalize((0.5,), (0.5,))
        # transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5]) # normalize 
    ])

    label_df = pd.read_csv(labels_df_path, header=0)
    train_labes_df, val_labels_df = train_test_split(label_df, test_size=0.2, random_state=42) 

    print("Loading training data..")
    train_dataset = ImageCoordDataset(img_dir=frames_dir_path, labels_df=train_labes_df, transform=transform) 
    print("Loading validation data..")
    val_dataset = ImageCoordDataset(img_dir=frames_dir_path, labels_df=val_labels_df, transform=transform) 

    train_loader = DataLoader(train_dataset, batch_size=10, shuffle=False, num_workers=0) 
    val_loader = DataLoader(val_dataset, batch_size=10, shuffle=False, num_workers=0)

    return train_loader, val_loader


if __name__ == "__main__":
    recording_name = 'S1A1D1'
    project_folder = Path.cwd()
    labels_df_path = os.path.join(project_folder, f'data/SPED/labels_{recording_name}.csv')
    frames_dir_path = os.path.join(project_folder, f'data/SPED/raw/C1{recording_name}')

    print("==== Starting data loading ====")
    train_loader, val_loader = get_dataloaders(labels_df_path, frames_dir_path)
    print("==== Data loading complete ====")

    model = NNModule(spatial_dim=(8,4), n_channels=3, out_dim=3, loss_funct='cosine_loss')
    # model = NNModule(spatial_dim=(8,4), n_channels=3, out_dim=3, mt_length=10, loss_funct='cosine_loss')

    trainer = pl.Trainer(
        max_epochs=50,
        accelerator="gpu",
        devices=[0]
    )

    trainer.fit(model, train_loader, val_loader)

