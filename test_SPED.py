import os
from pathlib import Path
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torch
from torchvision import transforms
from sklearn.model_selection import train_test_split

import pytorch_lightning as pl
from architectures.CNN_LSTM_MT import NNModule

class ImageCoordDataset(Dataset):
    def __init__(self, img_dir, labels_df, transform=None):
        self.img_dir = img_dir
        self.labels_df = labels_df
        self.transform = transform

        self.length = len(labels_df)
        self.samples = [ 
            (row['frame_path'], torch.tensor(row[['x','y','z']].values.astype("float32"))) 
            for _, row in self.labels_df.iterrows() 
        ]

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # Get image path
        img_name = self.labels_df.iloc[idx, 0]  # filename column
        img_path = os.path.join(self.img_dir, img_name)
        
        # Load image
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        
        # Get continuous labels (x,y,z)
        coords = self.labels_df.iloc[idx, 1:].values.astype("float32")
        coords = torch.tensor(coords)
        
        return image, coords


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

    train_loader = DataLoader(train_dataset, batch_size=10, shuffle=False, num_workers=127) 
    val_loader = DataLoader(val_dataset, batch_size=10, shuffle=False, num_workers=127)

    return train_loader, val_loader


if __name__ == "__main__":
    recording_name = 'S1A1D1'
    project_folder = Path.cwd()
    labels_df_path = os.path.join(project_folder, f'data/SPED/labels_{recording_name}.csv')
    frames_dir_path = os.path.join(project_folder, f'data/SPED/raw/C1{recording_name}')

    print("==== Starting data loading ====")
    train_loader, val_loader = get_dataloaders(labels_df_path, frames_dir_path)
    print("==== Data loading complete ====")

    model = NNModule(spacial_dim=(8,4), n_channels=3, out_dim=3, mt_length=10, loss_funct='cosine_loss')

    trainer = pl.Trainer(
        max_epochs=5,
        accelerator="gpu",
        devices=[1]
    )

    trainer.fit(model, train_loader, val_loader)

