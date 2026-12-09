import os
import pandas as pd
import pytorch_lightning as pl

from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split

from dataset_classes.data_frame_dataset import DataFrameDataset
from architectures.classification.CNN_LSTM import NNModule


def get_dataloaders(data_path, batch_size=10):
    transform = transforms.Compose([ 
        transforms.Lambda(lambda x: x.reshape(1, 6, 4)),
        transforms.Normalize((0.5,), (0.5,))
    ])

    print("Loading data..")
    data_df = pd.read_csv(data_path, header=0)
    train_df, val_df = train_test_split(data_df, test_size=0.2, random_state=42) 
    train_dataset = DataFrameDataset(df=train_df, label_cols=['x','y'], transform=transform) 
    val_dataset = DataFrameDataset(df=val_df, label_cols=['x','y'], transform=transform) 
    train_dataset[0]

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, num_workers=40) 
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=40)

    return train_loader, val_loader


if __name__ == "__main__":
    data_folder = '/home/peter/Scripts/deep-learning/data/AJILE12'
    data_path = os.path.join(data_folder, f"subject-01_session-7.csv")

    train_loader, val_loader = get_dataloaders(data_path, batch_size=10)

    model = NNModule(
        spatial_dim=(6,4), 
        n_channels=1, 
        out_dim=2, 
        # mt_length=20, 
        loss_funct='cosine_loss',
        lr=3e-5
    )

    trainer = pl.Trainer(
        max_epochs=50,
        accelerator="auto",
        devices=[2],
        gradient_clip_val=0.5
    )

    trainer.fit(model, train_loader, val_loader)

