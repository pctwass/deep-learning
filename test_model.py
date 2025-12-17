from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import pytorch_lightning as pl

from CNN_module import CNNModule


def get_dataloaders(batch_size=64):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_dataset = datasets.MNIST(
        root="data", train=True, download=True, transform=transform
    )
    val_dataset = datasets.MNIST(
        root="data", train=False, download=True, transform=transform
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    return train_loader, val_loader


if __name__ == "__main__":
    train_loader, val_loader = get_dataloaders()

    model = CNNModule(spacial_dim=(28,28), num_classes=10)

    trainer = pl.Trainer(
        max_epochs=50,
        accelerator="auto",
        devices="auto"
    )

    trainer.fit(model, train_loader, val_loader)

