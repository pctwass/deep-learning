import os
import torch
from PIL import Image
from torch.utils.data import Dataset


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