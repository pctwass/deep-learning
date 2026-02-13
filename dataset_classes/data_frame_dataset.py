import torch
from torch.utils.data import Dataset


class DataFrameDataset(Dataset):
    def __init__(self, df, label_cols, transform=None):
        columns = list(df.columns)
        feature_cols = [column for column in columns if column not in label_cols]
        self.X = torch.tensor(df[feature_cols].values, dtype=torch.float32)
        self.y = torch.tensor(df[label_cols].values, dtype=torch.float32)
        self.transform = transform

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        X = self.X[idx]
        y = self.y[idx]

        if self.transform:
            X = self.transform(X)

        return X, y