import sys
import pandas as pd
import torch

from pathlib import Path
from typing import Iterable

sys.path.append(str(Path(__file__).resolve().parents[1]))
from dataset_classes.loadable_dataset import LoadableDataset
from dataset_classes.dataset_enums import LabelType


"""
Creates a Dataset object from a data frame.
Assumed all non-label columns contain feature data

:param df: Data frame from which to create the dataset.
:param label_cols: Columns to be used for labeling.
:param label_type: Specifies what kind of labels are stored in the data frame.
:param transform: Transformation of the data.
"""
class DataFrameDataset(LoadableDataset):
    def __init__(
        self, 
        df: pd.DataFrame, 
        label_cols: Iterable[str], 
        label_type: LabelType = LabelType.Discrete,
        transform = None
    ):
        super().__init__(label_type=label_type)

        columns = list(df.columns)
        feature_cols = [column for column in columns if column not in label_cols]
        self.features = torch.tensor(df[feature_cols].values, dtype=torch.float32)
        self.labels = torch.tensor(df[label_cols].values, dtype=torch.float32)
        self.transform = transform


    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        data = self.features[idx]
        label = self.labels[idx]

        if self.transform:
            data = self.transform(data)

        return data, label