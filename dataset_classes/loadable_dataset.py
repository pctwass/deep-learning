import pandas as pd
import torch
from typing import Iterable
from torch.utils.data import Dataset
import sys
import ast
import time
import copy
import pandas as pd
import numpy as np

from pathlib import Path
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split

sys.path.append(str(Path(__file__).resolve().parents[1]))
from dataset_classes.dataset_enums import LabelType




"""
Generic Dataset extension class.
Supports creation of data loaders that split the dataset into train, validation, and test sets through the get_loaders() method.

:param label_type: Specifies what kind of labels are stored in the dataset.
:param transform: Names of the splits to be used as keys when providing data_split as a dict to get_loaders(). Should be in the following order: train, validation, test.
"""
class LoadableDataset(Dataset):

    def __init__(self, label_type: LabelType = LabelType.Discrete, split_names: tuple[str] = ['train', 'val', 'test']):
        self.label_type = label_type
        self.split_names = split_names
        super().__init__()


    """
    Creates a set of data loaders that splits the dataset content into training, validation, and test sets.

    :param data_split: determines how to split the dataset between the three resulting data loaders. Can be passed in one of two forms:
        - tuple of floats; proportions of the data to be divided between the resulting sets. Should be in the order: train, validation, test.
        - dictionary of string:int; data samples (by index) to be assigned to a specific set. Keys should match split_names (default: ['train', 'val', 'test']).
    :param batch_size: how many samples per batch to load.
    :do_train_shuffle: if True, shuffles the samples for the train data loader.
    :do_stratify: if True, data is split in a stratisfied fashion to balance class reprsentation among each of the resulting sets
    :worker_count: number of subprocesses to use for data loader per resulting data loader.

    :returns: tuple of data loaders in the following order: train, validation, test.
    """
    def get_loaders(
        self: Dataset,
        data_split: tuple[float]|dict[str,int] = (0.7, 0.1, 0.2), # train - validation - test
        batch_size: int = 1,
        do_train_shuffle: bool = True,
        do_stratify: bool = True,
        worker_count: int = 40
    ) -> tuple[DataLoader]:
        if isinstance(data_split, tuple): 
            train_dataset, val_dataset, test_dataset = self.split_dataset_by_fraction(data_split, do_stratify)
        elif isinstance(data_split, dict) or isinstance(data_split, pd.DataFrame): 
            train_dataset, val_dataset, test_dataset = self.split_dataset_by_assigment(data_split)
        else:
            raise ValueError(f"LoadableDataset.get_loader() does not support a data_split of type {type(data_split)}.")
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=do_train_shuffle, num_workers=worker_count)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=worker_count)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=worker_count)
    
        return train_loader, val_loader, test_loader


    def split_dataset_by_fraction(self, data_split: tuple[float], do_stratify: bool = True) -> tuple[Subset]:
            train_split = data_split[0]
            val_split = data_split[1]
            test_split = data_split[2]
        
            # Split off test from train+val
            if do_stratify and self.label_type.value == LabelType.Discrete.value:
                labels = self.get_labels()
            else: labels = None
            trainval_idx, test_idx = train_test_split(
                range(len(self)),
                test_size=test_split / (train_split + val_split + test_split),
                stratify=labels,
                random_state=42
            )

            # Split off val from train
            if do_stratify and self.label_type.value == LabelType.Discrete.value:
                trainval_labels = [labels[i] for i in trainval_idx]
            else: trainval_labels = None
            train_idx, val_idx = train_test_split(
                trainval_idx,
                test_size=val_split / (train_split + val_split),
                stratify=trainval_labels,
                random_state=42
            )

            train_dataset = Subset(self, train_idx)
            val_dataset   = Subset(self, val_idx)
            test_dataset  = Subset(self, test_idx)
            
            return train_dataset, val_dataset, test_dataset
        
        
    def split_dataset_by_assigment(self, split_assignment: dict[str,list[int]]) -> tuple[Subset]:
        train_dataset = self.get_dataset_split(split_assignment[self.split_names[0]])
        val_dataset = self.get_dataset_split(split_assignment[self.split_names[1]])
        test_dataset = self.get_dataset_split(split_assignment[self.split_names[2]])
        return train_dataset, val_dataset, test_dataset

    def get_dataset_split(self, split_indices: Iterable[int]) -> Subset:
        raise NotImplementedError()