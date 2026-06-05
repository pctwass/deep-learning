import sys
import ast
import time
import pandas as pd

from pathlib import Path
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split

sys.path.append(str(Path(__file__).resolve().parents[1]))
from dataset_classes.h5_datasets.wnd_h5_dataset import WindowedH5Dataset
from dataset_classes.h5_datasets.mf_wnd_h5_dataset import MultiFileWindowedH5Dataset
from dataset_classes.h5_datasets.blck_mf_wnd_h5_dataset_v2 import BlockedMultiFileWindowedH5Dataset
from dataset_classes.dataset_enums import LabelType
from global_variables import *


def get_wnd_h5_datasets(
        h5_path : str, 
        data_split: tuple[float] = (0.7, 0.1, 0.2), # train - validation - test
        batch_size: int = 10, 
        data_keys: list[str]|str = 'signal', 
        timestamps_key: str = 'timestamps',
        label_type: LabelType = LabelType.SingleClassLabels,
        target_label: str = None, # Only used when the h5 has multiple effectors
        shuffle: bool = True,
        transform = None
    ):

    print("Loading data..")
    dataset = WindowedH5Dataset(
        file_path=h5_path,
        data_keys=data_keys,
        timestamps_key=timestamps_key,
        label_type=label_type,
        target_label=target_label,
        transform=transform
    )     
    
    train_dataset, val_dataset, test_dataset = split_dataset(dataset, data_split, is_classification_data=True)
    
    # VALIDATION: for checking if the datasets work as expected
    start_time = time.perf_counter()
    data1, labels1 = train_dataset[0]
    data2, labels2 = train_dataset[int(len(train_dataset)/2)]
    data3, labels3 = train_dataset[len(train_dataset)-1]
    end_time = time.perf_counter()
    
    print(end_time - start_time)
    
    # Shuffling has already been done prior to the data split
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=40)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=40)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=40)

    return train_loader, val_loader, test_loader


def get_mf_wnd_h5_datasets(
        h5_dir: str, 
        data_split: tuple[float] = (0.7, 0.1, 0.2), # train - validation - test
        batch_size: int = 10,
        data_keys: list[str]|str = 'signal', 
        timestamps_key: str = 'timestamps', 
        label_type: LabelType = LabelType.SingleClassLabels,
        target_label: str = None,
        filter_NaN_labels: bool = True,
        shuffle: bool = True,
        transform = None
    ):
    
    if not shuffle:
        print("Warning: data has not been shuffled. The resulting train-val-test split is likely biased.")
    
    print("Loading data..")

    dataset = MultiFileWindowedH5Dataset(
        file_dir=h5_dir, 
        data_keys=data_keys, 
        timestamps_key=timestamps_key,
        label_type=label_type,
        target_label=target_label, 
        filter_NaN_labels=filter_NaN_labels,
        transform=transform
    )
    
    train_dataset, val_dataset, test_dataset = split_dataset(dataset, data_split, is_classification_data=False)
    
    # VALIDATION: for checking if the datasets work as expected
    data1, labels1 = train_dataset[0]
    data2, labels2 = train_dataset[int(len(train_dataset)/2)]
    data3, labels3 = train_dataset[len(train_dataset)-1]
    
    # Shuffling has already been done prior to the data split
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=40)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=40)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=40)

    return train_loader, val_loader, test_loader


def get_blck_mf_wnd_h5_datasets(
        h5_dir: str, data_keys: str, 
        data_shape: tuple[int],
        data_split_path: str = None, 
        batch_size: int = 10, 
        target_label: str = None,
        include_premovement: bool = False,
        transform = None
    ):
    
    print("Loading data..")

    if data_split_path:
        data_split_df = pd.read_csv(data_split_path, converters={"blocks": ast.literal_eval}, header=0, index_col=0)
        val_window_blocks = data_split_df.loc['validation', 'blocks']
        test_window_blocks = data_split_df.loc['test', 'blocks']
        train_window_blocks = data_split_df.loc['train', 'blocks']
    else: 
        val_window_blocks = test_window_blocks = train_window_blocks = None

    val_dataset = BlockedMultiFileWindowedH5Dataset(
        file_dir=h5_dir, data_shape=data_shape, block_selection=val_window_blocks, data_keys=data_keys, target_label=target_label, 
        expected_batch_size=0, include_premovement=include_premovement, transform=transform
    )
    test_dataset = BlockedMultiFileWindowedH5Dataset(
        file_dir=h5_dir, data_shape=data_shape, block_selection=test_window_blocks, data_keys=data_keys, target_label=target_label, 
        expected_batch_size=batch_size, include_premovement=include_premovement, transform=transform
    )
    train_dataset = BlockedMultiFileWindowedH5Dataset(
        file_dir=h5_dir, data_shape=data_shape, block_selection=train_window_blocks, data_keys=data_keys, target_label=target_label, 
        expected_batch_size=batch_size, include_premovement=include_premovement, transform=transform
    )
 
    # VALIDATION: for checking if the datasets work as expected
    data1, labels1, context1, _ = train_dataset[0]
    data2, labels2, context2, _ = train_dataset[int(len(train_dataset)/2)]
    data3, labels3, context3, _ = train_dataset[len(train_dataset)-1]
    
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=40)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=40)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, num_workers=40)

    return train_loader, val_loader, test_loader


def split_dataset(dataset, data_split: tuple[float], is_classification_data: bool = False):
        val_split = data_split[1]
        test_split = data_split[2]
    
        if is_classification_data:
            labels = dataset.get_labels()
        else: labels = None

        # Split off test from train+val
        trainval_idx, test_idx = train_test_split(
            range(len(dataset)),
            test_size=test_split,
            stratify=labels,
            random_state=42
        )

        if is_classification_data:
            trainval_labels = [labels[i] for i in trainval_idx]
        else: trainval_labels = None

        # Split off val from train
        train_idx, val_idx = train_test_split(
            trainval_idx,
            test_size=val_split / (1 - test_split),
            stratify=trainval_labels,
            random_state=42
        )

        train_dataset = Subset(dataset, train_idx)
        val_dataset   = Subset(dataset, val_idx)
        test_dataset  = Subset(dataset, test_idx)
        
        return train_dataset, val_dataset, test_dataset