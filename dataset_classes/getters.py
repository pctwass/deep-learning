import sys
import ast
import pandas as pd

from pathlib import Path
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parents[1]))
from dataset_classes.h5_datasets.blck_mf_wnd_h5_dataset_v2 import BlockedMultiFileWindowedH5Dataset
from global_variables import *


def get_blck_mf_wnd_h5_datasets(
        h5_dir: str, data_keys: str, 
        data_shape: tuple[int],
        data_split_path: str = None, 
        batch_size: int = 10, 
        target_bodypart: str = None,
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
        file_dir=h5_dir, data_shape=data_shape, block_selection=val_window_blocks, data_keys=data_keys, target_bodypart=target_bodypart, 
        expected_batch_size=0, include_premovement=include_premovement, transform=transform
    )
    test_dataset = BlockedMultiFileWindowedH5Dataset(
        file_dir=h5_dir, data_shape=data_shape, block_selection=test_window_blocks, data_keys=data_keys, target_bodypart=target_bodypart, 
        expected_batch_size=batch_size, include_premovement=include_premovement, transform=transform
    )
    train_dataset = BlockedMultiFileWindowedH5Dataset(
        file_dir=h5_dir, data_shape=data_shape, block_selection=train_window_blocks, data_keys=data_keys, target_bodypart=target_bodypart, 
        expected_batch_size=batch_size, include_premovement=include_premovement, transform=transform
    )
 
    # VALIDATION: for checkign if the Datasets work as expected
    data1, labels1, context1, _ = train_dataset[0]
    data2, labels2, context2, _ = train_dataset[int(len(train_dataset)/2)]
    data3, labels3, context3, _ = train_dataset[len(train_dataset)-1]
    
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=40)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=40)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, num_workers=40)

    return val_loader, test_loader, train_loader