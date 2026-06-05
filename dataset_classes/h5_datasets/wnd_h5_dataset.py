import sys
import h5py
import torch
import time
import numpy as np

from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from dataset_classes.h5_datasets.base_h5_dataset import BaseH5Dataset
from dataset_classes.dataset_enums import LabelType


class WindowedH5Dataset(BaseH5Dataset):
    def __init__(
            self, 
            file_path : str, 
            data_keys: list[str]|str = 'signal', 
            timestamps_key: str = 'timestamps',
            label_type: LabelType = LabelType.SingleClassLabels,
            target_label: str = None, # Only used when the h5 has multiple effectors
            transform = None
        ):
        
        super().__init__(
            data_keys, 
            timestamps_key, 
            label_type,
            target_label,
            transform
        )
        
        self.file_path = file_path
        self._init_file()
        self._length = len(self._file['windows'])


    def _init_file(self):
        self._file = h5py.File(self.file_path, "r")


    def __len__(self):
        return self._length
    
    
    def __del__(self):
        self._file.close()
    
    
    def __getitem__(self, idx):
        s1 = time.perf_counter()
        window = self._file['windows'][idx]
        s2 = time.perf_counter()
        label = self._get_label_from_file(self._file, idx)
        s3 = time.perf_counter()
        data = self._get_data_from_file(self._file, window[0], window[1])
        s4 = time.perf_counter()
        _ = torch.tensor(data)
        s5 = time.perf_counter()
        
        # print(f"window: {s1-s2} | label: {s2-s3} | data: {s3-s4} | tensor: {s4-s5}")
        
        return torch.tensor(data), label
    
    
    def get_labels(self):
        return self._file['labels']
                