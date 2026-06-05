import sys
import time
import numpy as np

from pathlib import Path
from torch.utils.data import Dataset

sys.path.append(str(Path(__file__).resolve().parents[2]))
from dataset_classes.dataset_enums import LabelType


class BaseH5Dataset(Dataset):
    def __init__(
            self,
            data_keys: list[str]|str = 'signal', 
            timestamps_key: str = 'timestamps',
            label_type: LabelType = LabelType.SingleClassLabels,
            target_label: str = None, # Only used when the h5 has multiple effectors
            transform = None
        ):
        
        self.data_keys = [data_keys] if type(data_keys) == str else data_keys
        self.timestamps_key = timestamps_key
        self.label_type = label_type
        self.target_label = target_label
        self.transform = transform
        
        self.effectors = None # used only if label_type is MultiCoordinate
        super().__init__()
    
    
    def _get_data_from_file(self, h5_file, start_timepoint: int, end_timepoint: int) -> np.ndarray:
        s1 = time.perf_counter()
        timestamps = h5_file[self.timestamps_key]

        s2 = time.perf_counter()
        if start_timepoint is not None and end_timepoint is not None:
            data_mask = (timestamps > start_timepoint) & (timestamps <= end_timepoint)
        elif start_timepoint is not None:
            data_mask = timestamps > start_timepoint
        elif end_timepoint is not None:
            data_mask = timestamps <= end_timepoint
        else:
            data_mask = [True] * len(timestamps)

        s3 = time.perf_counter()
        data = []
        for data_key in self.data_keys:
            band_data = h5_file[data_key][data_mask, :]  
            if self.transform:
                band_data = self.transform(band_data)
            data.append(band_data)

        s4 = time.perf_counter()
        data = np.stack(data, axis=0)
        s5 = time.perf_counter()
        
        # print(f"timestamp: {s2-s1} | mask: {s3-s2} | data: {s4-s3} | stack: {s5-s4}")
        return data
    
    
    def _get_label_from_file(self, h5_file, idx):
        match self.label_type.value:
            case LabelType.SingleClassLabels.value: 
                label = h5_file['labels'][idx]
            
            case LabelType.MultiCoordinate.value:
                label_sets = h5_file['labels']
                
                if self.effectors is None:
                    self._get_effectors(label_sets.keys())
                
                if self.target_label is not None:
                    label_x = label_sets[f'{self.target_label}_x'][idx]
                    label_y = label_sets[f'{self.target_label}_y'][idx]
                    label = (label_x,label_y)
                else:
                    label = []
                    for bodypart in self.effectors:
                        label_x = label_sets[f'{bodypart}_x'][idx]
                        label_y = label_sets[f'{bodypart}_y'][idx]
                        label.append((label_x,label_y))
                    
        return label
    
    
    def _set_effectors(self, label_set_names: list[str]):
        effectors = []
        for set_name in label_set_names:
            prefix, suffix = set_name.rsplit("_", 1)
            if suffix in ("x", "y"):
                effectors.append(prefix)
            else:
                effectors.append(set_name)
                
        if self.target_label is not None and self.target_label not in effectors:
            raise Exception(f'Could not find the target label ({self.target_label}) among the effectors.')
                
        self.effectors = set(effectors)
