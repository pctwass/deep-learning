import sys
import glob
import h5py
import torch
import numpy as np

from pathlib import Path
from torch.utils.data import Dataset

sys.path.append(str(Path(__file__).resolve().parents[2]))
from global_variables import limb_bodyparts
from dataset_classes.dataset_enums import LabelType


# Ensure that this matches the content of the first dimension of the labels
h5_label_targets = limb_bodyparts


"""
Creates a Dataset object from a singular H5-formatted file.

:param file_path: Path to the target H5 file.
:param data_keys: H5 keyword(s) referencing the data.
:param timestamps_key: H5 keyword referencing the timestamps.
:param label_key: H5 keyword referencing the labels.
:param label_type: Specifies what kind of labels are stored in the H5 file. Used when reading labels from the file.
:param label_map: Only used for discrete labels. User-specified mapping for discrete labels.
:param ensure_discrete_labels: **Not yet implemented** Only used for discrete labels. Type-cast numeric labels to string. If a label map is provided, casting is performed afterward.
:param is_end_timestamp_exclusive: If true, when getting a time-based window of data, exclude the datapoint matching the end timestamp; only use data *before* the end timestamp.
:param transform: Transformation of the data.
"""
class MultiFileWindowedH5Dataset(Dataset):
    def __init__(
        self, 
        file_dir: str, 
        data_keys: list[str]|str = 'signal', 
        timestamps_key: str = 'timestamps',
        label_type: LabelType = LabelType.Discrete,
        target_label: str = None,
        filter_NaN_labels: bool = False,
        window_is_exclusive: bool = True, # If True, the end time of the window is concidered exclusive and only timestamps *before* the window end are selected
        transform = None,
    ):
        self._files = []
        self.file_paths = glob.glob(file_dir + "/*.h5")
        self.label_type = label_type
        self.timestamps_key = timestamps_key
        self.target_label = target_label
        self.data_keys = [data_keys] if type(data_keys) == str else data_keys
        self.filter_NaN_labels = filter_NaN_labels
        self.window_is_exclusive = window_is_exclusive
        self.transform = transform if transform else None
        
        if not self.file_paths:
            raise Exception(f"Could not find any h5 files in the provided directory.")
        
        # Precompute lengths of each file
        self.windows_per_file = []
        NaN_label_masks = []
        empty_files = []
        for file_idx, file_path in enumerate(self.file_paths):
            with h5py.File(file_path, "r") as h5_file:
                window_count = len(h5_file['windows'])
                if window_count > 0:
                    self.windows_per_file.append(window_count)
                    if filter_NaN_labels:
                        NaN_label_masks.append(self._get_NaN_label_mask(h5_file))
                else:
                    empty_files.append(file_idx)
        
        # Remove empty files from file_paths
        if empty_files:
            self.file_paths = [file_path for idx, file_path in enumerate(self.file_paths) if idx not in empty_files]
            
        if NaN_label_masks:
            self.NaN_label_mask = np.concat(NaN_label_masks)
        
        # Compute cumulative index ranges
        self.cumulative_lengths = torch.cumsum(torch.tensor(self.windows_per_file), dim=0)

        # Keep file handles per worker
        self._files = [None] * len(self.file_paths)
        
        # Create the virtual indices. 
        # If filter_NaN_labels is True filter entries with NaN labels. 
        self._create_virtual_indices()
        
        
    def _get_NaN_label_mask(self, h5_file):
        labels = h5_file['labels']
        
        match self.label_type.value:
            case LabelType.Discrete.value: 
                NaN_mask = np.isnan(labels)
            
            case LabelType.Continuous.value:
                if self.target_label is not None:
                    labels_x = labels[self.target_label+'_x'][...]
                    labels_y = labels[self.target_label+'_y'][...]
                    labels = np.stack([labels_x, labels_y], axis=0)
                else:
                    label_array = []
                    for target in h5_label_targets:
                        labels_x = labels[f'{target}_x'][...]
                        labels_y = labels[f'{target}_y'][...]
                        label_array.append(np.stack([labels_x, labels_y], axis=0))
                    labels = np.stack(label_array, axis=0)
                
                NaN_mask = np.isnan(labels).any(axis=0)
                    
        return NaN_mask
                    
                    
    def _create_virtual_indices(self):
        virtual_indices = np.array(range(self.cumulative_lengths[-1]))
        
        if self.filter_NaN_labels:
            virtual_indices = virtual_indices[~self.NaN_label_mask]
            
        self.virtual_indices = virtual_indices


    def __len__(self):
        return len(self.virtual_indices)
    
    
    def __del__(self):
        for file in self._files:
            if file is not None:
                file.close()
                

    def _get_file(self, idx):
        if self._files[idx] is None:
            self._files[idx] = h5py.File(self.file_paths[idx], "r")
        return self._files[idx]


    def __getitem__(self, idx):
        idx = self.virtual_indices[idx]
        
        # Determine which file this index belongs to
        file_idx = torch.searchsorted(self.cumulative_lengths, idx, right=True).item()
        
        # Convert global index to local index
        if file_idx == 0:
            local_idx = idx
        else:
            local_idx = idx - self.cumulative_lengths[file_idx - 1]

        h5_file = self._get_file(file_idx)
        window = h5_file['windows'][local_idx]
        label = self._get_label_from_file(h5_file, local_idx)
        
        data = self._get_data_from_file(
            h5_file,
            start_timepoint=window[0],
            end_timepoint=window[1]
        )
        
        return torch.tensor(data).float(), torch.tensor(label)
    
    
    def _get_label_from_file(self, h5_file, local_idx):
        match self.label_type.value:
            case LabelType.Discrete.value: 
                label = h5_file['labels'][local_idx]
            
            case LabelType.Continuous.value:
                label_sets = h5_file['labels']
                
                if self.target_label is not None:
                    label_x = label_sets[f'{self.target_label}_x'][local_idx]
                    label_y = label_sets[f'{self.target_label}_y'][local_idx]
                    label = (label_x,label_y)
                else:
                    label = []
                    for bodypart in h5_label_targets:
                        label_x = label_sets[f'{bodypart}_x'][local_idx]
                        label_y = label_sets[f'{bodypart}_y'][local_idx]
                        label.append((label_x,label_y))
                    
        return label
                
    
    def _get_data_from_file(self, h5_file, start_timepoint: int, end_timepoint: int) -> np.ndarray:
        timestamps = h5_file[self.timestamps_key]
        if not self.window_is_exclusive:
            end_timepoint +=1 
            
        if start_timepoint is not None and end_timepoint is not None:
            data_mask = (timestamps >= start_timepoint) & (timestamps < end_timepoint)
        elif start_timepoint is not None:
            data_mask = timestamps >= start_timepoint
        elif end_timepoint is not None:
            data_mask = timestamps < end_timepoint
        else:
            data_mask = [True] * len(timestamps)
        
        data = []
        for data_key in self.data_keys:
            band_data = h5_file[data_key][data_mask, :]  
            if self.transform:
                    band_data = self.transform(band_data)
            data.append(band_data)
        
        data = np.stack(data, axis=0)      
        return data


    def get_movements(self):
        movements = []
        for file_path in self.file_paths:
            with h5py.File(file_path, "r") as h5_file:
                movements.append(h5_file['movements'][...])
        movements = np.concat(movements, axis=0)
        
        if self.filter_NaN_labels:
            movements = movements[~self.NaN_label_mask]
            
        return movements