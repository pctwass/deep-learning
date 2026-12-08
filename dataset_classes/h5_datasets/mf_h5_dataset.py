import sys
import h5py
import torch
import numpy as np

from pathlib import Path
from types import Iterable

sys.path.append(str(Path(__file__).resolve().parents[2]))
from dataset_classes.h5_datasets.h5_dataset import H5Dataset
from dataset_classes.dataset_enums import LabelType


"""
Creates a Dataset object from multiple H5-formatted files.

:param file_paths: Path to the target H5 files.
:param data_keys: H5 keyword(s) referencing the data.
:param timestamps_key: H5 keyword referencing the timestamps.
:param label_key: H5 keyword referencing the labels.
:param label_type: Specifies what kind of labels are stored in the H5 file. Used when reading labels from the file.
:param label_map: Only used for discrete labels. User-specified mapping for discrete labels.
:param ensure_discrete_labels: **Not yet implemented** Only used for discrete labels. Type-cast numeric labels to string. If a label map is provided, casting is performed afterward.
:param is_end_timestamp_exclusive: If true, when getting a time-based window of data, exclude the datapoint matching the end timestamp; only use data *before* the end timestamp.
:param transform: Transformation of the data.
"""
class MultiFileH5Dataset(H5Dataset):
    def __init__(
        self, 
        file_paths: Iterable[str],
        data_keys: Iterable[str]|str = 'signal', 
        timestamps_key: str = 'timestamps',
        label_key: str = 'labels',
        label_type: LabelType = LabelType.Discrete,
        label_map: dict[any,any] = None,
        ensure_discrete_labels: bool = False,
        is_end_timestamp_exclusive: bool = True,
        transform = None
    ):
        
        super().__init__(
            file_path=None,
            data_keys=data_keys,
            timestamps_key=timestamps_key,
            label_key=label_key,
            label_type=label_type,
            label_map=label_map,
            ensure_discrete_labels=ensure_discrete_labels,
            is_end_timestamp_exclusive=is_end_timestamp_exclusive,
            transform=transform
        )

        self.file_paths = file_paths
        # Precompute lengths of each file
        self._init_file_lengths()
        # Compute cumulative index ranges
        self.cumulative_lengths = torch.cumsum(torch.tensor(self.file_lengths), dim=0)
        # Keep file handles per worker
        self._files = [None] * len(file_paths)


    def _init_file_lengths(self):
        self.file_lengths = []
        empty_files = []
        for file_idx, file_path in enumerate(self.file_paths):
            with h5py.File(file_path, "r") as f:
                data_length = len(f[self.dataset_key])
                if data_length > 0:
                    self.file_lengths.append(data_length)
                else:
                    empty_files.append(file_idx)
        
        if empty_files:
            self.file_paths = [file_path for idx, file_path in enumerate(self.file_paths) if idx not in empty_files]


    def __len__(self) -> int:
        return int(self.cumulative_lengths[-1])
    
    def __del__(self):
        for file in self._files:
            if file is not None:
                file.close()

    def __getitem__(self, idx) -> tuple[torch.Tensor,any]:
        h5_file, file_idx = self._get_file_and_f_idx(idx)
        local_idx = self._get_local_data_idx(file_idx, idx)
        data = self._get_data_from_file(h5_file, local_idx)
        label = self._get_label_from_file(h5_file, local_idx)
        return torch.tensor(data), label


    def _get_file_and_f_idx(self, data_idx: int) -> tuple[h5py.File,int]:
        if self._files[data_idx] is None:
            self._files[data_idx] = h5py.File(self.file_paths[data_idx], "r")
    
        file_idx = torch.searchsorted(self.cumulative_lengths, data_idx, right=True).item()
        h5_file = self._files[file_idx]
        return h5_file, file_idx

    
    def _get_local_data_idx(self, file_idx: int, data_idx: int) -> int: 
        if file_idx == 0:
            local_idx = data_idx
        else:
            local_idx = data_idx - self.cumulative_lengths[file_idx - 1]

        return local_idx


