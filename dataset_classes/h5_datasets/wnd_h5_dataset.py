import sys
import h5py
import torch
import numpy as np

from pathlib import Path
from typing import Iterable

sys.path.append(str(Path(__file__).resolve().parents[2]))
from dataset_classes.h5_datasets.h5_dataset import H5Dataset
from dataset_classes.dataset_enums import LabelType


"""
Creates a Dataset object from a singular H5-formatted file with timestamped windows.
Windows should be formatted as sets of starting and end timestamps.

:param file_path: Path to the target H5 file.
:param data_key: H5 keyword referencing the windows.
:param data_keys: H5 keyword(s) referencing the data.
:param timestamps_key: H5 keyword referencing the timestamps.
:param label_key: H5 keyword referencing the labels.
:param label_type: Specifies what kind of labels are stored in the H5 file. Used when reading labels from the file.
:param label_map: Only used for discrete labels. User-specified mapping for discrete labels.
:param ensure_discrete_labels: **Not yet implemented** Only used for discrete labels. Type-cast numeric labels to string. If a label map is provided, casting is performed afterward.
:param is_end_timestamp_exclusive: If true, when getting a time-based window of data, exclude the datapoint matching the end timestamp; only use data *before* the end timestamp.
:param skip_None_label_entries: If true, data entries for which the label is None or NaN are ignored and the indices are mapped accordingly.
:param transform: Transformation of the data.
"""
class WindowedH5Dataset(H5Dataset):
    def __init__(
        self,
        file_path : str,
        windows_key: str = 'windows',
        data_keys: Iterable[str]|str = 'signal', 
        timestamps_key: str = 'timestamps',
        label_key: str = 'labels',
        label_type: LabelType = LabelType.Discrete,
        label_map: dict[any,any] = None,
        ensure_discrete_labels: bool = False,
        is_end_timestamp_exclusive: bool = True,
        skip_None_label_entries: bool = False,
        transform = None
    ):
        
        super().__init__(
            file_path=file_path,
            data_keys=data_keys,
            timestamps_key=timestamps_key,
            label_key=label_key,
            label_type=label_type,
            label_map=label_map,
            ensure_discrete_labels=ensure_discrete_labels,
            is_end_timestamp_exclusive=is_end_timestamp_exclusive,
            skip_None_label_entries=skip_None_label_entries,
            transform=transform
        )

        self.windows_key = windows_key


    # Bases the dataset length on the number of windows instead of timestamps (default behaviour)
    def _init_length(self):
        window_count = len(self._file['windows'])
        if self._skip_None_label_entries:
            self._length = min(window_count, len(self._index_map))
        else:
            self._length = self.label_map


    def __getitem__(self, idx) -> tuple[torch.Tensor,any]:
        time_window = self._file['windows'][idx]
        label = self.get_label_from_file(self._file, idx)
        data = self.get_data_from_file(self._file, time_window[0], time_window[1])
        return torch.tensor(data).float(), label
    
    
    def get_data_from_file(self, h5_file: h5py.File, start_timepoint: int, end_timepoint: int) -> np.ndarray:
        timestamps = h5_file[self.timestamps_key]
        if not self.is_end_timestamp_exclusive:
            end_timepoint +=1 

        temporal_mask = self._get_temporal_mask(start_timepoint, end_timepoint, timestamps)

        data = []
        for data_key in self.data_keys:
            data_set = h5_file[data_key][temporal_mask, :] 
            if self.transform:
                data_set = self.transform(data_set)
            data.append(data_set)

        data = np.stack(data, axis=0)
        return data


    def _get_temporal_mask(self, start_timepoint: int, end_timepoint: int, timestamps: Iterable[int]) -> Iterable[bool]:
        if start_timepoint is not None and end_timepoint is not None:
            temporal_mask = (timestamps >= start_timepoint) & (timestamps < end_timepoint)
        elif start_timepoint is not None:
            temporal_mask = timestamps >= start_timepoint
        elif end_timepoint is not None:
            temporal_mask = timestamps < end_timepoint
        else:
            temporal_mask = [True] * len(timestamps)
        return temporal_mask
                