import sys
import operator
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
:param windows_key: H5 keyword referencing the windows.
:param label_key: H5 keyword referencing the labels.
:param label_type: Specifies what kind of labels are stored in the H5 file. Used when reading labels from the file.
:param label_map: Only used for discrete labels. User-specified mapping for discrete labels.
:param ensure_discrete_labels: **Not yet implemented** Only used for discrete labels. Type-cast numeric labels to string. If a label map is provided, casting is performed afterward.
:param skip_bad_label_entries: If true, data entries for which the label is None or NaN are ignored and the indices are mapped accordingly.
:param do_include_window_end_stamp: If true, samples that match/are equal to the end timestamp of a window are included in that window, otherwise they are excluded.
:param transform: Transformation of the data.
"""
class WindowedH5Dataset(H5Dataset):
    def __init__(
        self,
        file_path : str,
        data_keys: Iterable[str]|str = 'features', 
        timestamps_key: str = 'timestamps',
        windows_key: str = 'windows',
        label_key: str = 'labels',
        label_type: LabelType = LabelType.Discrete,
        label_map: dict[any,any] = None,
        ensure_discrete_labels: bool = False,
        do_include_window_end_stamp: bool = False,
        skip_bad_label_entries: bool = False,
        transform = None
    ):
        
        self.timestamps_key = timestamps_key
        self.windows_key = windows_key
        self.do_include_window_end_stamp = do_include_window_end_stamp
        super().__init__(
            file_path=file_path,
            data_keys=data_keys,
            label_key=label_key,
            label_type=label_type,
            label_map=label_map,
            ensure_discrete_labels=ensure_discrete_labels,
            skip_bad_label_entries=skip_bad_label_entries,
            transform=transform
        )


    # Bases the dataset length on the number of windows instead of timestamps (default behaviour)
    def _init_length(self):
        window_count = len(self._file[self.windows_key])
        if self.skip_bad_label_entries:
            self._length = min(window_count, len(self._index_map))
        else:
            self._length = window_count


    def __getitem__(self, idx) -> tuple[torch.Tensor,any]:
        if self.skip_bad_label_entries: idx = self._index_map[idx]
        window_start, window_end = self._file[self.windows_key][idx,:2].T
        label = self.get_label_from_file(self._file, idx)
        data = self.get_data_from_file(self._file, window_start, window_end)
        return torch.tensor(data).float(), label
    
    
    def get_data_from_file(self, h5_file: h5py.File, start_timepoint: float|np.ndarray[float], end_timepoint: float|np.ndarray[float]) -> np.ndarray:
        timestamps = h5_file[self.timestamps_key]
        temporal_mask = self._get_temporal_mask(start_timepoint, end_timepoint, timestamps)

        data = []
        for data_key in self.data_keys:
            data_set = h5_file[data_key][temporal_mask] 
            if self.transform:
                data_set = self.transform(data_set)
            data.append(data_set)

        data = np.stack(data, axis=0)
        return data


    def _get_temporal_mask(self, start_timepoint: float|np.ndarray[float], end_timepoint: float|np.ndarray[float], timestamps: Iterable[float]) -> Iterable[bool]:
        # If do_include_window_end_stamp is True, use a <= comparison, otherwise use <
        end_comparitor = operator.le if self.do_include_window_end_stamp else operator.lt
        
        if start_timepoint is not None and end_timepoint is not None:
            if isinstance(start_timepoint, Iterable) and len(start_timepoint) > 1:
                return self._get_multi_window_temporal_mask(start_timepoint, end_timepoint, timestamps, end_comparitor)
            else:
                return (timestamps >= start_timepoint) & (end_comparitor(timestamps,end_timepoint))
        
        if start_timepoint is not None:
            return timestamps >= start_timepoint
        if end_timepoint is not None:
            return end_comparitor(timestamps,end_timepoint)

        return [True] * len(timestamps)


    # Use this method when indexing using a slice or multiple indices, i.e. when multiple windows are indexed at the same time.
    def _get_multi_window_temporal_mask(self, start_timepoints: np.ndarray[float], end_timepoints: np.ndarray[float], timestamps: Iterable[float], end_comparitor: operator) -> Iterable[bool]:
        # For each timestamp ti, store index of the first entry in start_timepoints that is less or equal to (<=) timestamp ti.
        idxs_matching_start_times = np.searchsorted(start_timepoints, timestamps, side='right') - 1
        # Get the end timepoints corresponding to each start timepoint
        upperbound_times = end_timepoints[np.maximum(idxs_matching_start_times, 0)]

        temporal_mask = end_comparitor(timestamps, upperbound_times)

        # Ensure that all entries before the first start time are False
        temporal_mask &=  timestamps >= start_timepoints[0]
        return temporal_mask
                