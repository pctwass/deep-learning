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
:param do_squeeze_single_sample_window: If true, whenever a window contains only one sample (window size = 1), simplify the output shape by removing the window dimension.
:param transform: Transformation of the data.
"""
class WindowedH5Dataset(H5Dataset):
    WINDOW_AXIS = 1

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
        skip_bad_label_entries: bool = False,
        do_include_window_end_stamp: bool = False,
        do_squeeze_single_sample_window: bool = True,
        transform = None
    ):
        
        self.timestamps_key = timestamps_key
        self.windows_key = windows_key
        self.do_include_window_end_stamp = do_include_window_end_stamp
        self.do_squeeze_single_sample_window = do_squeeze_single_sample_window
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
        start_timepoints, end_timepoints = self._file[self.windows_key][idx,:2].T
        label = self.get_label_from_file(self._file, idx)
        data = self.get_data_from_file(self._file, start_timepoints, end_timepoints)
        data = self._shape_data(data)
        return torch.tensor(data).float(), label
    
    
    def get_data_from_file(self, h5_file: h5py.File, start_timepoints: float|np.ndarray[float], end_timepoints: float|np.ndarray[float]) -> np.ndarray:
        timestamps = h5_file[self.timestamps_key]

        if isinstance(start_timepoints, Iterable):
            data = []
            for start_timepoint, end_timepoint in zip(start_timepoints, end_timepoints):
                data.append(self.get_window_data_from_file(h5_file, start_timepoint, end_timepoint, timestamps))
            data = np.stack(data, axis=0)
        else:
            data = self.get_window_data_from_file(h5_file, start_timepoints, end_timepoints, timestamps)

        return data


    def get_window_data_from_file(self, h5_file: h5py.File, start_timepoint: float, end_timepoint: float, timestamps: Iterable[float]) -> np.ndarray:
        temporal_mask = self._get_temporal_mask(start_timepoint, end_timepoint, timestamps)

        window_data = []
        for data_key in self.data_keys:
            data_set = h5_file[data_key][temporal_mask] 
            if self.transform:
                data_set = self.transform(data_set)
            window_data.append(data_set)

        return np.stack(window_data, axis=0)


    def _shape_data(self, data: np.ndarray) -> np.ndarray:
        is_idx_slice = data.shape[0] > 1
        if is_idx_slice: 
            squeezable_axis = 1 
            window_axis = self.WINDOW_AXIS +1
        else: 
            squeezable_axis = 0
            window_axis = self.WINDOW_AXIS

        if self.do_squeeze_single_sample_window and data.shape[window_axis] == 1:
            squeezable_axis = (squeezable_axis, window_axis)

        return data.squeeze(axis=squeezable_axis)


    def _get_temporal_mask(self, start_timepoint: float, end_timepoint: float, timestamps: Iterable[float]) -> Iterable[bool]:
        # If do_include_window_end_stamp is True, use a <= comparison, otherwise use <
        end_comparitor = operator.le if self.do_include_window_end_stamp else operator.lt
        
        if start_timepoint is not None and end_timepoint is not None:
            return (timestamps >= start_timepoint) & (end_comparitor(timestamps,end_timepoint))
        if start_timepoint is not None:
            return timestamps >= start_timepoint
        if end_timepoint is not None:
            return end_comparitor(timestamps,end_timepoint)

        return [True] * len(timestamps)