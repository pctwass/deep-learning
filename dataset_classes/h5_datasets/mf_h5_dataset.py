import sys
import h5py
import torch
import numpy as np

from pathlib import Path
from typing import Iterable
from numpy.typing import NDArray

sys.path.append(str(Path(__file__).resolve().parents[2]))
from dataset_classes.h5_datasets.h5_dataset import H5Dataset
from dataset_classes.dataset_enums import LabelType


"""
Creates a Dataset object from multiple H5-formatted files.

:param file_paths: Paths to the target H5 files.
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
        skip_None_label_entries: bool = False,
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
            skip_None_label_entries=skip_None_label_entries,
            transform=transform
        )

        empty_files, file_lengths, none_label_mask = self._get_file_info(file_paths)
        self._init_files(file_paths, empty_files, file_lengths)
        if skip_None_label_entries:
            self._init_index_map(none_label_mask)
        self._init_length()
   

    def _get_file_info(self, file_paths: Iterable[str]) -> tuple[Iterable[str], Iterable[int], NDArray[np.bool_]]:
        empty_files = []
        file_lengths = []
        none_label_masks = []

        for file_idx, file_path in enumerate(file_paths):
            with h5py.File(file_path, "r") as f:
                timestamp_count = len(f[self.timestamps_key])
                if timestamp_count > 0:
                    file_lengths.append(timestamp_count)
                    if self.skip_None_label_entries:
                        none_label_masks.append(self._get_none_label_mask(f))
                else:
                    empty_files.append(file_idx)

        none_label_mask = np.concat(none_label_masks)
        return empty_files, file_lengths, none_label_mask

    def _get_none_label_mask(self, h5_file: h5py.File) -> NDArray[np.bool_]:
        labels = h5_file['labels']
        NaN_mask = np.isnan(labels)
        None_mask = np.array([label is None for label in labels])
        return NaN_mask | None_mask # combine masks (OR)


    def _init_files(self, file_paths: Iterable[str], empty_files: Iterable[str], file_lengths: Iterable[int]):
        if empty_files:
            self.file_paths = [file_path for idx, file_path in enumerate(file_paths) if idx not in empty_files]
        self._files = [None] * len(file_paths)
        self.file_lengths = file_lengths
        self.cumulative_file_lengths = torch.cumsum(torch.tensor(file_lengths), dim=0)

    def _init_index_map(self, none_label_mask: NDArray[np.bool_]):
        index_map = np.array(range(self.cumulative_file_lengths[-1]))
        index_map = index_map[~none_label_mask]
        self._index_map = index_map

    def _init_length(self):
        total_entry_count = len(self._file[self.cumulative_file_lengths])
        if self._skip_None_label_entries:
            self._length = min(total_entry_count, len(self._index_map))
        else:
            self._length = self.label_map

    
    def __del__(self):
        for file in self._files:
            if file is not None:
                file.close()

    def __getitem__(self, idx) -> tuple[torch.Tensor,any]:
        if self.skip_None_label_entries: idx = self._index_map[idx]
        h5_file, file_idx = self._get_file_and_f_idx(idx)
        local_idx = self._get_local_data_idx(file_idx, idx)
        label = self.get_label_from_file(h5_file, local_idx)
        data = self.get_data_from_file(h5_file, local_idx)
        return torch.tensor(data), label


    def _get_file_and_f_idx(self, data_idx: int) -> tuple[h5py.File,int]:
        if self._files[data_idx] is None:
            self._files[data_idx] = h5py.File(self.file_paths[data_idx], "r")
    
        file_idx = torch.searchsorted(self.cumulative_file_lengths, data_idx, right=True).item()
        h5_file = self._files[file_idx]
        return h5_file, file_idx

    
    def _get_local_data_idx(self, file_idx: int, data_idx: int) -> int: 
        if file_idx == 0:
            local_idx = data_idx
        else:
            local_idx = data_idx - self.cumulative_file_lengths[file_idx - 1]

        return local_idx


