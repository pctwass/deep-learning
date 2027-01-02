import os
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

:param file_paths: Path(s) to the target H5 file(s).
:param data_keys: H5 keyword(s) referencing the data.
:param timestamps_key: H5 keyword referencing the timestamps.
:param label_key: H5 keyword referencing the labels.
:param label_type: Specifies what kind of labels are stored in the H5 file. Used when reading labels from the file.
:param label_map: Only used for discrete labels. User-specified mapping for discrete labels.
:param ensure_discrete_labels: **Not yet implemented** Only used for discrete labels. Type-cast numeric labels to string. If a label map is provided, casting is performed afterward.
:param skip_bad_label_entries: If true, data entries for which the label is None or NaN are ignored and the indices are mapped accordingly.
:param transform: Transformation of the data.
"""
class MultiFileH5Dataset(H5Dataset):
    def __init__(
        self, 
        file_paths: Iterable[str],
        data_keys: Iterable[str]|str = 'features', 
        label_key: str = 'labels',
        label_type: LabelType = LabelType.Discrete,
        label_map: dict[any,any] = None,
        ensure_discrete_labels: bool = False,
        skip_bad_label_entries: bool = False,
        transform = None
    ):
        
        super().__init__(
            file_path=None,
            data_keys=data_keys,
            label_key=label_key,
            label_type=label_type,
            label_map=label_map,
            ensure_discrete_labels=ensure_discrete_labels,
            skip_bad_label_entries=skip_bad_label_entries,
            transform=transform
        )

        if isinstance(file_paths, str):
            file_paths = [file_paths] 

        file_paths, file_lengths, none_label_mask = self._get_file_info(file_paths)
        self.file_paths = file_paths

        self._init_files(file_paths, file_lengths)
        if skip_bad_label_entries:
            self._init_index_map(none_label_mask)
        self._init_length()
   

    def _get_file_info(self, file_paths: Iterable[str]|str) -> tuple[Iterable[str], Iterable[int], NDArray[np.bool_]]:
        empty_files = []
        file_lengths = []
        none_label_masks = []

        for file_idx, file_path in enumerate(file_paths):
            try:
                if not os.path.isfile(file_path):
                    print(f"WARNING: one of the provided file paths does not point to an existing file: {file_path}")
                    continue
                if not os.access(file_path, os.R_OK):
                    print(f"WARNING: one of the provided files cannot be accessed (read): {file_path}")
                    continue
                with h5py.File(file_path, "r") as h5_file:
                    label_count = len(h5_file[self.label_key])
                    if label_count > 0:
                        file_lengths.append(label_count)
                        if self.skip_bad_label_entries:
                            none_label_masks.append(self._get_none_label_mask(h5_file))
                    else:
                        empty_files.append(file_idx)
            except Exception as ex:
                print(ex)

        if none_label_masks:
            none_label_mask = np.concat(none_label_masks)
        else:
            none_label_mask = []
        
        if empty_files:
            file_paths = [file_path for idx, file_path in enumerate(file_paths) if idx not in empty_files]
            file_lengths = [file_length for idx, file_length in enumerate(file_lengths) if idx not in empty_files]

        return file_paths, file_lengths, none_label_mask

    def _get_none_label_mask(self, h5_file: h5py.File) -> NDArray[np.bool_]:
        labels = h5_file['labels']
        NaN_mask = np.isnan(labels)
        None_mask = np.array([label is None for label in labels])
        return NaN_mask | None_mask # combine masks (OR)


    def _init_files(self, file_paths: Iterable[str], file_lengths: Iterable[int]):
        self._files = [None] * len(file_paths)
        self.file_lengths = file_lengths
        self.cumulative_file_lengths = torch.cumsum(torch.tensor(file_lengths), dim=0)

    def _init_index_map(self, none_label_mask: NDArray[np.bool_]):
        index_map = np.array(range(self.cumulative_file_lengths[-1]))
        index_map = index_map[~none_label_mask]
        self._index_map = index_map

    def _init_length(self):
        total_entry_count = self.cumulative_file_lengths[-1]
        if self.skip_bad_label_entries:
            self._length = min(total_entry_count, len(self._index_map))
        else:
            self._length = total_entry_count

    
    def __del__(self):
        for file in self._files:
            if file is not None:
                file.close()

    def __getitem__(self, idx) -> tuple[torch.Tensor,any]:
        if self.skip_bad_label_entries: idx = self._index_map[idx]
        file_idxs, idx_lookups = self._get_file_indices(idx)

        data = []
        labels = []
        for file_idx, idx in zip(file_idxs,idx_lookups):
            h5_file = self._get_file(file_idx)
            local_idx = self._get_local_data_idx(file_idx, idx)
            labels.append(self.get_label_from_file(h5_file, local_idx))
            data.append(self.get_data_from_file(h5_file, local_idx))

        data = self._shape_data(data)
        labels = self._shape_labels(labels)
        return torch.tensor(data).float(), labels

    """
    Find the indices of the files containing the requested data and, if looking up multiple indices, returns the index matching each file.
    Returns:
        Iterable[int]: indices of the returned files 
        Iterable[int|slice|Iterable[int]]: indices or slices of the data denoted to match the file indices. When data_lookup is a singular index, this returns an array of size 1 with that index.
    """
    def _get_file_indices(self, data_lookup: int|slice|Iterable[int]) -> tuple[Iterable[int],Iterable[int|slice]]:
        if isinstance(data_lookup, int) or isinstance(data_lookup, np.int64):
            file_idx = self._get_file_index_from_idx(data_lookup)
            return [file_idx], [data_lookup]
        if isinstance(data_lookup, slice):
            file_idxs, data_slices = self._get_file_indices_from_slice(data_lookup)
            return file_idxs, data_slices
        if isinstance(data_lookup, Iterable):
            file_idxs = []
            for data_idx in data_lookup:
                file_idxs.append(self._get_file_index_from_idx(data_idx))
            return file_idxs, data_lookup
        
        raise ValueError(f"Lookups of type {type(data_lookup)} are not supported")


    def _get_file_index_from_idx(self, data_idx: int) -> int:
        return torch.searchsorted(self.cumulative_file_lengths, data_idx, right=True).item()

    def _get_file_indices_from_slice(self, data_slice: slice) -> tuple[Iterable[int],Iterable[slice]]:
        if data_slice.step is not None and data_slice.step != 1:
            raise LookupError("Lookup using a slice with a step size other than 1 is not supported.") 
        
        slice_start = data_slice.start if data_slice.start is not None else 0
        file_idx = torch.searchsorted(self.cumulative_file_lengths, slice_start, right=True).item()

        if data_slice.stop is None:
            file_idxs = range(file_idx, len(self._files))
            data_idx_slices = [data_slice]
        else:
            # If the length of a file is within the slice, lookup extends to the next file
            file_idxs = [file_idx]
            data_idx_slices = [slice(slice_start, self.cumulative_file_lengths[file_idx])]
            while file_idx < len(self.cumulative_file_lengths)-1:
                file_length = self.cumulative_file_lengths[file_idx]
                if file_length < data_slice.stop:
                    file_idx += 1
                    file_idxs.append(file_idx)
                    slice_stop = min(self.cumulative_file_lengths[file_idx], data_slice.stop)
                    data_idx_slices.append(slice(data_idx_slices[-1].stop,slice_stop)) # Stop of the prior slice is the start of this slice
                else:
                    break
            
        return file_idxs, data_idx_slices


    def _get_file(self, file_idx: int) -> h5py.File:
        if self._files[file_idx] is None:
            self._files[file_idx] = h5py.File(self.file_paths[file_idx], "r")
        return self._files[file_idx]

    
    def _get_local_data_idx(self, file_idx: int, data_idx: int|slice) -> int|slice: 
        if file_idx == 0:
            local_idx = data_idx
        else:
            local_idx = data_idx - self.cumulative_file_lengths[file_idx - 1]

        return local_idx


    def _shape_data(self, data: Iterable[np.ndarray]):
        data = np.concat(data, axis=0)
        return super()._shape_data(data)

    def _shape_labels(self, labels: Iterable):
        if labels is None or len(labels) == 0:
            return labels
        if isinstance(labels[0], np.ndarray):
            return np.concat(labels)
        if len(labels) == 1:
            return labels[0]
        return labels        


