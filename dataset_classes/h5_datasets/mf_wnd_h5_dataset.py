import sys
import h5py
import torch
import numpy as np

from pathlib import Path
from typing import Iterable
from numpy.typing import NDArray

sys.path.append(str(Path(__file__).resolve().parents[2]))
from dataset_classes.h5_datasets.wnd_h5_dataset import WindowedH5Dataset
from dataset_classes.h5_datasets.mf_h5_dataset import MultiFileH5Dataset
from dataset_classes.dataset_enums import LabelType


"""
Creates a Dataset object from multiple H5-formatted files.

:param file_paths: Paths to the target H5 files.
:param data_keys: H5 keyword(s) referencing the data.
:param timestamps_key: H5 keyword referencing the timestamps.
:param windows_key: H5 keyword referencing the windows.
:param label_key: H5 keyword referencing the labels.
:param label_type: Specifies what kind of labels are stored in the H5 file. Used when reading labels from the file.
:param label_map: Only used for discrete labels. User-specified mapping for discrete labels.
:param ensure_discrete_labels: **Not yet implemented** Only used for discrete labels. Type-cast numeric labels to string. If a label map is provided, casting is performed afterward.
:param is_end_timestamp_exclusive: If true, when getting a time-based window of data, exclude the datapoint matching the end timestamp; only use data *before* the end timestamp.
:param skip_bad_label_entries: If true, data entries for which the label is None or NaN are ignored and the indices are mapped accordingly.
:param do_include_window_end_stamp: If true, samples that match/are equal to the end timestamp of a window are included in that window, otherwise they are excluded.
:param do_squeeze_single_sample_window: If true, whenever a window contains only one sample (window size = 1), simplify the output shape by removing the window dimension.
:param transform: Transformation of the data.
"""
# NOTE we are using double inheritance for this class. The inheritance order should not matter.
class MultiFileWindowedH5Dataset(WindowedH5Dataset, MultiFileH5Dataset):
    def __init__(
        self,
        file_paths : Iterable[str],
        data_keys: Iterable[str]|str = 'signal', 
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
        # Since we overwrite _get_file_info(), we can use the initialization of MultiFileH5Dataset
        # this does mean that all variables initiated in MultiFileH5Dataset need to be initialized as well here
        self.timestamps_key = timestamps_key
        self.windows_key = windows_key
        self.do_include_window_end_stamp = do_include_window_end_stamp
        self.do_squeeze_single_sample_window = do_squeeze_single_sample_window
        MultiFileH5Dataset.__init__(
            self,
            file_paths=file_paths,
            data_keys=data_keys,
            timestamps_key=timestamps_key,
            label_key=label_key,
            label_type=label_type,
            label_map=label_map,
            ensure_discrete_labels=ensure_discrete_labels,
            skip_bad_label_entries=skip_bad_label_entries,
            transform=transform
        )


    # Identical implementation as in MultiFileH5Dataset, but measures file length in windows instead of timestamps (as in WindowedH5Dataset)
    def _get_file_info(self, file_paths: Iterable[str]) -> tuple[Iterable[str], Iterable[int], NDArray[np.bool_]]:
        empty_files = []
        file_lengths = []
        none_label_masks = []

        for file_idx, file_path in enumerate(file_paths):
            with h5py.File(file_path, "r") as h5_file:
                window_count = len(h5_file[self.windows_key])
                if window_count > 0:
                    file_lengths.append(window_count)
                    if self.skip_bad_label_entries:
                        none_label_masks.append(self._get_none_label_mask(h5_file))
                else:
                    empty_files.append(file_idx)

        none_label_mask = np.concat(none_label_masks)
        return empty_files, file_lengths, none_label_mask


    def _init_length(self):
        # We can use the implementation of MultiFileH5Dataset because the overwritten 
        # implementation of _get_file_info() makes MultiFileH5Dataset._init_length() compatable with windowing
        MultiFileH5Dataset._init_length()


    def __getitem__(self, idx) -> tuple[torch.Tensor,any]:
        if self.skip_bad_label_entries: idx = self._index_map[idx]
        h5_file, file_idx = self._get_file_and_f_idx(idx)
        local_idx = self._get_local_data_idx(file_idx, idx)
        
        time_window = self._file['windows'][local_idx]
        label = self.get_label_from_file(h5_file, local_idx)
        data = self.get_data_from_file(self._file, time_window[0], time_window[1])
        return torch.tensor(data), label