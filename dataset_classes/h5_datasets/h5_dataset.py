import sys
import h5py
import torch
import numpy as np

from pathlib import Path
from types import Iterable
from torch.utils.data import Dataset

sys.path.append(str(Path(__file__).resolve().parents[2]))
from dataset_classes.dataset_enums import LabelType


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
class H5Dataset(Dataset):
    def __init__(
        self,
        file_path : str,
        data_keys: Iterable[str]|str = 'signal', 
        timestamps_key: str = 'timestamps',
        label_key: str = 'labels',
        label_type: LabelType = LabelType.Discrete,
        label_map: dict[any,any] = None,
        ensure_discrete_labels: bool = False,
        is_end_timestamp_exclusive: bool = True,
        transform = None
    ):
        super().__init__()
        
        self.file_path = file_path
        self.data_keys = [data_keys] if type(data_keys) == str else data_keys
        self.timestamps_key = timestamps_key
        self.label_key = label_key

        self.label_type = label_type
        self.label_map = label_map
        self.ensure_discrete_labels = False # ensure_discrete_labels
        self.is_end_timestamp_exclusive = is_end_timestamp_exclusive
        self.transform = transform

        if file_path is not None:
            self._init_file()
            self._length = len(self._file[timestamps_key])


    def _init_file(self):
        self._file = h5py.File(self.file_path, "r")


    def __len__(self) -> int:
        return self._length
    
    def __del__(self):
        self._file.close()
    
    def __getitem__(self, idx: int) -> tuple[torch.Tensor,any]:
        label = self._get_label_from_file(self._file, idx)
        data = self._get_data_from_file(self._file, idx)
        return torch.tensor(data).float(), label
    
    
    def _get_data_from_file(self, h5_file: h5py.File, idx: int) -> np.ndarray:
        data = []
        for data_key in self.data_keys:
            data_set = h5_file[data_key][idx] 
            if self.transform:
                data_set = self.transform(data_set)
            data.append(data_set)

        data = np.stack(data, axis=0)
        return data

    
    def _get_label_from_file(self, h5_file: h5py.File, idx: int) -> any:
        label = h5_file[self.label_key][idx]

        if self.label_type.value == LabelType.Discrete.value:
            if self.label_map is not None:
                label = self.label_map[label]
            if self.ensure_discrete_labels:
                raise NotImplementedError("Casting of continuous-typed labels as discrete strings has not yet been implemented. Ensure that 'ensure_discrete_labels' is set to false.")
                    
        return label
                