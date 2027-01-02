import sys
import h5py
import torch
import numpy as np

from pathlib import Path
from typing import Iterable

sys.path.append(str(Path(__file__).resolve().parents[2]))
from dataset_classes.loadable_dataset import LoadableDataset
from dataset_classes.dataset_enums import LabelType


"""
Creates a Dataset object from a singular H5-formatted file.

:param file_path: Path to the target H5 file. 
:param data_keys: H5 keyword(s) referencing the data.
:param label_key: H5 keyword referencing the labels.
:param label_type: Specifies what kind of labels are stored in the H5 file.
:param label_map: Only used for discrete labels. User-specified mapping for discrete labels.
:param ensure_discrete_labels: **Not yet implemented** Only used for discrete labels. Type-cast numeric labels to string. If a label map is provided, casting is performed afterward.
:param skip_bad_label_entries: If true, data entries for which the label is None or NaN are ignored and the indices are mapped accordingly.
:param transform: Transformation of the data.
"""
class H5Dataset(LoadableDataset):
    def __init__(
        self,
        file_path : str,
        data_keys: Iterable[str]|str = 'features', 
        label_key: str = 'labels',
        label_type: LabelType = LabelType.Discrete,
        label_map: dict[any,any] = None,
        ensure_discrete_labels: bool = False,
        skip_bad_label_entries : bool = False,
        transform = None
    ):
        super().__init__(label_type=label_type)
        
        self.file_path = file_path
        self.data_keys = [data_keys] if type(data_keys) == str else data_keys
        self.label_key = label_key

        self.label_map = label_map
        self.ensure_discrete_labels = False # ensure_discrete_labels
        self.skip_bad_label_entries = skip_bad_label_entries
        self.transform = transform

        # The following initialization steps may be implement differnetly in inheriting classes (primarly when using multiple H5 files). 
        # Passing file_path as None is an indication to skip these steps. 
        if file_path is not None:
            self._init_file()
            if skip_bad_label_entries:
                self._init_index_map()
            self._init_length()


    def _init_file(self):
        self._file = h5py.File(self.file_path, "r")

    def _init_index_map(self):
        index_map = []
        labels = self._file[self.label_key]
        for idx in range(len(labels)):
            label = labels[idx]
            if label != None and not np.isnan(label): index_map.append(idx)
        self._index_map = index_map
    
    def _init_length(self):
        label_count = len(self._file[self.label_key])
        if self.skip_bad_label_entries:
            self._length = min(label_count, len(self._index_map))
        else:
            self._length = label_count


    def __len__(self) -> int:
        return self._length
    
    def __del__(self):
        self._file.close()
    
    def __getitem__(self, idx: int) -> tuple[torch.Tensor,any]:
        if self.skip_bad_label_entries: idx = self._index_map[idx]
        label = self.get_label_from_file(self._file, idx)
        data = self.get_data_from_file(self._file, idx)
        data = self._shape_data(data)
        return torch.tensor(data).float(), label
    
    
    def get_data_from_file(self, h5_file: h5py.File, idx: int) -> np.ndarray:
        data = []
        for data_key in self.data_keys:
            data_set = h5_file[data_key][idx] 
            if self.transform:
                data_set = self.transform(data_set)
            data.append(data_set)

        data = np.stack(data, axis=0)
        return data

    
    def get_label_from_file(self, h5_file: h5py.File, idx: int) -> any:
        label = h5_file[self.label_key][idx]

        if self.label_type.value == LabelType.Discrete.value:
            if self.label_map is not None:
                label = self._map_label(label)
            if self.ensure_discrete_labels:
                raise NotImplementedError("Casting of continuous-typed labels as discrete strings has not yet been implemented. Ensure that 'ensure_discrete_labels' is set to false.")
                    
        return label


    def _map_label(self, label: any|Iterable[any]) -> any:
        if self.label_map is None: return label
        if isinstance(label, Iterable):
            return np.vectorize(lambda y:self.label_map.get(y,y))(label)
        elif label in self.label_map:
            return self.label_map[label]
        return label


    def _shape_data(self, data: np.ndarray) -> np.ndarray:
        if len(data.shape) == 1 and data.shape[0] > 1:
            return data
        return data.squeeze(axis=0)
