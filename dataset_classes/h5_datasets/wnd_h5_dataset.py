import h5py
import torch
from torch.utils.data import Dataset


class WindowedH5Dataset(Dataset):
    def __init__(self, file_path : str, dataset_key : str = 'signal', transform = None):
        self.file_path = file_path
        self.dataset_key = dataset_key
        
        if transform:
            self.transform = transform
        
        self._file = None
        self._init_file()
        self._length = len(self._windows)
        self._file.close()
        self._file = None


    def _init_file(self):
        if self._file is None:
            self._file = h5py.File(self.file_path, "r")
            
            self._data = self._file[self.dataset_key][:]
            self._timestamps = self._file['timestamps'][:]
            self._windows = self._file['windows'][:]
            self._labels = self._file['labels'][:]


    def __len__(self):
        return self._length
    
    
    def __getitem__(self, idx):
        self._init_file()
        
        window = self._windows[idx]
        label = self._labels[idx]
        
        timestamps = self._timestamps
        window_mask = (timestamps >= window[0]) & (timestamps <= window[1])
        data = self._data[window_mask, :]

        if self.transform:
            data = self.transform(data)
        
        return torch.tensor(data), label
