import glob
import h5py
import torch
from torch.utils.data import Dataset


class MultiFileWindowedH5Dataset(Dataset):
    def __init__(self, file_dir, dataset_key = 'signal', transform = None):
        self.file_paths = glob.glob(file_dir + "/*.h5")
        self.dataset_key = dataset_key
        
        if transform:
            self.transform = transform
        
        # Precompute lengths of each file
        self.windows_per_file = []
        empty_files = []
        for file_idx, file_path in enumerate(self.file_paths):
            with h5py.File(file_path, "r") as h5_file:
                window_count = len(h5_file['windows'])
                if window_count > 0:
                    self.windows_per_file.append(window_count)
                else:
                    empty_files.append(file_idx)
        
        # Remove empty files from file_paths
        if empty_files:
            self.file_paths = [file_path for idx, file_path in enumerate(self.file_paths) if idx not in empty_files]
        
        # Compute cumulative index ranges
        self.cumulative_lengths = torch.cumsum(torch.tensor(self.windows_per_file), dim=0)

        # Keep file handles per worker
        self._files = [None] * len(self.file_paths)


    def __len__(self):
        return int(self.cumulative_lengths[-1])


    def _get_file(self, idx):
        if self._files[idx] is None:
            self._files[idx] = h5py.File(self.file_paths[idx], "r")
        return self._files[idx]


    def __getitem__(self, idx):
        # Determine which file this index belongs to
        file_idx = torch.searchsorted(self.cumulative_lengths, idx, right=True).item()
        
        # Convert global index to local index
        if file_idx == 0:
            local_idx = idx
        else:
            local_idx = idx - self.cumulative_lengths[file_idx - 1]

        h5_file = self._get_file(file_idx)
        window = h5_file['windows'][local_idx]
        label = h5_file['labels'][local_idx]
        
        timestamps = h5_file['timestamps']
        window_mask = (timestamps > window[0]) & (timestamps <= window[1])
        data = h5_file[self.dataset_key][window_mask, :]

        if self.transform:
            data = self.transform(data)
        
        return torch.tensor(data), label
