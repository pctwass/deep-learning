import sys
import os
import glob
import h5py
import torch
import re
import pandas as pd
from torch.utils.data import Dataset
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from global_variables import limb_bodyparts, trc_numbers_chronologically


class BlockedMultiFileWindowedH5Dataset(Dataset):
    def __init__(
            self, 
            file_dir: str, 
            window_blocks: pd.Series, 
            dataset_key: str = 'signal', 
            target_bodypart: str = None, 
            transform = None
        ):
        self.dataset_key = dataset_key
        self.transform = transform
        
        if target_bodypart:
            self.target_bodypart_idx = limb_bodyparts.index(target_bodypart)
        else: 
            self.target_bodypart_idx = None
        
        # Sort the h5 file paths chronologically 
        file_paths = glob.glob(file_dir + "/*.h5")
        h5_trc_numbers = [int(re.findall(r"\d+", path)[-2]) for path in file_paths] # gets the second last intiger (last intiger is the '5' of the file extension)
        sorted_trc_numbers = [trc_number for trc_number in trc_numbers_chronologically if trc_number in h5_trc_numbers]
        sorted_h5_file_paths = [os.path.join(file_dir, f'preprocessed_trc_{trc_number}.h5') for trc_number in sorted_trc_numbers]
        self.file_paths = sorted_h5_file_paths
        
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
        self.cumulative_window_counts_across_files = torch.cumsum(torch.tensor(self.windows_per_file), dim=0)

        # Keep file handles per worker
        self._files = [None] * len(self.file_paths)
        
        # Load the window blocks
        window_blocks = window_blocks[window_blocks.apply(bool)] # filters out empty blocks
        self.window_blocks = window_blocks.to_list()
        self.windows_per_block = [len(window_idxs) for window_idxs in window_blocks]
        self.cumulative_window_counts_across_blocks = torch.cumsum(torch.tensor(self.windows_per_block), dim=0)


    def __len__(self):
        return int(self.cumulative_window_counts_across_blocks[-1])


    def __getitem__(self, idx):
        return self._get_blocked_window(idx)


    def _get_block(self, block_idx):
        window_block = self.window_blocks[block_idx]
        
        block_data = []
        block_labels = []
        for window_idx in window_block:
            window_data, window_label = self._get_window(window_idx)
            block_data.append(window_data)
            block_labels.append(window_label)
            
        block_data = torch.stack(block_data)
        block_labels = torch.tensor(block_labels)
        
        return block_data, block_labels
        
        
    def _get_blocked_window(self, idx):
        # Determine which file this index belongs to
        block_idx = torch.searchsorted(self.cumulative_window_counts_across_blocks, idx, right=True).item()
        
        # Convert global index to local index
        if block_idx == 0:
            local_idx = idx
        else:
            local_idx = idx - self.cumulative_window_counts_across_blocks[block_idx - 1]
            
        window_idx = self.window_blocks[block_idx][local_idx]
        return self._get_window(window_idx)
    
        
    def _get_window(self, window_idx):
        # Determine which file this index belongs to
        file_idx = torch.searchsorted(self.cumulative_window_counts_across_files, window_idx, right=True).item()
        
        # Convert global index to local index
        if file_idx == 0:
            local_idx = window_idx
        else:
            local_idx = window_idx - self.cumulative_window_counts_across_files[file_idx - 1]
            
        h5_file = self._get_file(file_idx)
        window = h5_file['windows'][local_idx]
        
        label_sets = h5_file['labels']
        label = []
        for bodypart in limb_bodyparts:
            bodypart_x = label_sets[f'{bodypart}_x'][local_idx]
            bodypart_y = label_sets[f'{bodypart}_y'][local_idx]
            label.append((bodypart_x,bodypart_y))
        
        if self.target_bodypart_idx is not None:
            label = label[self.target_bodypart_idx]
        
        timestamps = h5_file['timestamps']
        window_mask = (timestamps > window[0]) & (timestamps <= window[1])
        data = h5_file[self.dataset_key][window_mask, :]

        if self.transform:
            data = self.transform(data)
        
        return torch.tensor(data, dtype=torch.float32), torch.tensor(label)


    def _get_file(self, idx):
        if self._files[idx] is None:
            self._files[idx] = h5py.File(self.file_paths[idx], "r")
        return self._files[idx]
