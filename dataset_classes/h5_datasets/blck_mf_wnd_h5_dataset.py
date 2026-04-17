import sys
import os
import glob
import h5py
import torch
import re
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from global_variables import limb_bodyparts, trc_numbers_chronologically
from dataset_classes.dataset_enums import SampleContext


class BlockedMultiFileWindowedH5Dataset(Dataset):
    def __init__(
            self, 
            file_dir: str, 
            block_selection: list[int] = None,
            dataset_key: str = 'signal', 
            target_bodypart: str = None, 
            expected_batch_size: int = None,
            include_premovement: bool = False,
            transform = None
        ):
        self.dataset_key = dataset_key
        self.include_premovement = include_premovement
        self.transform = transform
        
        if target_bodypart:
            self.target_bodypart_idx = limb_bodyparts.index(target_bodypart)
        else: 
            self.target_bodypart_idx = None
        
        # Sort the h5 file paths chronologically 
        file_paths = glob.glob(file_dir + "/*.h5")
        h5_trc_numbers = [int(re.findall(r"\d+", path)[-2]) for path in file_paths] # gets the second last intiger (last intiger is the '5' of the file extension)
        sorted_trc_numbers = [trc_number for trc_number in trc_numbers_chronologically if trc_number in h5_trc_numbers]
        sorted_h5_file_paths = [os.path.join(file_dir, f'trc_{trc_number}.h5') for trc_number in sorted_trc_numbers]
        self.file_paths = sorted_h5_file_paths
        
        # Precompute lengths of each file
        empty_files = []
        self.windows_per_file = []
        self.block_start_movements = []
        self.movement_start_windows = []
        self.premovements = []
        
        # Get info from h5 files
        for file_idx, file_path in enumerate(self.file_paths):
            with h5py.File(file_path, "r") as h5_file:
                window_count = len(h5_file['windows'])
                if window_count > 0:
                    self.windows_per_file.append(window_count)
                else:
                    empty_files.append(file_idx)
                    
                movement_details = h5_file['movement_details']
                self.block_start_movements += movement_details['block_start_movements']
                self.movement_start_windows += movement_details['movement_start_windows']
                self.premovements += movement_details['premovements']
        
        # Remove empty files from file_paths
        if empty_files:
            self.file_paths = [file_path for idx, file_path in enumerate(self.file_paths) if idx not in empty_files]

        # Keep file handles per worker
        self.files = [None] * len(self.file_paths)
                
        # Compute cumulative index ranges
        self.cumulative_window_counts_across_files = torch.cumsum(torch.tensor(self.windows_per_file), dim=0)
        self.total_window_count = self.cumulative_window_counts_across_files[-1]
        
        if block_selection is None:
            self.window_indices = range(self.total_window_count)
        else:
            # Select blocks (filters blocks, movements, premovements, and windows)
            self._select_blocks(block_selection) 
        
        # Virtual indices ensure that batches do not have multiple movements by inserting filler indices (return context FILLER)
        if expected_batch_size is None or expected_batch_size == 1:
            self.virtual_indices = self.window_indices
        else:
            self.virtual_indices = self._create_virtual_indices(expected_batch_size)
    
    
    def _select_blocks(self, block_selection):
        total_movements = len(self.movement_start_windows)
        block_start_movements_selection = []
        movement_start_windows_selection = []
        premovements_filtered = []
        window_indices_selection = []
        
        for selection_idx, block_idx in enumerate(block_selection):
            block_start_movement = self.block_start_movements[block_idx]
            block_start_movements_selection.append(block_start_movement)
            
            # Get the movement indices belonging to the block
            if selection_idx+1 < len(block_selection):
                next_block_idx_selected = block_selection[selection_idx+1]
                block_movements = range(block_start_movement, self.block_start_movements[next_block_idx_selected])
            else:
                block_movements = range(block_start_movement, total_movements)
                
            for movement_idx in block_movements:
                movement_start_window = self.movement_start_windows[movement_idx]
                movement_start_windows_selection.append(movement_start_window)
                premovements_filtered.append(self.premovements[movement_idx])
            
                # Get the window indices beloning to the movement 
                if movement_idx+1 < len(self.movement_start_windows):
                    movement_windows = range(movement_start_window, self.movement_start_windows[movement_idx+1])
                else:
                    movement_windows = range(movement_start_window, self.total_window_count)
                
                window_indices_selection += list(movement_windows)
                
        self.block_start_movements = block_start_movements_selection
        self.movement_start_windows = movement_start_windows_selection
        self.window_indices = window_indices_selection
        
        
    """"
    Returns a list of virtual indices.
    Virtual indices ensures that the starting window of a movement is at the start of a batch, i.e. a batch will not contain multiple movements.
    Virtual indices are padded with 'None' entries in places where a batch is split. 
    Essentially, 'None' indices are appended to a batch with multiple movements such that the second movement is pushed back into the next batch.
    """
    def _create_virtual_indices(self, expected_batch_size: int) -> list[int]:
        window_indices = range(self.cumulative_window_counts_across_files[-1])
        movement_start_windows = set(self.movement_start_windows) # convert to set for faster lookup 
        
        batch_pos = 0
        virtual_indices = []
        
        for idx in window_indices:
            if idx in movement_start_windows and batch_pos != 0:
                padding = expected_batch_size - batch_pos
                virtual_indices.extend([None] * padding)
                batch_pos = 0
                
            virtual_indices.append(idx)
            batch_pos = (batch_pos + 1) % expected_batch_size
        
        return virtual_indices
            

    def __len__(self):
        return len(self.virtual_indices)


    def __getitem__(self, window_idx):
        window_idx = self.virtual_indices[window_idx]
        if window_idx is None:
            return None, None, SampleContext.FILLER
        
        data, labels = self._get_window(window_idx)
        
        if window_idx in self.movement_start_windows:
            context = SampleContext.MOVEMENT_START
            
            if self.include_premovement:
                movement_idx = self.movement_start_windows.index(window_idx)
                premovement_data = self._get_premovement_data(movement_idx)
                data = torch.stack([data, premovement_data], dim=0)
                
                if window_idx in self.block_start_movements:
                    context = SampleContext.BLOCK_START
        else:
            context = SampleContext.STANDARD
            
        return data, labels, context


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
        
        data = self._get_data_from_file(h5_file, window[0], window[1])
        
        return torch.tensor(data, dtype=torch.float32), torch.tensor(label)
    
    
    # This approach ensures that all data of the premovement period is included even when spread across multiple files
    def _get_premovement_data(self, movement_idx):
        premovement = self.premovements[movement_idx]
        
        start_trc = premovement[0]
        end_trc = premovement[1]
        start_tick = premovement[2]
        end_tick = premovement[3]
        
        start_file_idx = trc_numbers_chronologically.index(start_trc)
        end_file_idx = trc_numbers_chronologically.index(end_trc)
        
        premovement_data = []
        for file_idx in range(start_file_idx, end_file_idx+1):
            start_timepoint = start_tick if file_idx == start_file_idx else None
            end_timepoint = end_tick if file_idx == end_file_idx else None
                
            h5_file = self._get_file(start_file_idx)
            premovement_data.append(self._get_data_from_file(h5_file, start_timepoint, end_timepoint))
        
        return np.concact(premovement_data)


    def _get_file(self, idx):
        if self.files[idx] is None:
            self.files[idx] = h5py.File(self.file_paths[idx], "r")
        return self.files[idx]
            
    
    def _get_data_from_file(self, h5_file, start_timepoint: int, end_timepoint: int) -> np.ndarray:
        timestamps = h5_file['timestamps']
        
        if start_timepoint is not None and end_timepoint is not None:
            data_mask = (timestamps > start_timepoint) & (timestamps <= end_timepoint)
        elif start_timepoint is not None:
            data_mask = timestamps > start_timepoint
        elif end_timepoint is not None:
            data_mask = timestamps <= end_timepoint
        else:
            data_mask = [True] * len(timestamps)
        
        data = h5_file[self.dataset_key][data_mask, :]  
        if self.transform:
            data = self.transform(data)      
            
        return data
            
                
            
