import sys
import os
import glob
import h5py
import torch
import re
import numpy as np

from torch.utils.data import Dataset
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from global_variables import limb_bodyparts, trc_numbers_chronologically
from dataset_classes.dataset_enums import SampleContext


# Ensure that this matches the content of the first dimension of the labels
h5_labels = limb_bodyparts


class BlockedMultiFileWindowedH5Dataset(Dataset):
    def __init__(
            self, 
            file_dir: str, 
            data_shape: tuple[int],
            block_selection: list[int] = None,
            data_keys: list[str] = ['signal'], 
            target_label: str = None, 
            expected_batch_size: int = None,
            include_premovement: bool = False,
            window_is_exclusive: bool = True, # If True, the end time of the window is concidered exclusive and only timestamps *before* the window end are selected
            transform = None
        ):
        self.data_keys = data_keys
        self.include_premovement = include_premovement
        self.window_is_exclusive = window_is_exclusive
        self.transform = transform
        
        self.data_shape = data_shape
        self.label_shape = (2,) if target_label is not None else (2*len(h5_labels),)
        
        if target_label:
            self.target_label_idx = h5_labels.index(target_label)
        else: 
            self.target_label_idx = None
        
        # Sort the h5 file paths chronologically 
        file_paths = glob.glob(file_dir + "/*.h5")
        h5_trc_numbers = [int(re.findall(r"\d+", path)[-2]) for path in file_paths] # gets the second last intiger (last intiger is the '5' of the file extension)
        sorted_trc_numbers = [trc_number for trc_number in trc_numbers_chronologically if trc_number in h5_trc_numbers]
        sorted_h5_file_paths = [os.path.join(file_dir, f'trc_{trc_number}.h5') for trc_number in sorted_trc_numbers]
        
        self.file_trc_numbers = sorted_trc_numbers
        self.file_paths = sorted_h5_file_paths
        
        # Precompute lengths of each file
        self.windows_per_file = []
        self.movement_window_ranges = {}
        self.block_movement_ranges = {}
        self.premovements = {}
        
        # Get info from h5 files
        for _, file_path in enumerate(self.file_paths):
            with h5py.File(file_path, "r") as h5_file:
                self.windows_per_file.append(len(h5_file['windows']))
                    
                movement_details = h5_file['movement_details']
                movement_ids = movement_details['movement_ids']
                for movement_idx, movement_window_range in zip(movement_ids, movement_details['movement_window_ranges']):
                    self.movement_window_ranges[movement_idx] = movement_window_range
                for block_idx, block_movement_range in zip(movement_details['block_ids'], movement_details['block_movement_ranges']):
                    self.block_movement_ranges[block_idx] = block_movement_range
                for movement_idx, premovement in zip(movement_ids, movement_details['premovements']):
                    self.premovements[movement_idx] = premovement
        
        # Keep file handles per worker
        self.files = [None] * len(self.file_paths)
                
        # Compute cumulative index ranges
        self.cumulative_window_counts_across_files = torch.cumsum(torch.tensor(self.windows_per_file), dim=0)
        self.total_window_count = self.cumulative_window_counts_across_files[-1]
        
        if block_selection is None:
            self.window_indices = range(self.total_window_count)
        else:
            # Select blocks (filters blocks, movements, premovements, and windows)
            self._apply_block_selection(block_selection) 
            
        # Create a list of the first window indices and movement ids of each movement and block, respectively. Improves lookup speed
        self.movement_start_windows = [window_idx_range[0] for window_idx_range in self.movement_window_ranges.values()]
        self.block_start_movements = [movement_id_range[0] for movement_id_range in self.block_movement_ranges.values()]
        
        # Virtual indices ensure that batches do not have multiple movements by inserting filler indices (return context FILLER)
        self._create_virtual_indices(expected_batch_size)
    
    
    """    
    Note:   If the window length (defined during h5 file creation/augmentation) is greater than the distance between two movements (defined during movement period detection),
            there will be duplicate window indices, as adjacent movements can overlap.
    """
    def _apply_block_selection(self, block_selection):
        block_ranges_selection = {}
        movement_ranges_selection = {}
        premovements_selection = {}
        window_indices_selection = []
        
        for block_id in block_selection:
            block_range = self.block_movement_ranges[block_id]
            block_ranges_selection[block_id] = block_range
            
            block_movement_ids = list(range(block_range[0], block_range[1]+1))
                
            for movement_id in block_movement_ids:
                movement_range = self.movement_window_ranges[movement_id]
                movement_ranges_selection[movement_id] = movement_range
                premovements_selection[movement_id] = (self.premovements[movement_id])
            
                movement_window_indices = range(movement_range[0], movement_range[1]+1)
                window_indices_selection += list(movement_window_indices)
                
        self.block_movement_ranges = block_ranges_selection
        self.movement_window_ranges = movement_ranges_selection
        self.window_indices = window_indices_selection
        
        
    """"
    Returns a list of virtual indices.
    Virtual indices ensures that the starting window of a movement is at the start of a batch, i.e. a batch will not contain multiple movements.
    Virtual indices are padded with 'None' entries in places where a batch is split. 
    Essentially, 'None' indices are appended to a batch with multiple movements such that the second movement is pushed back into the next batch.
    """
    def _create_virtual_indices(self, expected_batch_size: int) -> list[int]:
        if expected_batch_size is None or expected_batch_size <= 1:
            self.virtual_indices = self.window_indices
            return
        
        movement_start_windows = set(self.movement_start_windows) # convert to set for faster lookup 
        
        batch_pos = 0
        virtual_indices = []
        
        for window_idx in self.window_indices:
            if window_idx in movement_start_windows and batch_pos != 0:
                padding = expected_batch_size - batch_pos
                virtual_indices.extend([None] * padding)
                batch_pos = 0
                
            virtual_indices.append(window_idx)
            batch_pos = (batch_pos + 1) % expected_batch_size
        
        self.virtual_indices = self.window_indices
            

    def __len__(self):
        return len(self.virtual_indices)
    
    
    def __del__(self):
        for file in self._files:
            if file is not None:
                file.close()


    def __getitem__(self, window_idx):
        window_idx = self.virtual_indices[window_idx]
        if window_idx is None:
            return torch.empty(self.data_shape), torch.empty(self.label_shape), SampleContext.FILLER.value, torch.empty(self.data_shape)
        
        data, labels = self._get_window(window_idx)
        premovement_data = torch.empty(self.data_shape)
        
        if window_idx in self.movement_start_windows:
            movement_idx = self.movement_start_windows.index(window_idx)
            movement_id = list(self.movement_window_ranges.keys())[movement_idx]
            
            if movement_id in self.block_start_movements:
                context = SampleContext.BLOCK_START
            else:
                context = SampleContext.MOVEMENT_START
            
            if self.include_premovement:
                premovement_data = self._get_premovement_data(movement_id)
        else:
            context = SampleContext.STANDARD
        
        return data, labels, context.value, premovement_data


    def _get_window(self, window_idx):
        # The cumulative may have multiple values due to there being files without windows. This should not be an issue because searchsorted() gets the first match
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
        for h5_label in h5_labels:
            bodypart_x = label_sets[f'{h5_label}_x'][local_idx]
            bodypart_y = label_sets[f'{h5_label}_y'][local_idx]
            label.append((bodypart_x,bodypart_y))
        
        if self.target_label_idx is not None:
            label = label[self.target_label_idx]
        
        data = self._get_data_from_file(h5_file, window[0], window[1])
        
        return torch.tensor(data, dtype=torch.float32), torch.tensor(label)
    

    # This approach ensures that all data of the premovement period is included even when spread across multiple files
    def _get_premovement_data(self, movement_id):
        premovement = self.premovements[movement_id]
        
        start_trc = premovement[0]
        end_trc = premovement[1]
        start_tick = premovement[2]
        end_tick = premovement[3]
        
        if start_trc not in self.file_trc_numbers or end_trc not in self.file_trc_numbers:
            print(f"WARNING: Premovement occures in the following movement(s): {set([start_trc,end_trc])}, but could not find the related h5 file(s).")
            return []
        
        start_file_idx = self.file_trc_numbers.index(start_trc)
        end_file_idx = self.file_trc_numbers.index(end_trc)
        
        premovement_data = []
        for file_idx in range(start_file_idx, end_file_idx+1):
            start_timepoint = start_tick if file_idx == start_file_idx else None
            end_timepoint = end_tick if file_idx == end_file_idx else None
                
            h5_file = self._get_file(start_file_idx)
            premovement_data.append(self._get_data_from_file(h5_file, start_timepoint, end_timepoint))
        
        premovement_data = np.concat(premovement_data, axis=1)
        return torch.tensor(premovement_data, dtype=torch.float32)


    def _get_file(self, idx):
        if self.files[idx] is None:
            self.files[idx] = h5py.File(self.file_paths[idx], "r")
        return self.files[idx]
            
    
    def _get_data_from_file(self, h5_file, start_timepoint: int, end_timepoint: int) -> np.ndarray:
        timestamps = h5_file['timestamps']
        
        if start_timepoint is not None and end_timepoint is not None:
            data_mask = (timestamps >= start_timepoint) & (timestamps < end_timepoint)
        elif start_timepoint is not None:
            data_mask = timestamps >= start_timepoint
        elif end_timepoint is not None:
            data_mask = timestamps < end_timepoint
        else:
            data_mask = [True] * len(timestamps)
        
        data = []
        for data_key in self.data_keys:
            band_data = h5_file[data_key][data_mask, :]  
            if self.transform:
                    band_data = self.transform(band_data)
            data.append(band_data)
        
        data = np.stack(data, axis=0)      
        return data
            
                
            
