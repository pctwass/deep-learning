import os
import sys
import h5py
import numpy as np

from pathlib import Path
from itertools import product

sys.path.append(str(Path(__file__).resolve().parents[2]))
from dataset_classes.getters import get_blck_mf_wnd_h5_datasets
from global_variables import *


task = 'velocity' 
freq_bands = ['high gamma', 'delta']
recordings_to_validate = [21]
target_channel = 0 # relative inde

# Data properties
dataset_key = 'signal'
spatial_dim = (8,4)
window_size = 25
    

def main():
    h5_dir, _ = get_paths(task)
    for trc_number, freq_band in product(recordings_to_validate, freq_bands):
        assert_dataset(trc_number, freq_band, h5_dir)
    
    
def assert_dataset(trc_number: int, freq_band: str, h5_dir):
    dataloader, _, _ = get_blck_mf_wnd_h5_datasets(
        h5_dir=h5_dir,
        data_keys=[dataset_key + '/' + freq_band],
        data_shape=(1,spatial_dim[0]*spatial_dim[1],window_size),
    )
    dataset = dataloader.dataset
    
    if trc_number not in dataset.file_trc_numbers:
        raise Exception(f"Recording {trc_number} is not contained in the dataset")
    
    # -- control: samples straight from h5 file --
    target_h5_path = os.path.join(h5_dir, f"trc_{trc_number}.h5")
    with h5py.File(target_h5_path, "r") as h5_file:
        control_data  = h5_file[dataset_key][freq_band][:,target_channel]
        recording_timestamps = h5_file['timestamps'][:]
        recording_windows = h5_file['windows'][:]
        
    # Get the timestamps of the recording windows
    window_timestamps = []
    for window in recording_windows:
        window_timestamps.append(recording_timestamps[
            (recording_timestamps > window[0]) & (recording_timestamps <= window[1])
        ])
    window_timestamps = np.concatenate(window_timestamps)
    # -----
    
    # -- actual: samples obtained through dataset --
    # Get the virtual indices of the dataset that contain samples belonging to the target recording
    local_trc_idx = dataset.file_trc_numbers.index(trc_number)
    trc_global_start_window_idx = dataset.cumulative_window_counts_across_files[local_trc_idx-1] if local_trc_idx > 0 else 0
    trc_global_end_window_idx = dataset.cumulative_window_counts_across_files[local_trc_idx] - 1
    trc_indices = [
        idx for idx, window_idx in enumerate(dataset.virtual_indices) if 
        window_idx is not None and trc_global_start_window_idx <= window_idx <= trc_global_end_window_idx
    ]
    
    # Check if all windows in the recording were found
    assert len(trc_indices) == len(recording_windows)
    
    # Get the target recording data samples from the dataset
    dataset_data = []
    for idx in trc_indices:
        data, _, _ = dataset[idx]
        dataset_data.append(data.numpy())
    dataset_data = np.concatenate(dataset_data, axis=0)[:, target_channel]
    
    # Check if a dataset sample is found for every timestamp part of a window
    assert len(dataset_data) == len(window_timestamps)
    # -----
    
    # Assert if the samples retreived through the dataset match those in the h5 file
    for window_timestamp, dataset_sample in zip(window_timestamps, dataset_data):
        sample_idx = np.where(recording_timestamps == window_timestamp)[0]
        control_sample = control_data[sample_idx]
        assert dataset_sample == control_sample
        
    print(f"Assertion for recording {trc_number}: {freq_band} passed!")
    
    
def get_paths(task: str):
    workspace_dir = '/home/peter/Documents/NIMBLE/ECoG_preprocessing'
    run_name = f"p_cutoff_o8_window_1o2_stepsize_o4_itter2"
    label_set_dir = os.path.join(workspace_dir, 'windowed_labeled', run_name)
    h5_dir = os.path.join(label_set_dir, task)
    data_split_path = os.path.join(label_set_dir, 'block_split.csv')

    return h5_dir, data_split_path


if __name__ == '__main__':
    print("Starting..")
    main()
    print("Done!")