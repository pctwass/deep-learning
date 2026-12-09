import os
import sys
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from dataset_classes.getters import get_blck_mf_wnd_h5_datasets
from dataset_classes.dataset_enums import SampleContext
from global_variables import *


task = 'velocity' 
freq_band = 'high gamma'
target_channel = 0 # relative inde

# Data properties
data_key = 'signal/' + freq_band
spatial_dim = (8,4) # width and height of the electrode grid, respectively
window_size_s = 0.2 # length of the neural recording windows
window_shift_s = 0.08 # shift of the windows (which is the same for the label windows and neural recording windows)
sample_rate = 125 # sample frequency of the h5 data

window_size = int(window_size_s * sample_rate)
window_overlap = int((window_size_s - window_shift_s) * sample_rate)
    

def main():
    h5_dir, block_registry_path = get_paths(task)
    
    dataloader, _, _ = get_blck_mf_wnd_h5_datasets(
        h5_dir=h5_dir,
        data_keys=[data_key],
        data_shape=(window_size,spatial_dim[0]*spatial_dim[1]),
        include_premovement=True
    )
    dataset = dataloader.dataset
    
    block_registry_df = pd.read_csv(block_registry_path, header=0, index_col=None, dtype=int)
    current_trc = 0
    
    # Prepare initial state
    n_samples = len(dataset)
    idx = 0 
    block_count = 0
    
    signal, _, context, premovement_signal = dataset[idx]
    block_samples = [signal.numpy().squeeze()]
    
    current_block = block_registry_df[block_registry_df['block_id'] == block_count].iloc[0]
    current_trc = current_block['trc_number']
    current_h5 = h5py.File(os.path.join(h5_dir, f'trc_{current_trc}.h5'), "r")
    
    window_offsets = iter(dataset.cumulative_window_counts_across_files)
    current_window_offset = 0
    
    while idx < n_samples-1:
        idx += 1
        # if idx == 4078:
        #     s=1
        signal, _, context, premovement_signal = dataset[idx]
        signal = signal.numpy().squeeze()
        signal = signal[window_overlap:]
        
        # If the block has not changed, append the signal and continue to the next sample
        if context !=  SampleContext.BLOCK_START.value:
            if context == SampleContext.MOVEMENT_START.value:
                if block_count == 23:
                    s=1
                block_samples.append(premovement_signal.numpy().squeeze()) # Between movements within the same block, added the premovement signal of the latter movement
            block_samples.append(signal) # Between movements within the same block, added the premovement signal of the latter movement
            continue
        
        # Prior block has been fully retreived, so display it
        h5_timestamps = current_h5['timestamps'][...]
        
        start_time_idx = np.searchsorted(h5_timestamps, current_block['start_tick'], side='left')
        end_time_idx = np.searchsorted(h5_timestamps, current_block['end_tick'], side='left')
        h5_data = current_h5[data_key][start_time_idx:end_time_idx+1, target_channel]
            
        end_time_h5 = h5_timestamps[end_time_idx]
        window_idx = dataset.virtual_indices[idx-1] - current_window_offset
        end_time_dataset = current_h5['windows'][window_idx][1]
        time_diff = end_time_h5 - end_time_dataset
        
        plot_signal(h5_data, block_samples, block_count, current_trc, time_diff)
        
        # Move to next block
        block_count += 1
        block_samples = [signal]
    
        current_block = block_registry_df[block_registry_df['block_id'] == block_count].iloc[0]
        if current_block['trc_number'] != current_trc:
            current_trc = current_block['trc_number']
            current_h5.close()
            current_h5 = h5py.File(os.path.join(h5_dir, f'trc_{current_trc}.h5'), "r")
            
            prior_offset = current_window_offset
            while current_window_offset == prior_offset:
                current_window_offset = next(window_offsets)
        
    # Display the final block
    plot_signal(h5_data, block_samples, block_count)
    current_h5.close()
    
    
def plot_signal(h5_data, block_samples, block_count, trc_number, time_diff):
    block_data = np.concatenate(block_samples, axis=0)[:, target_channel]
    h5_data = h5_data[-len(block_data):] # the h5 data contains the first premovement period of the block, this isn't needed for validation
    
    # figure, axes = plt.subplots(nrows=2, ncols=1)
    plt.plot(h5_data, color='red', label='h5 file')
    plt.plot(block_data, color='blue', label='data loader')
    
    plt.suptitle(f'block: {block_count} | trc: {trc_number} | time differnce: {time_diff} ms')
    plt.legend(title='source')
    plt.show()
    plt.clf()
    

def get_paths(task: str):
    run_name = f"p_cutoff_o8_window_1o2_stepsize_o4_itter2"
  
    project_dir = "/home/peter/Desktop/NIMBLE-ECoG_Pat3-2025-10-30"
    block_registry_path = os.path.join(project_dir, 'label_sets', run_name, 'movement_blocks.csv')
    
    workspace_dir = '/home/peter/Documents/NIMBLE/ECoG_preprocessing'
    label_set_dir = os.path.join(workspace_dir, 'windowed_labeled', run_name)
    h5_dir = os.path.join(label_set_dir, task)
    data_split_path = os.path.join(label_set_dir, 'block_split.csv')

    return h5_dir, block_registry_path


if __name__ == '__main__':
    print("Starting..")
    main()
    print("Done!")