import os
import sys
import ast
import numpy as np
import numpy.ma as ma
import pandas as pd

from pathlib import Path
from torchvision import transforms
from pykalman import KalmanFilter

sys.path.append(str(Path(__file__).resolve().parents[2]))
from dataset_classes.h5_datasets.blocked_multi_file_windowed_h5_dataset import BlockedMultiFileWindowedH5Dataset
from global_variables import *


def get_datasets(h5_dir, dataset_key: str, data_split_path: str, window_blocks_path: str, batch_size=10):
    print("Loading data..")
    data_split_df = pd.read_csv(data_split_path, converters={"blocks": ast.literal_eval}, header=0, index_col=0)
    window_blocks_df = pd.read_csv(window_blocks_path, converters={"window_indices": ast.literal_eval}, dtype={'block_id': int}, header=0, index_col=None)
    
    val_window_blocks = window_blocks_df[window_blocks_df['block_id'].isin(data_split_df.loc['validation', 'blocks'])]['window_indices']
    test_window_blocks = window_blocks_df[window_blocks_df['block_id'].isin(data_split_df.loc['test', 'blocks'])]['window_indices']
    train_window_blocks = window_blocks_df[window_blocks_df['block_id'].isin(data_split_df.loc['train', 'blocks'])]['window_indices']
    
    val_dataset = BlockedMultiFileWindowedH5Dataset(file_dir=h5_dir, window_blocks=val_window_blocks, dataset_key=dataset_key) 
    test_dataset = BlockedMultiFileWindowedH5Dataset(file_dir=h5_dir, window_blocks=test_window_blocks, dataset_key=dataset_key) 
    train_dataset = BlockedMultiFileWindowedH5Dataset(file_dir=h5_dir, window_blocks=train_window_blocks, dataset_key=dataset_key) 
    
    # VALIDATION: for checkign if the Datasets work as expected
    data1, labels1 = train_dataset[0]
    sample2 = train_dataset[int(len(train_dataset)/2)]
    sample3 = train_dataset[len(train_dataset)-1]
    
    # train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=40) 
    # val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=40)
    # test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=40)

    return val_dataset, test_dataset, train_dataset


if __name__ == "__main__":
    print("Starting..")
    architecture = 'EEGNet_2D'
    dataset_key = 'signal/high gamma'
    task = 'velocity'
    
    workspace_dir = '/home/peter/Documents/NIMBLE/ECoG_preprocessing'
    run_name = f"p_cutoff_o8_window_1o2_stepsize_o4_itter2"
    label_set_dir = os.path.join(workspace_dir, 'windowed_labeled', run_name)
    h5_dir = os.path.join(label_set_dir, task)
    data_split_path = os.path.join(label_set_dir, 'block_split.csv') 
    window_blocks_path = os.path.join(label_set_dir, 'global_window_blocks.csv') 

    project_dir = '/home/peter/Scripts/deep-learning/'
    model_save_dir = os.path.join(project_dir, 'saved_models', architecture)
    os.makedirs(model_save_dir, exist_ok=True)

    val_set, test_set, train_set = get_datasets(
        h5_dir=h5_dir, 
        dataset_key=dataset_key,
        data_split_path=data_split_path,
        window_blocks_path=window_blocks_path,
        batch_size=100
    )
    
    test_block_0 = test_set[2]
    test_data, test_labels = test_block_0
    test_data = test_data.numpy()
    test_data = test_data[:,-1,:]
    test_labels = test_labels.numpy()
    
    train_block_0 = train_set[2]
    train_data, train_labels = train_block_0
    train_data = train_data.numpy()
    train_data = train_data[:,-1,:]
    train_labels = train_labels.numpy()
    
    n_timepoints = train_data.shape[0]
    n_channels = train_data.shape[1]
    n_velocity_dims = train_labels.shape[2] # should be 2
    
    for idx, bodypart in enumerate(limb_bodyparts):
        target_train_labels = train_labels[:, idx, :]
        target_test_labels = test_labels[:, idx, :]
    
        train_invalid_masked = ma.masked_invalid(target_train_labels)
        
        kf_state1 = KalmanFilter(
            n_dim_state = n_velocity_dims,
            n_dim_obs = n_velocity_dims,
            transition_matrices = np.eye(n_velocity_dims),
            observation_matrices = np.eye(n_velocity_dims)
        )
        
        kf_state = kf_state1.em(train_invalid_masked, n_iter=20)
        
        A = kf_state.transition_matrices
        Q = kf_state.transition_covariance
        
        valid_train_mask = ~np.isnan(target_train_labels).all(axis=1)
        if not valid_train_mask.any(axis=0):
            continue
        
        train_labels_valid = target_train_labels[valid_train_mask]
        train_data_valid = train_data[valid_train_mask]
        
        C = np.linalg.lstsq(train_labels_valid, train_data_valid, rcond=None)[0].T
        residual = train_data_valid - train_labels_valid @ C.T
        R = np.cov(residual.T)
        
        decoder = KalmanFilter(
            transition_matrices=A,
            observation_matrices=C,
            transition_covariance=Q,
            observation_covariance=R,
            initial_state_mean=np.zeros(n_velocity_dims),
            initial_state_covariance=np.eye(n_velocity_dims)
        )
        
        decoded_velocity, _ = decoder.filter(test_data)
        
        valid_test_mask = ~np.isnan(target_test_labels).any(axis=1)
        
        true_test_labels = target_test_labels[valid_test_mask]
        pred_test_labels = decoded_velocity[valid_test_mask]
        
        ss_res = np.sum((true_test_labels - pred_test_labels) ** 2)
        ss_tot = np.sum((true_test_labels - true_test_labels.mean(axis=0)) ** 2)
        r2 = 1 - ss_res / ss_tot
        
        print(f"Decoding R2 {bodypart}: {r2}")
        print(f"training: {valid_train_mask.sum()}, test: {valid_test_mask.sum()}")