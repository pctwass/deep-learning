import os
import sys
import yaml
import torch
import pytorch_lightning as pl

from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from lightning.pytorch import loggers as pl_loggers

from dataset_classes.h5_datasets.multi_file_windowed_h5_dataset import MultiFileWindowedH5Dataset
from architectures.EEGNet_2D import EEGNet

sys.path.append(str(Path(__file__).resolve().parents[1]))
from global_variables import test_recordings


def get_dataloaders(test_numbers, batch_size=10):
    transform = transforms.Compose([ 
        # (T, Ch) --> (1, Ch, T)                            
        transforms.Lambda(lambda x: x.T),
        transforms.Lambda(lambda x: x.reshape( 1 , x.shape[0], x.shape[1])),
    ])
    
    test_data_paths = [os.path.join(h5_dir, f'preprocessed_trc_{num}.h5') for num in test_numbers]

    print("Loading data..")
    test_dataset = MultiFileWindowedH5Dataset(file_paths=test_data_paths, dataset_key='signal/high gamma', transform=transform) 
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=40)

    return test_loader


if __name__ == "__main__":
    project_dir = '/home/peter/Scripts/deep-learning/'
    architecture = 'EEGNet_2D'
    task = 'lateral_2classes'
    date_time_model = '26-02-18-09-51'
    hparam_path = os.path.join(project_dir, 'saved_models', architecture, f"hparams_{task}_{date_time_model}.yaml")
    model_path = os.path.join(project_dir, 'saved_models', architecture, f"model_weights_{task}_{date_time_model}.pt")
                              
    workspace_dir = '/home/peter/Documents/NIMBLE/ECoG_preprocessing'
    run_name = f"p_cutoff_o8_window_1o2_stepsize_o4"
    h5_dir = os.path.join(workspace_dir, 'windowed_labeled', run_name, task)
    
    test_loader = get_dataloaders(test_recordings, batch_size=10)
    
    tb_logger = pl_loggers.TensorBoardLogger(save_dir=f"lightning_logs/test/{task}")
    trainer = pl.Trainer(
        max_epochs=15,
        accelerator="auto",
        devices=[1],
        logger=tb_logger
    )
    
    with open(hparam_path, 'r') as f:
        hparams = yaml.load(f, Loader=yaml.FullLoader)
    hparams['plot_test_confusion_matrix'] = True
    model = EEGNet(**hparams)
    model.load_state_dict(torch.load(model_path))
    
    trainer.test(model, dataloaders=test_loader)
    

