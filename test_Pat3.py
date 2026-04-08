import os
import sys
import yaml
import torch
import pytorch_lightning as pl

from pathlib import Path
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from lightning.pytorch import loggers as pl_loggers

from dataset_classes.h5_datasets.multi_file_windowed_h5_dataset import MultiFileWindowedH5Dataset
from architectures.classification.EEGNet_2D import EEGNet

sys.path.append(str(Path(__file__).resolve().parents[1]))
from global_variables import test_recordings


def get_dataloaders(h5_dir, dataset_key: str, data_split : tuple[float,float,float] = (.7,.1,.2), batch_size=10):
    transform = transforms.Compose([ 
        # (T, Ch) --> (1, Ch, T)                            
        transforms.Lambda(lambda x: x.T),
        transforms.Lambda(lambda x: x.reshape( 1 , x.shape[0], x.shape[1])),
        # transforms.Normalize((0.5,), (0.5,))
    ])
    
    print("Loading data..")
    dataset = MultiFileWindowedH5Dataset(file_dir=h5_dir, dataset_key=dataset_key, transform=transform) 
    
    train_size = int(data_split[0] * len(dataset))
    val_size = int(data_split[1] * len(dataset))
    test_size = len(dataset) - train_size - val_size
    generator = torch.Generator().manual_seed(42)
    _, _, test_dataset = random_split(dataset, [train_size, val_size, test_size], generator=generator)
    
    # VALIDATION: for checkign if the Datasets work as expected
    # sample1 = train_dataset[0]
    # sample2 = train_dataset[int(len(train_dataset)/2)]
    # sample3 = train_dataset[len(train_dataset)-1]
    
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=40)

    return test_loader, test_dataset


if __name__ == "__main__":
    project_dir = '/home/peter/Scripts/deep-learning/'
    architecture = 'EEGNet_2D'
    dataset_key = 'signal/high gamma'
    task = 'lateral_3classes_pure'
    
    date_time_model = '26-03-04-16-21'
    hparam_path = os.path.join(project_dir, 'saved_models', architecture, f"hparams_{task}_{date_time_model}.yaml")
    model_path = os.path.join(project_dir, 'saved_models', architecture, f"model_weights_{task}_{date_time_model}.pt")
                              
    workspace_dir = '/home/peter/Documents/NIMBLE/ECoG_preprocessing'
    run_name = f"p_cutoff_o8_window_1o2_stepsize_o4"
    h5_dir = os.path.join(workspace_dir, 'windowed_labeled', run_name, task)
    
    test_loader, test_dataset = get_dataloaders(h5_dir, dataset_key, batch_size=100)
    
    labels = []
    for i in range(len(test_dataset)-1):
        _, label = test_dataset[i]
        labels.append(label)
    
    tb_logger = pl_loggers.TensorBoardLogger(save_dir=f"lightning_logs/test/{task}")
    trainer = pl.Trainer(
        max_epochs=15,
        accelerator="auto",
        devices=[0],
        logger=tb_logger
    )
    
    with open(hparam_path, 'r') as f:
        hparams = yaml.load(f, Loader=yaml.FullLoader)
    hparams['plot_test_confusion_matrix'] = True
    model = EEGNet(**hparams)
    model.load_state_dict(torch.load(model_path))
    
    trainer.test(model, dataloaders=test_loader)
    

