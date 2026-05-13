import os
import sys
import yaml
import torch
import lightning.pytorch as lp

from pathlib import Path
from datetime import datetime
from torchvision import transforms
from lightning.pytorch import loggers as pl_loggers

sys.path.append(str(Path(__file__).resolve().parents[2]))
from dataset_classes.getters import get_blck_mf_wnd_h5_datasets
from architectures.continuous.CNN_FC import CNN_FC
from global_variables import *


transform = transforms.Compose([
    # (T, Ch) --> (1, Ch, T)
    transforms.Lambda(lambda x: x.T),
    # transforms.Lambda(lambda x: x.reshape(1 , x.shape[0], x.shape[1])),
    # transforms.Normalize((0.5,), (0.5,))
])

if __name__ == "__main__":
    print("Starting..")

    # Info
    architecture = 'CNN_FC'
    task = 'velocity'
    
    # Continue from checkpoint
    load_from_checkpoint = False
    version = 24
    epoch = 181
    step = 1026116
    
    # Data properties
    dataset_key = 'signal'
    freq_ranges = ['high gamma', 'delta']
    target_bodypart = 'Wrist_L'
    spatial_dim = (8,4)
    window_size = 25
    
    # Network properties
    batch_size = 10
    n_freq_filters = 125
    freq_filter_length = 63
    n_spatial_filters = 72
    n_hidden_fc_connections = 128
    dropout_rates=(0.1,0.1,0.1)
    
    # Training properties
    learning_rate = 1e-4
    weight_decay = 0.025

    workspace_dir = '/home/peter/Documents/NIMBLE/ECoG_preprocessing'
    run_name = f"p_cutoff_o8_window_1o2_stepsize_o4_itter2"
    label_set_dir = os.path.join(workspace_dir, 'windowed_labeled', run_name)
    h5_dir = os.path.join(label_set_dir, task)
    data_split_path = os.path.join(label_set_dir, 'block_split_Wrist_L.csv')

    project_dir = '/home/peter/Scripts/deep-learning/'
    model_save_dir = os.path.join(project_dir, 'saved_models', architecture)
    os.makedirs(model_save_dir, exist_ok=True)
    
    if load_from_checkpoint:
        checkpoint_path = os.path.join(
            project_dir, 'lightning_logs', 'train', task, 'lightning_logs', f'version_{version}', 'checkpoints', f'epoch={epoch}-step={step}.ckpt'
        )

    data_keys = [f'{dataset_key}/{freq_key}' for freq_key in freq_ranges]
    val_loader, test_loader, train_loader = get_blck_mf_wnd_h5_datasets(
        h5_dir=h5_dir,
        data_keys=data_keys,
        data_split_path=data_split_path,
        data_shape=(len(freq_ranges),spatial_dim[0]*spatial_dim[1],window_size),
        batch_size=batch_size,
        target_bodypart=target_bodypart,
        transform=transform
    )
    
        
    if load_from_checkpoint:
        model = CNN_FC.load_from_checkpoint(checkpoint_path)
    else:
        model = CNN_FC(
            task=task,
            spatial_dim=spatial_dim,
            n_freq_channels=len(freq_ranges),
            out_dim=2,
            n_freq_filters=n_freq_filters,
            freq_filter_length=freq_filter_length,
            n_spatial_filters=n_spatial_filters,
            n_hidden_fc_connections=n_hidden_fc_connections,
            dropout_rates=dropout_rates,
            window_size=window_size,
            loss_funct='cosine_loss',
            lr=learning_rate,
            weight_decay=weight_decay,
            use_premovements=False,
            use_blocks=False
        )

    tb_logger = pl_loggers.TensorBoardLogger(save_dir=f"lightning_logs/train/{task}")
    trainer = lp.Trainer(
        max_epochs=1000,
        accelerator="auto",
        devices=[3],
        strategy='auto',
        logger=tb_logger
    )

    trainer.fit(
        model, 
        train_dataloaders=train_loader, 
        val_dataloaders=val_loader
    )

    model_save_name = f"model_weights_{task}_{datetime.now().strftime('%y-%m-%d-%H-%M')}.pt"
    hparams_save_name = f"hparams_{task}_{datetime.now().strftime('%y-%m-%d-%H-%M')}.yaml"

    torch.save(model.state_dict(), os.path.join(model_save_dir, model_save_name))
    with open(os.path.join(model_save_dir, hparams_save_name), 'w') as f:
        yaml.dump(dict(model.hparams), f)

    trainer.test(model, dataloaders=test_loader)
