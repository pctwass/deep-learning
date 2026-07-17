import os
import sys
import yaml
import torch
import lightning.pytorch as lp

from pathlib import Path
from datetime import datetime
from torchvision import transforms
from lightning.pytorch import loggers as pl_loggers
from lightning.pytorch.callbacks import ModelCheckpoint

sys.path.append(str(Path(__file__).resolve().parents[3]))
from dataset_classes.getters import get_mf_wnd_h5_datasets
from architectures.classification.CNN_FC import CNN_FC
from global_variables import *


transform = transforms.Compose([ 
    # (T, Ch) --> (1, Ch, T)                            
    transforms.Lambda(lambda x: x.T),
    # transforms.Normalize((0.5,), (0.5,))
])


if __name__ == "__main__":
    print("Starting..")
    
    # Info
    architecture = 'EEGNet_2D'
    task = 'follow-selecteer'
    
    # Continue from checkpoint
    load_from_checkpoint = False
    use_last_checkpoint = True
    checkpoint_version = 30
    
    # Data properties
    dataset_key = 'signal'
    timestamps_key = 'timestamps'
    freq_ranges = ['full']
    spatial_dim = (8,16)
    window_length_s = 3
    neural_window_size = int(window_length_s * 128) # in samples
    
    # Network properties
    n_freq_filters = 2
    freq_filter_length = 63
    n_spatial_filters = 1
    n_hidden_fc_connections = 3
    dropout_rates = (0.5,0.5,0.5)
    
    # Training properties
    loss_function = 'BCE' 
    data_split = (0.7,0.1,0.2) # train - val - test
    batch_size = 2
    max_epochs = 500
    learning_rate = 1e-4
    weight_decay = 1e-1

    label_string = f'window_{int(window_length_s*1000)}ms'
    h5_dir = f'/home/peter/Documents/CortiCom/h5_files/labeled/{task}/{label_string}/'

    project_dir = '/home/peter/Scripts/deep-learning/'
    log_folder = os.path.join('lightning_logs', 'train', task)
    model_save_dir = os.path.join(project_dir, 'saved_models', task, architecture)
    os.makedirs(model_save_dir, exist_ok=True)
    
    data_keys = [f'{dataset_key}/{freq_key}' for freq_key in freq_ranges]
    train_loader, val_loader, test_loader = get_mf_wnd_h5_datasets(
        h5_dir=h5_dir, 
        data_split=data_split,
        batch_size=batch_size,
        data_keys=data_keys,
        timestamps_key=timestamps_key,
        shuffle=True,
        transform=transform
    )
        
    model = CNN_FC(
        task = task,
        multi_label = False,
        spatial_dim = spatial_dim, 
        n_freq_channels=len(freq_ranges),
        window_size = neural_window_size, 
        out_dim = 2, 
        n_freq_filters = n_freq_filters,
        freq_filter_length = freq_filter_length,
        n_spatial_filters = n_spatial_filters,
        n_hidden_fc_connections=n_hidden_fc_connections,
        dropout_rates = dropout_rates,
        loss_funct = loss_function,
        batch_size=batch_size,
        max_epochs=max_epochs,
        lr = learning_rate, 
        weight_decay=weight_decay,
        plot_test_confusion_matrix=True
    )
    
    checkpoint_callback = ModelCheckpoint(
        monitor="val_loss",     # name of the validation metric to monitor
        mode="min",         # "min" because lower val_loss is better
        save_top_k=1,       # save only the best model
        save_last=True,     # Also save the last checkpoint (filename = 'last.ckpt')
        filename="best",    # checkpoint filename
    )

    tb_logger = pl_loggers.TensorBoardLogger(save_dir=f"lightning_logs/train/{task}")
    trainer = lp.Trainer(
        max_epochs=max_epochs,
        accelerator="auto",
        devices=[0],
        callbacks=[checkpoint_callback],
        logger=tb_logger,
    )
    
    trainer.fit(model, train_loader, val_loader)
    
    model_save_name = f"model_weights_{datetime.now().strftime('%y-%m-%d-%H-%M')}.pt"
    hparams_save_name = f"hparams_{datetime.now().strftime('%y-%m-%d-%H-%M')}.yaml"

    # Load best checkpoint 
    best_checkpoint_path = os.path.join(project_dir, log_folder, 'lightning_logs', f'version_{tb_logger.version}', 'checkpoints', 'best.ckpt')
    model = CNN_FC.load_from_checkpoint(best_checkpoint_path, learning_rate=learning_rate)
    
    torch.save(model.state_dict(), os.path.join(model_save_dir, model_save_name))
    with open(os.path.join(model_save_dir, hparams_save_name), 'w') as f:
        yaml.dump(dict(model.hparams), f)
    
    trainer.test(model, dataloaders=test_loader)
    