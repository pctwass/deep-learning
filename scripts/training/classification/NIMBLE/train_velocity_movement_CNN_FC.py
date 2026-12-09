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
    architecture = 'CNN_FC'
    task = 'velocity_movement'
    
    # Continue from checkpoint
    load_from_checkpoint = False
    use_last_checkpoint = True
    checkpoint_version = 23
    
    # Data properties
    dataset_key = 'signal'
    timestamps_key = 'timestamps'
    target_bodypart = None
    freq_ranges = ['high gamma']
    spatial_dim = (4,8)
    sample_freq = 125
    neural_window_length_ms = 1600
    velocity_window_length_ms = 1200
    neural_window_offset = 40
    
    # Network properties
    n_freq_filters = 2
    freq_filter_length = 63 # should always be an odd number
    n_spatial_filters = 2
    n_hidden_fc_connections = 4
    dropout_rates = (0.5,0.5,0.5)
    
    # Training properties
    loss_function = 'BCE' 
    data_split = (0.7,0.1,0.2) # train - val - test
    batch_size = 5
    max_epochs = 250
    learning_rate = 5e-4
    weight_decay = 1e-1

    # File paths
    label_set_string = f'nwl_{int(neural_window_length_ms)}ms-vwl_{int(velocity_window_length_ms)}ms-offset_{int(neural_window_offset)}ms'
    workspace_dir = '/home/peter/Documents/NIMBLE/ECoG_preprocessing'
    run_name = f"p_cutoff_o8_window_1o2_stepsize_o4_itter2"
    label_set_dir = os.path.join(workspace_dir, 'windowed_labeled', run_name)
    h5_dir = os.path.join(label_set_dir, task, label_set_string)

    project_dir = '/home/peter/Scripts/deep-learning/'
    log_folder = os.path.join('lightning_logs', 'train', task)
    model_save_dir = os.path.join(project_dir, 'saved_models', task, architecture)
    os.makedirs(model_save_dir, exist_ok=True)
    
    data_keys = [f'{dataset_key}/{freq_key}' for freq_key in freq_ranges]
    train_loader, val_loader, test_loader = get_mf_wnd_h5_datasets(
        h5_dir=h5_dir,
        data_keys=data_keys,
        timestamps_key=timestamps_key,
        batch_size=batch_size,
        target_label=target_bodypart,
        filter_NaN_labels=False,
        shuffle=True,
        transform=transform
    )
    
    if load_from_checkpoint:
        checkpoint_to_load = 'last' if use_last_checkpoint else 'best'
        checkpoint_path = os.path.join(project_dir, log_folder, 'lightning_logs', f'version_{checkpoint_version}', 'checkpoints', f'{checkpoint_to_load}.ckpt')
        print(f"loading in {checkpoint_path} of version {checkpoint_version}")
        model = CNN_FC.load_from_checkpoint(checkpoint_path, learning_rate=learning_rate, weight_decay=weight_decay)
    else:
        model = CNN_FC(
            task = task,
            dataset_str = label_set_string,
            multi_label = False,
            spatial_dim = spatial_dim, 
            n_freq_channels=len(freq_ranges),
            window_size = int(neural_window_length_ms / 1000 * sample_freq), 
            out_dim = 2, 
            n_freq_filters = n_freq_filters,
            freq_filter_length = freq_filter_length,
            n_spatial_filters = n_spatial_filters,
            n_hidden_fc_connections= n_hidden_fc_connections,
            dropout_rates = dropout_rates,
            loss_funct = loss_function,
            batch_size=batch_size,
            max_epochs=max_epochs,
            lr = learning_rate, 
            weight_decay=weight_decay,
            plot_test_confusion_matrix=True
        )
    
    checkpoint_callback = ModelCheckpoint(
        monitor="val/accuracy",     # name of the validation metric to monitor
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
    model = CNN_FC.load_from_checkpoint(best_checkpoint_path, learning_rate=learning_rate, weight_decay=weight_decay)
    
    torch.save(model.state_dict(), os.path.join(model_save_dir, model_save_name))
    with open(os.path.join(model_save_dir, hparams_save_name), 'w') as f:
        yaml.dump(dict(model.hparams), f)
    
    trainer.test(model, dataloaders=test_loader)
    