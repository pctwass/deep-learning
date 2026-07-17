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

sys.path.append(str(Path(__file__).resolve().parents[2]))
from dataset_classes.getters import get_mf_wnd_h5_datasets
from architectures.continuous.CNN_FC import CNN_FC
from global_variables import *
from utils import transform_float_to_string
from dataset_classes.dataset_enums import LabelType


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
    use_last_checkpoint = False # if False, use best instead
    checkpoint_version = 39
    
    # Data properties
    dataset_key = 'signal'
    timestamps_key = 'timestamps'
    freq_ranges = ['high gamma', 'delta']
    target_bodypart = 'Wrist_R'
    spatial_dim = (8,4)
    sample_freq = 125
    neural_window_length_ms = 1200
    velocity_window_length_ms = 200
    window_step_size_ms = 200
    amplitude_cutoff = 0.5
    
    # Network properties
    n_freq_filters = 8
    freq_filter_length = 63
    n_spatial_filters = 4
    n_hidden_fc_connections = 4
    dropout_rates = (0.5,0.5,0.5)
    
    # Training properties
    loss_function = 'pearson_corr_loss' # MSE, pearson_corr_loss, cosine_loss, DM_loss
    data_split = (0.7,0.1,0.2) # train - val - test
    batch_size = 5
    max_epochs = 100
    learning_rate = 4e-3
    weight_decay = 1e-2

    label_set_string = f'nwl_{int(neural_window_length_ms)}ms-vwl_{int(velocity_window_length_ms)}ms-ss_{int(window_step_size_ms)}ms-ac_{transform_float_to_string(amplitude_cutoff)}'
    workspace_dir = '/home/peter/Documents/NIMBLE/ECoG_preprocessing'
    run_name = f"p_cutoff_o8_window_1o2_stepsize_o4_itter2"
    label_set_dir = os.path.join(workspace_dir, 'windowed_labeled', run_name)
    h5_dir = os.path.join(label_set_dir, task, label_set_string)
    movement_split_path = os.path.join(h5_dir, f'movement_split_{target_bodypart}.csv')

    project_dir = '/home/peter/Scripts/deep-learning/'
    log_folder = os.path.join('lightning_logs', 'train', task)
    model_save_dir = os.path.join(project_dir, 'saved_models', architecture)
    os.makedirs(model_save_dir, exist_ok=True)
    
    data_keys = [f'{dataset_key}/{freq_key}' for freq_key in freq_ranges]
    train_loader, val_loader, test_loader = get_mf_wnd_h5_datasets(
        h5_dir=h5_dir,
        data_keys=data_keys,
        timestamps_key=timestamps_key,
        movement_split_path=movement_split_path,
        batch_size=batch_size,
        label_type=LabelType.MultiCoordinate,
        target_label=target_bodypart,
        filter_NaN_labels=True,
        shuffle=True,
        window_is_exclusive=False,
        transform=transform
    )
    
    if load_from_checkpoint:
        checkpoint_to_load = 'last' if use_last_checkpoint else 'best'
        checkpoint_path = os.path.join(project_dir, log_folder, 'lightning_logs', f'version_{checkpoint_version}', 'checkpoints', f'{checkpoint_to_load}.ckpt')
        print(f"loading in {checkpoint_path} of version {checkpoint_version}")
        model = CNN_FC.load_from_checkpoint(checkpoint_path, learning_rate=learning_rate, weight_decay=weight_decay)
    else:
        model = CNN_FC(
            task=task,
            target=target_bodypart,
            spatial_dim=spatial_dim,
            n_freq_channels=len(freq_ranges),
            out_dim=2,
            amplitude_threshold=amplitude_cutoff,
            n_freq_filters=n_freq_filters,
            freq_filter_length=freq_filter_length,
            n_spatial_filters=n_spatial_filters,
            n_hidden_fc_connections=n_hidden_fc_connections,
            dropout_rates=dropout_rates,
            window_size=int(neural_window_length_ms / 1000 * sample_freq),
            loss_funct=loss_function,
            batch_size=batch_size,
            max_epochs=max_epochs,
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        
    checkpoint_callback = ModelCheckpoint(
        monitor="val_loss",     # name of the validation metric to monitor
        mode="min",         # "min" because lower val_loss is better
        save_top_k=1,       # save only the best model
        save_last=True,     # Also save the last checkpoint (filename = 'last.ckpt')
        filename="best",    # checkpoint filename
    )

    tb_logger = pl_loggers.TensorBoardLogger(save_dir=log_folder)
    trainer = lp.Trainer(
        max_epochs=max_epochs,
        accelerator="auto",
        devices=[0],
        strategy='auto',
        callbacks=[checkpoint_callback],
        logger=tb_logger
    )

    trainer.fit(
        model, 
        train_dataloaders=train_loader, 
        val_dataloaders=val_loader
    )

    model_save_name = f"model_weights_{task}_{datetime.now().strftime('%y-%m-%d-%H-%M')}.pt"
    hparams_save_name = f"hparams_{task}_{datetime.now().strftime('%y-%m-%d-%H-%M')}.yaml"

    # Load best checkpoint 
    best_checkpoint_path = os.path.join(project_dir, log_folder, 'lightning_logs', f'version_{tb_logger.version}', 'checkpoints', 'best.ckpt')
    model = CNN_FC.load_from_checkpoint(best_checkpoint_path, learning_rate=learning_rate)

    torch.save(model.state_dict(), os.path.join(model_save_dir, model_save_name))
    with open(os.path.join(model_save_dir, hparams_save_name), 'w') as f:
        yaml.dump(dict(model.hparams), f)

    trainer.test(model, dataloaders=test_loader)
