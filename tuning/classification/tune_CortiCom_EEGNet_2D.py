import os
import sys
import yaml
import torch
import optuna
import lightning.pytorch as lp

from pathlib import Path
from datetime import datetime
from torchvision import transforms
from lightning.pytorch import loggers as pl_loggers
from lightning.pytorch.callbacks import ModelCheckpoint
from optuna.importance import get_param_importances
from optuna.visualization import plot_param_importances

sys.path.append(str(Path(__file__).resolve().parents[2]))
from dataset_classes.getters import get_wnd_h5_datasets
from architectures.classification.EEGNet_2D import EEGNet
from global_variables import *


transform = transforms.Compose([ 
    # (T, Ch) --> (1, Ch, T)                            
    transforms.Lambda(lambda x: x.T),
    # transforms.Normalize((0.5,), (0.5,))
])


def objective(trial):
    print("Starting..")
    
    # Info
    architecture = 'EEGNet_2D'
    task = 'selecteer_rest'
    
    # Data properties
    dataset_key = 'signal'
    timestamps_key = 'timestamps'
    freq_ranges = ['full']
    spatial_dim = (4,8)
    neural_window_size = int(2.5 * 128) # in samples
    
    # Network properties
    # -- preset --
    n_freq_filters = 8
    freq_filter_length = 63
    n_spatial_filters = 2
    dropout_rate = 0.5
    
    # -- tunable --
    n_freq_filters = trial.suggest_int("n_freq_filters", 4, 92)
    freq_filter_length = trial.suggest_int("freq_filter_length", 21, 85, step=2) # filter length must be odd
    n_spatial_filters = trial.suggest_int("n_spatial_filters", 4, 32)
    dropout_rate = trial.suggest_float("dropout_rate", 0.1, 0.75)
    
    # Training properties
    # -- preset --
    loss_function = 'BCE' 
    data_split = (0.7,0.1,0.2) # train - val - test
    batch_size = 10
    max_epochs = 250
    learning_rate = 1e-4
    weight_decay = 1e-2
    
    # -- tunable
    batch_size = trial.suggest_int("batch_size", 2, 100)
    learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-1)
    weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-1)

    h5_dir = '/home/peter/Documents/CortiCom/h5_files/'
    h5_path = os.path.join(h5_dir, 'labeled_all_sessions.h5')

    project_dir = '/home/peter/Scripts/deep-learning/'
    model_save_dir = os.path.join(project_dir, 'saved_models', task, architecture)
    os.makedirs(model_save_dir, exist_ok=True)
    
    data_keys = [f'{dataset_key}/{freq_key}' for freq_key in freq_ranges]
    train_loader, val_loader, _ = get_wnd_h5_datasets(
        h5_path=h5_path, 
        data_split=data_split,
        batch_size=batch_size,
        data_keys=data_keys,
        timestamps_key=timestamps_key,
        shuffle=True,
        transform=transform
    )
    
    model = EEGNet(
        task = task,
        multi_label = False,
        spatial_dim = spatial_dim, 
        window_size = neural_window_size, 
        out_dim = 2, 
        n_freq_filters = n_freq_filters,
        n_spatial_filters = n_spatial_filters,
        freq_kernal_length = freq_filter_length,
        dropout_rate = dropout_rate,
        loss_funct = loss_function,
        lr = learning_rate, 
        weight_decay=weight_decay,
        plot_test_confusion_matrix=True
    )

    trainer = lp.Trainer(
        max_epochs=max_epochs,
        accelerator="auto",
        devices=[1],
        enable_progress_bar=True,
        logger=False
    )
    
    trainer.fit(model, train_loader, val_loader)
    
    return trainer.callback_metrics["val_loss"].item()
    

def main():
    project_dir = '/home/peter/Scripts/deep-learning/'
    study_results_dir = os.path.join(project_dir, 'optuna_results')
    
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=24,
        n_warmup_steps=50
    )
    
    study = optuna.create_study(direction="minimize", pruner=pruner)
    study.optimize(objective, n_trials=240)
    study_result_df = study.trials_dataframe()
    
    study_results_path = os.path.join(study_results_dir, datetime.now().strftime('%y-%m-%d-%H-%M') + '.csv')
    study_result_df.to_csv(study_results_path, header=True, index=True)
    
    hparam_importance = get_param_importances(study)
    print(hparam_importance)
  
    hparam_importance_fig = plot_param_importances(study)
    hparam_importance_fig.show()


if __name__ == "__main__":
    print("Starting..")
    main()
    print("Done!")
    