import os
import sys
import optuna
import lightning.pytorch as lp

from pathlib import Path
from datetime import datetime
from torchvision import transforms
from optuna.integration import PyTorchLightningPruningCallback
from optuna.importance import get_param_importances
from optuna.visualization import plot_param_importances

sys.path.append(str(Path(__file__).resolve().parents[2]))
from dataset_classes.getters import get_mf_wnd_h5_datasets
from architectures.continuous.CNN_FC import CNN_FC
from global_variables import *
from utils import transform_float_to_string
from dataset_classes.dataset_enums import LabelType


# class PatchedCallback(
#     optuna.integration.PyTorchLightningPruningCallback, lightning.Callback
# ):
#     pass


transform = transforms.Compose([
    # (T, Ch) --> (1, Ch, T)
    transforms.Lambda(lambda x: x.T),
    # transforms.Lambda(lambda x: x.reshape(1 , x.shape[0], x.shape[1])),
    # transforms.Normalize((0.5,), (0.5,))
])


def objective(trial):
    # Info
    architecture = 'CNN_FC'
    task = 'velocity'
    
    # Data properties
    dataset_key = 'signal'
    timestamps_key = 'timestamps'
    freq_ranges = ['high gamma', 'delta']
    target_bodypart = 'Wrist_R'
    spatial_dim = (8,4)
    sample_freq = 125
    neural_window_length_ms = 1200
    velocity_window_length_ms = 200
    window_step_size_ms = 80
    amplitude_cutoff = 0.5
    
    # Network properties
    # -- preset --
    n_freq_filters = 8
    freq_filter_length = 63
    n_spatial_filters = 4
    n_hidden_fc_connections = 16
    dropout_rates = (0.25,0.25,0.25) # (0.5,0.5,0.5)
    
    # -- tunable --
    # batch_size = trial.suggest_int("batch_size", 10, 100)
    n_freq_filters = trial.suggest_int("n_freq_filters", 4, 64)
    freq_filter_length = trial.suggest_int("freq_filter_length", 41, 125, step=2) # filter length must be odd
    n_spatial_filters = trial.suggest_int("n_spatial_filters", 4, 24)
    n_hidden_fc_connections = trial.suggest_int("n_hidden_fc_connections", 8, 128)
    # dropout_rate1 = trial.suggest_float("dropout_rate1", 0.1, 0.75)
    # dropout_rate2 = trial.suggest_float("dropout_rate2", 0.1, 0.75)
    # dropout_rate3 = trial.suggest_float("dropout_rate3", 0.1, 0.75)
    # dropout_rates = (dropout_rate1, dropout_rate2, dropout_rate3)
    
    # Learning properties
    # -- preset --
    loss_function = 'pearson_corr_loss' # MSE, pearson_corr_loss, cosine_loss, DM_loss
    data_split = (0.7,0.1,0.2) # train - val - test
    batch_size = 10 
    max_epochs = 100
    learning_rate = 1e-4
    weight_decay = 2e-2
    
    # -- tunable
    # batch_size = trial.suggest_int("batch_size", 2, 100)
    # learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-1, log=True)
    # weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-1)

    label_set_string = f'nwl_{int(neural_window_length_ms)}ms-vwl_{int(velocity_window_length_ms)}ms-ss_{int(window_step_size_ms)}ms-ac_{transform_float_to_string(amplitude_cutoff)}'
    h5_dir = get_paths(task, label_set_string)
    movement_split_path = os.path.join(h5_dir, f'movement_split_{target_bodypart}.csv')

    data_keys = [f'{dataset_key}/{freq_key}' for freq_key in freq_ranges]
    train_loader, val_loader, _ = get_mf_wnd_h5_datasets(
        h5_dir=h5_dir,
        movement_split_path=movement_split_path,
        batch_size=batch_size,
        data_keys=data_keys,
        timestamps_key=timestamps_key,
        label_type=LabelType.MultiCoordinate,
        target_label=target_bodypart,
        filter_NaN_labels=True,
        shuffle=True,
        transform=transform
    )
    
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
            max_epochs=max_epochs,
            lr=learning_rate,
            weight_decay=weight_decay,
    )

    trainer = lp.Trainer(
        max_epochs=max_epochs,
        accelerator="auto",
        devices=[1],
        enable_progress_bar=True,
        logger=False
    )

    trainer.fit(
        model, 
        train_dataloaders=train_loader, 
        val_dataloaders=val_loader
    )

    return trainer.callback_metrics["val_loss"].item()
    

def main():
    project_dir = '/home/peter/Scripts/deep-learning/'
    study_results_dir = os.path.join(project_dir, 'optuna_results')
    
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=12,
        n_warmup_steps=30
    )
    
    study = optuna.create_study(direction="minimize", pruner=pruner)
    study.optimize(objective, n_trials=120)
    study_result_df = study.trials_dataframe()
    
    study_results_path = os.path.join(study_results_dir, datetime.now().strftime('%y-%m-%d-%H-%M') + '.csv')
    study_result_df.to_csv(study_results_path, header=True, index=True)
    
    hparam_importance = get_param_importances(study)
    print(hparam_importance)
  
    hparam_importance_fig = plot_param_importances(study)
    hparam_importance_fig.show()
    
    
def get_paths(task: str, velocity_properties_str: str):
    workspace_dir = '/home/peter/Documents/NIMBLE/ECoG_preprocessing'
    run_name = f"p_cutoff_o8_window_1o2_stepsize_o4_itter2"
    label_set_dir = os.path.join(workspace_dir, 'windowed_labeled', run_name)
    h5_dir = os.path.join(label_set_dir, task, velocity_properties_str)

    return h5_dir


if __name__ == "__main__":
    print("Starting..")
    main()
    print("Done!")
