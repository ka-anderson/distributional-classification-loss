import logging
import pathlib

from datasets.med_mnist import DatasetMedMNIST2D
from misc.helpers import generate_hyperparameter_set, repo_dir
from models.simple_models import CustomResNet
from training.logger import ConsoleLogger, MultiRunLogger
from training.test_interfaces.simple_test import ClassificationTestInterface
from training.train_interfaces.prob_training import ProbabilisticClassificationTrainInterface
from training.trainer import run_training, seed_everything
import torch
from os.path import join

EXP_ID = str(pathlib.Path(__file__).parent.resolve()).split("/")[-1]

DATASETS = {} # dataset loading is very slow, retain loaded datasets over multiple runs

def folder_fn(lr_factor, kl_weight, seed, batchsize, mean_scale, train_set_size, latent_repetitions, target_std, div_estimation_strategy, epochs, std_warmup_epochs, id_only=False):
    id = join("img_size128", f"size{train_set_size}", f'lr{lr_factor}_kl{kl_weight}_bs{batchsize}_rep{latent_repetitions}_seed{seed}_scale{mean_scale}_var{target_std}_strat{div_estimation_strategy}')
    if id_only:
        return id
    return repo_dir("experiments", EXP_ID, "output", id)

def get_dataset(train_set_size, batchsize):
    key = f"{train_set_size}_{batchsize}"
    if key not in DATASETS:
        DATASETS[key] = DatasetMedMNIST2D(train_set_size=train_set_size, batch_size=batchsize, dataset_flag="pathmnist", img_size=128, num_workers=4)
        # DATASETS[key].preload_dataset(True)
        DATASETS[key].preload_dataset(False)
    else:
        ConsoleLogger.log(f"Using existing dataset for bs {batchsize}, train set size {train_set_size}.", level=logging.INFO)

    return DATASETS[key]

def train(lr_factor, kl_weight, seed, batchsize, mean_scale, train_set_size, latent_repetitions, target_std, div_estimation_strategy, epochs, std_warmup_epochs, multi_run_logger):
    seed_everything(seed)

    dataset = get_dataset(train_set_size, batchsize)
    model = CustomResNet(size="18", in_dim=3, out_dim=dataset.get_num_classes()*2)
    
    optim = torch.optim.Adam(list(model.parameters()), lr=1/(10**lr_factor))

    train_interface = ProbabilisticClassificationTrainInterface(
        optimizer=optim,
        encoder=model,
        mean_scale=mean_scale,
        num_labels=dataset.get_num_classes(),
        max_k=batchsize,
        kl_weight=kl_weight,
        std_warmup_epochs=std_warmup_epochs,
        latent_repetitions=latent_repetitions,
        target_std=target_std,
        div_estimation_strategy=div_estimation_strategy,
        zero_row_sum=False,
    )
    
    test_interface = ClassificationTestInterface(
        model=model,
        dataset=dataset,
        include_training_set=False,
        save_best=False,
    )

    run_training(
        dataset=dataset,
        seed=seed, 
        exp_id=EXP_ID,
        run_id=folder_fn(lr_factor, kl_weight, seed, batchsize, mean_scale, train_set_size, latent_repetitions, target_std, div_estimation_strategy, epochs, std_warmup_epochs, id_only=True), 
        epochs=epochs, 
        eval_freq=5,
        save_model=False,
        save_model_freq=-1,

        use_tboard=True,
        train_interface=train_interface,
        test_interface=test_interface,
        multi_run_logger=multi_run_logger,
    )


if __name__ == "__main__":
    kwarg_list = generate_hyperparameter_set({
        "seed": [0, 42, 112],
        "train_set_size": [-1],
        "epochs": [100],
        "std_warmup_epochs": [100],

        "lr_factor":[4],
        "batchsize": [180, 360], 

        "mean_scale": [64], 
        "target_std": [.2, 16], 
        "kl_weight": [.01, 16], 
        "latent_repetitions": [8],

        "div_estimation_strategy": ["nn"],
        # "div_estimation_strategy": ["NNk", "nn", "kde", "KDEa"],
    }, folder_fn_to_clean_for=folder_fn)


   
    multi_run_logger = MultiRunLogger(len(kwarg_list), notification_interval=30, use_discord=True, discord_message_id=f"pathmnist ki06")
    for kwargs in kwarg_list:
        train(multi_run_logger=multi_run_logger, **kwargs)