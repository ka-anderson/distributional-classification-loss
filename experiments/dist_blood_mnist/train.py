import pathlib


from datasets.med_mnist import DatasetMedMNIST2D
from misc.helpers import generate_hyperparameter_set, repo_dir
from datasets.raw_datasets import RawDatasetMedMNIST
from models.simple_models import CustomResNet
from training.logger import MultiRunLogger
from training.test_interfaces.simple_test import ClassificationTestInterface
from training.train_interfaces.prob_training import RawProbabilisticClassificationTrainInterface
from training.trainer import run_training, seed_everything
import torch
from os.path import join

EXP_ID = str(pathlib.Path(__file__).parent.resolve()).split("/")[-1]

def folder_fn(lr_factor, kl_weight, seed, batchsize, mean_scale, train_set_size, latent_repetitions, target_std, div_estimation_strategy, epochs):
    return repo_dir("experiments", EXP_ID, "output", f"size{train_set_size}", f'lr{lr_factor}_kl{kl_weight}_bs{batchsize}_rep{latent_repetitions}_seed{seed}_scale{mean_scale}_var{target_std}_strat{div_estimation_strategy}')

def train(lr_factor, kl_weight, seed, batchsize, mean_scale, train_set_size, latent_repetitions, target_std, div_estimation_strategy, epochs, multi_run_logger):
    seed_everything(seed)

    data = RawDatasetMedMNIST(train_set_size=train_set_size, dataset_flag="bloodmnist")
    model = CustomResNet(size="18", in_dim=3, out_dim=16)

    optim = torch.optim.Adam(list(model.parameters()), lr=1/(10**lr_factor))

    train_interface = RawProbabilisticClassificationTrainInterface(
        optimizer=optim,
        encoder=model,
        raw_dataset=data,
        mean_scale=mean_scale,
        max_k=batchsize,
        kl_weight=kl_weight,
        std_warmup_epochs=min(1000, epochs//2),
        sampling_seed=seed,
        batchsize=batchsize,
        latent_repetitions=latent_repetitions,
        target_std=target_std,
        div_estimation_strategy=div_estimation_strategy,
    )

    test_interface = ClassificationTestInterface(
        model=model,
        dataset=DatasetMedMNIST2D(batch_size=1024, dataset_flag="bloodmnist"),
        include_training_set=False,
        save_best=False,
    )

    run_training(
        dataset=None,
        seed=seed,
        exp_id=EXP_ID,
        run_id=join(f"size{train_set_size}", f'lr{lr_factor}_kl{kl_weight}_bs{batchsize}_rep{latent_repetitions}_seed{seed}_scale{mean_scale}_var{target_std}_strat{div_estimation_strategy}'),
        epochs=epochs,
        eval_freq=10,
        save_model=False,
        save_model_freq=-1,

        use_tboard=True,
        train_interface=train_interface,
        test_interface=test_interface,
        multi_run_logger=multi_run_logger,
        profile_training=False,
    )



if __name__ == "__main__":
    kwarg_list = generate_hyperparameter_set({
        "train_set_size": [-1],
        "epochs": [200],
        "seed": [0, 42, 112],
        "batchsize": [256],
        "lr_factor": [4],

        "kl_weight": [128],
        "mean_scale": [64, 128],

        "latent_repetitions": [1, 4],
        "target_std": [.2, 16],

        "div_estimation_strategy": ["KDEa"],
    }, folder_fn_to_clean_for=folder_fn)
    kwarg_list += generate_hyperparameter_set({
        "train_set_size": [-1],
        "epochs": [200],
        "seed": [42, 112],
        "batchsize": [256],
        "lr_factor": [4],

        "kl_weight": [1, 64],
        "mean_scale": [64, 128],

        "latent_repetitions": [4, 16],
        "target_std": [.2, 16],

        "div_estimation_strategy": ["NNk"],
    }, folder_fn_to_clean_for=folder_fn)
    kwarg_list += generate_hyperparameter_set({
        "train_set_size": [-1],
        "epochs": [200],
        "seed": [42, 112],
        "batchsize": [256],
        "lr_factor": [4],

        "kl_weight": [1, 64],
        "mean_scale": [64, 128],

        "latent_repetitions": [1, 16],
        "target_std": [16],

        "div_estimation_strategy": ["nn"],
    }, folder_fn_to_clean_for=folder_fn)
    kwarg_list += generate_hyperparameter_set({
        "train_set_size": [-1],
        "epochs": [200],
        "seed": [42, 112],
        "batchsize": [256],
        "lr_factor": [4],

        "kl_weight": [128],
        "mean_scale": [128],

        "latent_repetitions": [4, 16],
        "target_std": [.05, .2],

        "div_estimation_strategy": ["kde"],
        # "div_estimation_strategy": ["KDEa", "NNk", "nn", "kde"],
    }, folder_fn_to_clean_for=folder_fn)
    print(len(kwarg_list))
 
    if False:
        multi_run_logger = MultiRunLogger(len(kwarg_list), notification_interval=30, use_discord=False)
        for kwargs in kwarg_list:
            train(multi_run_logger=multi_run_logger, **kwargs)




