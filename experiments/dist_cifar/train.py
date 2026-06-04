import pathlib


from datasets.cifar10 import DatasetCifar10
from datasets.raw_datasets import RawDatasetCifar10
from misc.helpers import generate_hyperparameter_set
from models.simple_models import CustomResNet
from training.logger import MultiRunLogger
from training.test_interfaces.simple_test import ClassificationTestInterface
from training.train_interfaces.prob_training import RawProbabilisticClassificationTrainInterface
from training.trainer import run_training, seed_everything
import torch
from os.path import join

EXP_ID = str(pathlib.Path(__file__).parent.resolve()).split("/")[-1]


def train(lr_factor, kl_weight, seed, batchsize, mean_scale, train_set_size, latent_repetitions, target_std, div_estimation_strategy, multi_run_logger):
    seed_everything(seed)

    data = RawDatasetCifar10(train_set_size=train_set_size)
    model = CustomResNet(size="18", in_dim=3, out_dim=20)
    
    optim = torch.optim.Adam(list(model.parameters()), lr=1/(10**lr_factor))

    train_interface = RawProbabilisticClassificationTrainInterface(
        optimizer=optim,
        encoder=model,
        raw_dataset=data,
        mean_scale=mean_scale,
        max_k=batchsize,
        kl_weight=kl_weight,
        std_warmup_epochs=1000,
        sampling_seed=seed,
        batchsize=batchsize,
        latent_repetitions=latent_repetitions,
        target_std=target_std,
        div_estimation_strategy=div_estimation_strategy,
    )
    
    test_interface = ClassificationTestInterface(
        model=model,
        dataset=DatasetCifar10(batch_size=1024),
        include_training_set=False,
        save_best=False,
    )

    run_training(
        dataset=None,
        seed=seed, 
        exp_id=EXP_ID,
        run_id=join(f"size{train_set_size}", f'lr{lr_factor}_kl{kl_weight}_bs{batchsize}_rep{latent_repetitions}_seed{seed}_scale{mean_scale}_var{target_std}_strat{div_estimation_strategy}'), 
        epochs=500, 
        eval_freq=10,
        save_model=False,
        save_model_freq=-1,

        use_tboard=True,
        train_interface=train_interface,
        test_interface=test_interface,
        multi_run_logger=multi_run_logger,
    )
    

if __name__ == "__main__":

    kwarg_list = generate_hyperparameter_set({
        # "seed": [0],
        "seed": [0, 42, 112],
        "lr_factor": [4],
        "kl_weight": [64],
        "mean_scale": [64],
        "target_std": [.05, 1],
        "train_set_size": [-1],
        "latent_repetitions": [4, 1],
        "batchsize": [100],
        "div_estimation_strategy": ["NNk", "nn", "kde", "KDEa"],
    })


    multi_run_logger = MultiRunLogger(len(kwarg_list), notification_interval=30, use_discord=False)
    for kwargs in kwarg_list:
        train(multi_run_logger=multi_run_logger, **kwargs)




