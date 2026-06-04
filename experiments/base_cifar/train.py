import pathlib


from datasets.cifar10 import DatasetCifar10, DatasetCifarClassSubset
from datasets.raw_datasets import RawDatasetCifar10
from misc.helpers import generate_hyperparameter_set
from models.simple_models import CustomResNet
from training.logger import MultiRunLogger
from training.test_interfaces.simple_test import ClassificationTestInterface
from training.train_interfaces.simple_training import ClassificationTrainInterface, RawDatasetClassificationTrainInterface
from training.trainer import run_training, seed_everything
import torch

EXP_ID = str(pathlib.Path(__file__).parent.resolve()).split("/")[-1]

def train(multi_run_logger, train_set_size, batch_size, lr_factor, seed):
    seed_everything(seed)

    model = CustomResNet(size="18", in_dim=3, out_dim=10)
    optim = torch.optim.Adam(list(model.parameters()), lr=1/(10**lr_factor))
    
    if train_set_size == batch_size:
        data = RawDatasetCifar10(train_set_size=train_set_size)
        train_interface = RawDatasetClassificationTrainInterface(
            optimizer=optim,
            model=model,
            loss_fn=torch.nn.CrossEntropyLoss(),
            raw_dataset=data,
            shuffle_batches=False,
        )
        dataset = None
    else:
        dataset = DatasetCifarClassSubset(labels_to_keep=range(10), batch_size=batch_size, train_set_size=train_set_size)
        train_interface = ClassificationTrainInterface(
        optimizer=optim,
        model=model,
        loss_fn=torch.nn.CrossEntropyLoss()
    )

    test_interface = ClassificationTestInterface(
        model=model,
        dataset=DatasetCifar10(batch_size=1024),
    )

    run_training(
        dataset=dataset,
        seed=0, 
        exp_id=EXP_ID,
        run_id=f'0_lr{lr_factor}_bs{batch_size}_seed{seed}_size{train_set_size}', 
        epochs=500, 
        eval_freq=10,
        save_model=False,
        multi_run_logger=multi_run_logger,

        use_tboard=True,
        train_interface=train_interface,
        test_interface=test_interface,
    )

if __name__ == "__main__":
    kwarg_list = generate_hyperparameter_set({
        "seed": [42, 112],
        "lr_factor": [4],
        "train_set_size": [200],
        "batch_size":[10],
    })

    # kwarg_list = generate_hyperparameter_set({
    #     "seed": [0],
    #     "lr_factor": [1, 2, 3, 4, 5, 6],
    #     # "train_set_size": [20],
    #     "train_set_size": [200, 1000, 2000],
    #     # "batch_size":[10, 20],
    #     "batch_size":[10, 20, 50, 100, 200],
    # })

    multi_run_logger = MultiRunLogger(len(kwarg_list), notification_interval=30, use_discord=False)
    for kwargs in kwarg_list:
        train(multi_run_logger=multi_run_logger, **kwargs)

