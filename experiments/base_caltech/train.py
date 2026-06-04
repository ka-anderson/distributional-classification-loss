import pathlib


from datasets.caltech256 import DatasetCaltech256
from misc.helpers import generate_hyperparameter_set, repo_dir
from models.simple_models import CustomResNet
from training.logger import MultiRunLogger
from training.test_interfaces.simple_test import ClassificationTestInterface
from training.train_interfaces.simple_training import ClassificationTrainInterface
from training.trainer import run_training, seed_everything
import torch
from os.path import join

EXP_ID = str(pathlib.Path(__file__).parent.resolve()).split("/")[-1]

def folder_fn(train_set_size, batch_size, lr_factor, epochs, seed, id_only=False):
    id = join(f"size{train_set_size}", f'lr{lr_factor}_bs{batch_size}_seed{seed}_size{train_set_size}')
    if id_only:
        return id
    return repo_dir("experiments", EXP_ID, "output", id)

def train(multi_run_logger, train_set_size, batch_size, lr_factor, epochs, seed):
    seed_everything(seed)

    dataset = DatasetCaltech256(batch_size=batch_size, num_workers=4, train_set_size=train_set_size)
    model = CustomResNet(size="18", in_dim=3, out_dim=dataset.get_num_classes())
    optim = torch.optim.Adam(list(model.parameters()), lr=1/(10**lr_factor))
    
    train_interface = ClassificationTrainInterface(
        optimizer=optim,
        model=model,
        loss_fn=torch.nn.CrossEntropyLoss()
    )

    test_interface = ClassificationTestInterface(
        model=model,
        dataset=DatasetCaltech256(batch_size=1024),
    )

    run_training(
        dataset=dataset,
        seed=0, 
        exp_id=EXP_ID,
        run_id=folder_fn(train_set_size, batch_size, lr_factor, epochs, seed, id_only=True), 
        epochs=epochs, 
        eval_freq=5,
        save_model=False,
        multi_run_logger=multi_run_logger,

        use_tboard=True,
        train_interface=train_interface,
        test_interface=test_interface,
    )

if __name__ == "__main__":
    kwarg_list = generate_hyperparameter_set({
        "seed": [42, 112],
        "train_set_size": [-1],
        "epochs": [40],
        "lr_factor": [5],
        "batch_size":[16],
    }, folder_fn_to_clean_for=folder_fn)

    multi_run_logger = MultiRunLogger(len(kwarg_list), notification_interval=30, use_discord=False)
    for kwargs in kwarg_list:
        train(multi_run_logger=multi_run_logger, **kwargs)

