import pathlib


from datasets.raw_datasets import RawDatasetCifar10
from misc.helpers import generate_hyperparameter_set, repo_dir
from models.simple_models import CustomResNet
from training.logger import MultiRunLogger
from training.test_interfaces.raw_data import RawClassificationTestInterface
from training.train_interfaces.prob_training import RawProbabilisticClassificationTrainInterface
from models.divergence_loss import divergence_between_labels
from training.trainer import run_training, seed_everything
import torch
from os.path import join

EXP_ID = str(pathlib.Path(__file__).parent.resolve()).split("/")[-1]

def folder_fn(lr_factor, seed, batchsize, mean_scale, train_set_size, target_std, div_estimation_strategy, epochs, warmup_epochs, id_only=False):
    id = join("1", f"size{train_set_size}", f'lr{lr_factor}_bs{batchsize}_seed{seed}_scale{mean_scale}_var{target_std}_strat{div_estimation_strategy}')

    if id_only:
        return id
    return repo_dir("experiments", EXP_ID, "output", id)


def train(lr_factor, seed, batchsize, mean_scale, train_set_size, target_std, div_estimation_strategy, epochs, warmup_epochs, multi_run_logger):
    seed_everything(seed)

    data = RawDatasetCifar10(train_set_size=train_set_size)
    model = CustomResNet(size="18", in_dim=3, out_dim=10)
    
    optim = torch.optim.Adam(list(model.parameters()), lr=1/(10**lr_factor))

    train_interface = RawProbabilisticClassificationTrainInterfaceWIHTOUTKL(
        optimizer=optim,
        encoder=model,
        raw_dataset=data,
        mean_scale=mean_scale,
        max_k=batchsize,
        std_warmup_epochs=warmup_epochs,
        sampling_seed=seed,
        batchsize=batchsize,
        target_std=target_std,

        latent_repetitions=1,
        kl_weight=0,
        div_estimation_strategy=div_estimation_strategy,
    )
    
    test_interface = RawClassificationTestInterface(
        model=model,
        raw_dataset=data,
        num_classes=10,
    )

    run_training(
        dataset=None,
        seed=seed, 
        exp_id=EXP_ID,
        run_id=folder_fn(lr_factor, seed, batchsize, mean_scale, train_set_size, target_std, div_estimation_strategy, epochs, warmup_epochs, id_only=True), 
        epochs=epochs, 
        eval_freq=10,
        save_model=False,

        use_tboard=True,
        train_interface=train_interface,
        test_interface=test_interface,
        multi_run_logger=multi_run_logger,
    )
    
class RawProbabilisticClassificationTrainInterfaceWIHTOUTKL(RawProbabilisticClassificationTrainInterface):
    def minibatch(self, input_batch, label_batch, labels_one_hot, labels_one_hot_scaled, epoch): # pyright: ignore[reportIncompatibleMethodOverride]
        latent = self.model(input_batch)

        std = min(self.target_std, epoch/self.std_warmup_epochs * self.target_std) if self.std_warmup_epochs != 0 else self.target_std
        loss = divergence_between_labels(latent, label_batch, std, self.k, num_classes=self.num_labels, margin=self.mean_scale, strategy=self.div_estimation_strategy, kde_h=self.kde_h, labels_one_hot=labels_one_hot, zero_row_sum=self.zero_row_sum)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return -1, -1, loss

if __name__ == "__main__":
    # 20: 25k epochs, lr4, bs10
    # 200: 25k epochs, lr4, bs100
    # 2000: 10k epochs, lr4, bs100
    # -1: 500 epochs, lr4, bs100

    shared_pars = {
        # "seed": [0],
        "seed": [0, 42, 112],
        "lr_factor": [4],
        "mean_scale": [64],
        "div_estimation_strategy": ["nn"],

        "target_std": [.05, .2, 1, 16],
        # "div_estimation_strategy": ["NNk", "nn", "kde", "KDEa"],
    }

    # kwarg_list = generate_hyperparameter_set({
    #     "train_set_size": [20],
    #     "epochs": [25000],
    #     "warmup_epochs": [1000],
    #     "batchsize": [10],
    #     "target_std": [.2],
    # } | shared_pars, folder_fn_to_clean_for=folder_fn)

    # kwarg_list += generate_hyperparameter_set({
    #     "train_set_size": [200],
    #     "epochs": [25000],
    #     "warmup_epochs": [1000],
    #     "batchsize": [100],
    #     "target_std": [.05],
    # } | shared_pars, folder_fn_to_clean_for=folder_fn)

    # kwarg_list += generate_hyperparameter_set({
    #     "train_set_size": [2000],
    #     "epochs": [10000],
    #     "warmup_epochs": [1000],
    #     "batchsize": [100],
    #     "target_std": [16],
    # } | shared_pars, folder_fn_to_clean_for=folder_fn)

    kwarg_list = generate_hyperparameter_set({
        "train_set_size": [-1],
        "epochs": [500],
        "warmup_epochs": [200],
        "batchsize": [100],
        # "target_std": [.05],
    } | shared_pars, folder_fn_to_clean_for=folder_fn)


    multi_run_logger = MultiRunLogger(len(kwarg_list), notification_interval=30, use_discord=True, discord_message_id="ki06 22_0")
    for kwargs in kwarg_list:
        train(multi_run_logger=multi_run_logger, **kwargs)