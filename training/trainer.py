from contextlib import nullcontext
import logging
import math
from typing import List
import torch
from datasets.dataset_base import CustomDataset
import os
from os.path import join
import numpy as np

from misc.helpers import repo_dir
from training.test_interfaces.test_interface_base import TestInterface
from .logger import ConsoleLogger, MultiRunLogger, TrainingLogger
from .train_interfaces.train_interface_base import TrainInterface
from torch.profiler import profile, record_function, ProfilerActivity

def run_training(
    seed: int,
    exp_id: str,
    run_id: str,
    epochs: int,
    train_interface: TrainInterface,
    dataset: CustomDataset|None,
    start_from_epoch: int = 0, 
    save_model: bool = True,
    save_model_freq: int = 0, 
    verbose_mode: bool = False,
    use_tboard: bool = False,
    lr_scheduler: torch.optim.lr_scheduler.LRScheduler|None|List[torch.optim.lr_scheduler.LRScheduler] = None,
    test_interface: TestInterface|None = None,
    eval_freq: int = 0,
    multi_run_logger: MultiRunLogger|None = None,
    epoch_progressbar = False,
    profile_training = False,
    ):
    '''
    * exp_id: parent folder the experiment
    * run_id: name of this run. Results are saved into exp_id/output/run_id
    * start_from_epoch: if the training process stopped at epoch n (loading model_n.pth), start_from_epoch would be n+1
    * debug_distributed: use the distributed method even for single gpu training
    * save_model_freq: save if epoch % save_model_freq == 0
    '''
    parameters = locals()

    run_id_marked = marked_run_id(run_id)
    folder = repo_dir("experiments", exp_id, "output", run_id_marked)

    seed_everything(seed)
    ConsoleLogger.log("Initializing single-GPU training", "Trainer")

    logger = TrainingLogger(folder, verbose=verbose_mode, multi_run_logger=multi_run_logger, use_epoch_progressbar=epoch_progressbar)
    logger.write_options(parameters)

    if multi_run_logger != None:
        multi_run_logger.next_run(epochs, f"{exp_id}/{run_id}")

    if lr_scheduler != None and type(lr_scheduler) != list:
        lr_scheduler = [lr_scheduler]
        

    train_interface.to("cuda")
    if test_interface != None:
        test_interface.to("cuda")

    if use_tboard:
        logger.init_tboard_writer() 

    model_saver = ModelSaver(folder, save_model_freq, active=save_model)

    if dataset != None: 
        dataloader = dataset.get_dataloader(train=True)
    else:
        dataloader = None
        
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) if profile_training else nullcontext() as profiler:
        for epoch in range(start_from_epoch, epochs):

            with record_function("trainer_train_interface") if not train_interface.USES_PROFILER else nullcontext():
                train_out = train_interface.train(dataloader, logger, epoch)

            if nan_values_in_metrics(train_out):
                ConsoleLogger.log(f"Stopping run ({folder}) because there are nan metrics.", level=logging.ERROR)
                break

            metrics = {f"trainI_{k}": v for k, v in train_out.items()}

            if test_interface != None and eval_freq != 0 and epoch % eval_freq == 0:
                with record_function("trainer_test_interface"):
                    with torch.no_grad():
                        test_out = test_interface.eval(logger)
                metrics.update({f"testI_{k}": v for k, v in test_out.items()})

            if lr_scheduler != None:
                for i, sched in enumerate(lr_scheduler):
                    metrics.update({f"lr_{i}": sched.get_last_lr()[0]})

            if save_model:
                with record_function("trainer_model_saving"):
                    model_saver.save_with_frequency(train_interface.get_learning_models(), model_postfix=epoch, epoch=epoch)

                    # save the partially trained model when an interface identifies a good model
                    for interface_name in ["trainI", "testI"]:
                        if f"{interface_name}_save_model" in metrics.keys():
                            model_saver.buffer_for_saving(train_interface.get_learning_models(), model_postfix=metrics[f"{interface_name}_save_model"])
                            del metrics[f"{interface_name}_save_model"] # tensorboard seems unable to handle string values

            if "trainI_save_model" in metrics.keys() or "testI_save_model" in metrics.keys(): # model saving deletes those keys
                ConsoleLogger.log("An interface tried to save a model, but model saving has been turned off.", level=logging.WARNING)
                if "trainI_save_model" in metrics.keys():
                    del metrics[f"trainI_save_model"]
                if "testI_save_model" in metrics.keys():
                    del metrics[f"testI_save_model"]

            with record_function("trainer_logger_step"):
                logger.step(epoch, metrics)
                
            if lr_scheduler != None:
                for sched in lr_scheduler:
                    sched.step()

    model_saver.buffer_for_saving(train_interface.get_learning_models(), "final")
    model_saver.save_all_buffered()
    logger.tboard_done()

    if profile_training:
        stats_file = join(folder, f"profile_stats.txt")
        with open(stats_file, 'w') as f:
            f.write(profiler.key_averages().table(sort_by="cpu_time_total", row_limit=2000))

    ConsoleLogger.log(f"Removing ! from run folder path {folder}.",  "Trainer")
    os.rename(folder, repo_dir("experiments", exp_id, "output", run_id))

    ConsoleLogger.log(f"Training done!", "Trainer", logging.INFO)

def marked_run_id(run_id):
    run_id_list = run_id.split("/")
    first_part = run_id_list[:-1]
    second_part = ["!" + run_id_list[-1]]
    return "/".join(first_part + second_part)

def nan_values_in_metrics(metrics_dict):
    for k, v in metrics_dict.items():
        if math.isnan(v):
            return True
    return False

# MARK: Model Saver
def only_when_active(func):
    def wrapper(*args, **kwargs):
        if args[0].active:
            return func(*args, **kwargs)
    return wrapper

class ModelSaver():
    def __init__(self, base_folder:str, save_model_freq:int, active:bool) -> None:
        self.active = active
        if active:
            self.base_folder = base_folder
            self.save_model_freq = save_model_freq
            self.buffered_model_dicts = {}

    @only_when_active
    def _init_folder(self):
        if not os.path.exists(join(self.base_folder, "model_weights_local")):
            os.makedirs(join(self.base_folder, "model_weights_local"))

    @only_when_active
    def save_single(self, model_dict, model_postfix):
        ConsoleLogger.log(f"Saving model(s) for postfix {model_postfix}.")
        self._init_folder()
        for name, model in model_dict.items():
            torch.save(model.state_dict(), join(self.base_folder, "model_weights_local", f'{name}_{model_postfix}.pth'))

    @only_when_active
    def save_with_frequency(self, model_dict, model_postfix, epoch):
        if (epoch != 0 or self.save_model_freq == 1) and self.save_model_freq != -1 and epoch % self.save_model_freq == 0:
            self.save_single(model_dict, model_postfix)

    @only_when_active
    def buffer_for_saving(self, model_dict, model_postfix):
        self.buffered_model_dicts[model_postfix] = model_dict

    @only_when_active
    def save_all_buffered(self):
        for postfix, model_dict in self.buffered_model_dicts.items():
            self.save_single(model_dict, postfix)

def seed_everything(seed):
    torch.manual_seed(seed)
    torch.random.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    np.random.seed(seed)



