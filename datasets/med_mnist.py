import logging
from typing import Literal
from medmnist.dataset import MedMNIST2D
from medmnist.info import INFO as MEDMNIST_INFO
from datasets.dataset_base import CustomDataset, DOWNLOAD_FOLDER
from os.path import join
from torchvision import transforms

from training.logger import ConsoleLogger

import torchvision.datasets.utils as utils

def skip_integrity_check(*args):
    ConsoleLogger.log("Skipping the super slow integrity check...", level=logging.INFO)
    return True

class DatasetMedMNIST2D(CustomDataset):
    def __init__(self, batch_size: int, 
                 dataset_flag: Literal["pathmnist", "octmnist", "pneumoniamnist", "chestmnist", "dermamnist", 
                                       "retinamnist", "breastmnist", "bloodmnist", "tissuemnist", "organamnist", "organcmnist", "organsmnist"], 
                 img_size=28, num_workers: int=2, pin_memory=True, train_set_size=-1, train_set_size_per_class=-1, train_transform=None, train_target_transform_with_index=None):
        assert img_size in MedMNIST2D.available_sizes, f"image size {img_size} not supported, available sizes are {MedMNIST2D.available_sizes}."
        assert train_set_size == -1 or train_set_size_per_class == -1, "Can only set either train_set_size or train_set_size_per_class"

        utils.check_md5 = skip_integrity_check

        self.img_size = img_size
        self.dataset_flag = dataset_flag

        if train_set_size_per_class != -1:
            train_set_size = train_set_size_per_class * self.get_num_classes()

        super().__init__(ds_id='med_mnist', batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, train_set_size=train_set_size, train_target_transform_with_index=train_target_transform_with_index, train_transform=train_transform)
        self.options.update({
            "dataset_flag": dataset_flag,
            "train_set_size_per_class": train_set_size_per_class,
        })

    def get_num_classes(self) -> int:
        return len(MEDMNIST_INFO[self.dataset_flag]["label"].keys())

    def _get_child_dataset(self, train) -> MedMNIST2D:
        MedMNIST2D.flag = self.dataset_flag

        dataset = MedMNIST2D(
            split="train" if train else "val",
            download=True,
            size=self.img_size,
            root=join(DOWNLOAD_FOLDER, "med_mnist"),
            transform=transforms.ToTensor(),
        )
        dataset.flag = self.dataset_flag

        labels = dataset.labels
        if len(labels.shape) == 2 and labels.shape[1] == 1:
            dataset.labels = labels[:, 0]
            ConsoleLogger.log(f"Converting {labels.shape} shape labels for the {self.dataset_flag} data to {dataset.labels.shape} (train = {train}).")

        return dataset
    
    def _get_child_ds_and_targets(self, child_ds:MedMNIST2D):
        '''
        Contrary to pytorch datasets, MedMNIST stores targets as "labels"
        '''
        assert len(child_ds.labels.shape) == 1 or (len(child_ds.labels.shape) == 2 and child_ds.labels.shape[1] == 1)
        return child_ds, child_ds.labels if len(child_ds.labels.shape) == 1 else child_ds.labels[:, 0]
  