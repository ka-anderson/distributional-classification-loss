from typing import Literal
import numpy as np
import torch
import torchvision.datasets as datasets

from datasets.dataset_base import DOWNLOAD_FOLDER
from datasets.dataset_helpers import label_subset, norm_to_zero_one
from datasets.med_mnist import DatasetMedMNIST2D
from training.logger import ConsoleLogger

class CustomRawDataset:
    '''
    Minimal wrapper for datasets that only returns the full (sub)set of samples. Does not support batching, distributed training, dataset transformations.

    For very small datasets, skipping the dataloader makes the training faster. 
    '''
    def __init__(self, ds_id: str, train_set_size=-1, labels_to_keep=None) -> None:
        self.ds_id = ds_id
        self.train_set_size = train_set_size
        self.labels_to_keep = labels_to_keep
        self.data = {}

        self.options = {
            "ds_id": ds_id,
            "train_set_size": train_set_size,
            "labels_to_keep": labels_to_keep,
            "version": 3,
        }

    def get_data(self, train):
        self.init_data(train)
        return self.data["train" if train else "test"]

    def init_data(self, train):
        data_key = "train" if train else "test"
        if data_key not in self.data.keys() or self.data[data_key] == None:
            ConsoleLogger.log(f"Creating new {data_key} dataset.")
            data, targets = self._get_child_data(train)

            if (train and self.train_set_size != -1) or self.labels_to_keep != None:
                set_size = self.train_set_size if (train and self.train_set_size != -1) else data.shape[0]
                labels_to_keep = self.labels_to_keep if self.labels_to_keep != None else np.unique(targets)

                ConsoleLogger.log(f"Using a balanced set of {set_size} samples, labels {labels_to_keep}.")
                data, targets = label_subset(set_size, labels_to_keep, data, targets)

            self.data[data_key] = data, targets

        else:
            ConsoleLogger.log(f"{data_key} dataset already initialized.")


    def _get_child_data(self, train: bool):
        raise NotImplementedError()


class RawDatasetMNIST(CustomRawDataset):
    def __init__(self, train_set_size=-1, labels_to_keep=None) -> None:
        super().__init__("mnist", train_set_size, labels_to_keep)
    
    def _get_child_data(self, train: bool):
        dataset = datasets.MNIST(
            root=DOWNLOAD_FOLDER,
            train=train,
            download=True,
        )
        samples = norm_to_zero_one(dataset.data)
        return samples.unsqueeze(1).to(torch.float), dataset.targets
    
class RawDatasetCifar10(CustomRawDataset):
    def __init__(self, train_set_size=-1, labels_to_keep=None) -> None:
        super().__init__("cifar", train_set_size, labels_to_keep)
    
    def _get_child_data(self, train: bool):
        dataset = datasets.CIFAR10(
            root=DOWNLOAD_FOLDER,
            train=train,
            download=True,
        )
        
        data = torch.tensor(dataset.data).permute(0, 3, 1, 2) # originally np array
        samples = norm_to_zero_one(data)
        return samples.to(torch.float), torch.tensor(dataset.targets)
    
class RawDatasetMedMNIST(CustomRawDataset):
    def __init__(self, dataset_flag: Literal["pathmnist", "octmnist", "pneumoniamnist", "chestmnist", "dermamnist", "retinamnist", "breastmnist", "bloodmnist", "tissuemnist", "organamnist", "organcmnist", "organsmnist"], 
                img_size=28, train_set_size=-1, labels_to_keep=None) -> None:
        self.dataset_flag = dataset_flag
        self.img_size = img_size
        super().__init__("med_mnist", train_set_size, labels_to_keep)

        self.options.update({
            "dataset_flag": dataset_flag,
            "img_size": img_size,
        })
    
    def _get_child_data(self, train: bool):
        custom_ds = DatasetMedMNIST2D(batch_size=-1, dataset_flag=self.dataset_flag, img_size=self.img_size)
        
        custom_ds.init_wrapped_child_dataset(train)
        dataset, targets = custom_ds._get_child_ds_and_targets(custom_ds._get_child_dataset(train))

        samples = torch.tensor(dataset.imgs)
        if len(dataset.imgs.shape) == 4:
            samples = samples.permute(0, 3, 1, 2)

        samples = norm_to_zero_one(samples)

        return samples.to(torch.float), torch.tensor(targets).to(torch.long)
    

class RawDatasetRandom(CustomRawDataset):
    def __init__(self, train_set_size, sample_shape, generator_seed=0, label_dtype=torch.long, n_classes=2) -> None:
        '''
        * label_dtype: torch cross entropy expects float, div loss uses int
        '''
        super().__init__("random", train_set_size, None)

        self.sample_shape = sample_shape
        self.generator_seed = generator_seed
        self.label_dtype = label_dtype
        self.n_classes = n_classes
        self.options.update({
            "sample_shape": sample_shape,
            "generator_seed": generator_seed,
            "label_dtype": label_dtype,
            "n_classes": n_classes,
        })
    
    def init_data(self, train):
        if train:
            data_key = "train"
            generator_seed = self.generator_seed
        else:
            data_key = "test"
            generator_seed = self.generator_seed + 1

        data_key = "train" if train else "test"
        
        if data_key not in self.data.keys() or self.data[data_key] == None:
            ConsoleLogger.log(f"Creating new {data_key} dataset with {self.train_set_size} samples.")

            generator = torch.Generator().manual_seed(generator_seed)
            data = torch.randn((self.train_set_size, *self.sample_shape), generator=generator)
            targets = torch.randint(low=0, high=self.n_classes, size=(self.train_set_size,), generator=generator, dtype=self.label_dtype)

            self.data[data_key] = data, targets
        else:
            ConsoleLogger.log(f"{data_key} dataset already initialized.")