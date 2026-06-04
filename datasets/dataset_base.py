import logging
import os
from os.path import join
import shutil
from typing import Literal
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.data.distributed import DistributedSampler
import torchvision
from tqdm import tqdm
from datasets.transforms import TargetTransformIndexDatasetWrapper
from misc.helpers import data_dir, repo_dir
import torch
import numpy as np
from PIL import Image


from nn_density_accuracy_v3.training.logger import ConsoleLogger


DOWNLOAD_FOLDER = data_dir("dataset_downloads")
ENCODED_DATA_DIR = repo_dir("datasets", "encoded_dataset")

class CustomDataset:
    '''
    Wrapper for datasets to add 
    * training/test dataloaders
    * distributed sampler
    * options dict for the logger
    * train_set_size: option to retrieve a smaller training set
    * a method to preload the dataset (with an optional encoder)
    * train_transform (optional): custom transform/augmentation for the training set
    * train_target_transform_with_index: custom transform for the training targets (see transforms.py TargetTransformWithIndex)
    * return_index: get_item will return not only the default (e.g. <sample, label>), but <index, (sample, label)>, useful e.g. when encoding samples and saving them under their original name

    There are three stages to a dataset
    * child dataset: blank pytorch dataset class (Subclasses may, but don't have to, save them as self.child_test_ds),
    * wrapped child dataset: child dataset with adjusted training set size etc. (Subclasses must not override self.wrapped_child_test_ds),
    * dataset: instance of CustomDataset

    Three ways of preprocessing:
    * preload_dataset: move the dataset to the target device
    * preload_dataset_with_encoder: encode the dataset, keep the encoded version on the target device
    * encode_and_save_dataset: encode the dataset, save it to a temporary location (when the dataset is too large to be kept in memory)

    A child of this object must implement a _get_child_train_dataset and _get_child_test_dataset method, returning pytorch dataset classes, and possibly _get_child_ds_and_targets if the targets are not stored in the default variable
    Other methods are not meant to be overridden.

    Version 2: fixed subset indexing bug. Smaller trainsets made from subsets drew samples from the entire dataset in version 1!
    '''
    def __init__(self, ds_id: str, batch_size: int, num_workers=2, pin_memory=True, train_set_size=-1, train_transform=None, train_target_transform_with_index=None, return_index=False):
        if train_set_size != -1 and train_set_size < batch_size:
            ConsoleLogger.info(f"Batchsize ({batch_size}) can not be larger than the dataset size ({train_set_size}). Setting batchsize to its maximum value ({train_set_size}).")
            batch_size = train_set_size

        self.ds_id = ds_id
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.train_set_size = train_set_size
        self.train_transform = train_transform
        self.train_target_transform_with_index = train_target_transform_with_index
        self.return_index = return_index

        self.target_device = None

        self.datasetset_preloaded: dict[str, bool] = {}
        self.dataloaders: dict[str, DataLoader] = {}
        self.wrapped_child_datasets: dict[str, Dataset] = {}

        self.training_sampler = None
        self.test_sampler = None

        self.options = {
            "version": "2",
            "ds_id": self.ds_id,
            "batch_size": self.batch_size,
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "train_transform": self.train_transform,
            "train_target_transform_with_index": self.train_target_transform_with_index,
            "train_set_size": self.train_set_size,
            "return_index": self.return_index,
        }

    def get_num_classes(self) -> int:
        raise NotImplementedError

    def get_dataloader(self, train, num_replicas=1, rank=0, batchsize_override=None, drop_last=True):
        data_key = "train" if train else "test"

        if data_key in self.dataloaders and self.dataloaders[data_key] != None and batchsize_override == None:
            ConsoleLogger.log(f"Using existing {data_key} dataloader.")
            return self.dataloaders[data_key]

        self.init_wrapped_child_dataset(train)

        batchsize = self.batch_size if batchsize_override == None else batchsize_override
        ConsoleLogger.log(f"Creating {data_key} dataloader for batchsize {batchsize} (batchsize_override: {batchsize_override != None})")
        wrapped_child_ds = self.wrapped_child_datasets[data_key]

        if num_replicas == 1:
            dataloader = DataLoader(
                wrapped_child_ds,
                batch_size=batchsize,
                shuffle=train,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                drop_last=drop_last,
                persistent_workers=self.num_workers > 1 # starting at 2 workers, the init at the start of the epoch usually makes the model freeze for a few seconds
            )
        else:
            dataloader = DataLoader(
                wrapped_child_ds,
                sampler=DistributedSampler(wrapped_child_ds, num_replicas=num_replicas, rank=rank, shuffle=False, drop_last=False),
                batch_size=batchsize,
                shuffle=train,
                num_workers=0,
                pin_memory=False,
                drop_last=drop_last,
                persistent_workers=True, # more gpus - more effort to create the workers
            )

        # Push the preloaded dataset onto the GPU *after* creating the dataloader (can raise exceptions otherwise...)
        if data_key in self.datasetset_preloaded and self.datasetset_preloaded[data_key] == True:
            for sample in dataloader:
                for sample_component in sample:
                    if type(sample_component) == torch.Tensor:
                        sample_component = sample_component.to(self.target_device, non_blocking=True)
        
        if batchsize_override == None: # only save the dataloader if it matches the Dataset batchsize
            self.dataloaders[data_key] = dataloader

        return dataloader

    def init_wrapped_child_dataset(self, train):
        data_key = "train" if train else "test"

        if data_key not in self.wrapped_child_datasets or self.wrapped_child_datasets[data_key] == None:
            ConsoleLogger.log(f"Creating new {data_key} dataset.")
            child_ds = self._get_child_dataset(train)

            if train:
                if self.train_target_transform_with_index:
                    child_ds = TargetTransformIndexDatasetWrapper(target_transform_with_index=self.train_target_transform_with_index, base_ds=child_ds)

                if self.train_set_size > -1:    
                    ConsoleLogger.log(f"Using a subset of {self.train_set_size} samples")
                    base_ds, targets = self._get_child_ds_and_targets(child_ds)

                    train_indices = []
                    all_samples = np.arange(0, len(targets))
                    unique_targets, unique_target_counts = np.unique(targets, return_counts=True)
                    unique_targets, unique_target_counts = unique_targets[~np.isnan(unique_targets)], unique_target_counts[~np.isnan(unique_targets)]
                    assert len(unique_targets) <= self.train_set_size, f"train_set_size ({self.train_set_size}) can not be smaller than the number of classes ({len(unique_targets)})."


                    smallest_class_index = np.argmin(unique_target_counts)
                    assert self.train_set_size // len(unique_targets) <= unique_target_counts[smallest_class_index], f"Trying to select {self.train_set_size // len(unique_targets)} per class, but class {smallest_class_index} has only {unique_target_counts[smallest_class_index]} samples."

                    for target in unique_targets:
                        train_indices.extend(np.random.choice(all_samples[targets == target], size=(self.train_set_size//len(unique_targets)), replace=False))

                    if len(train_indices) != self.train_set_size:
                        ConsoleLogger.log(f"Unable to draw {self.train_set_size} balanced samples for {len(unique_targets)} classes, using train_set_size {len(train_indices)} instead.", level=logging.ERROR)

                    train_indices = torch.tensor(train_indices)
                    child_ds = Subset(dataset=base_ds, indices=train_indices)  

            if self.return_index:
                ConsoleLogger.log("Wrapping the dataset to return index, (item).", level=logging.INFO)
                child_ds = _DatasetWithIndex(child_ds)

            self.wrapped_child_datasets[data_key] = child_ds

        else: 
            # ConsoleLogger.log(f"{data_key} dataset already initialized.")
            pass
    
    def _get_child_ds_and_targets(self, child_ds):
        '''
        Since different torch datasets hide their targets in different places. Return the target array and the base ds (for subsets, this is the ds before it has been filtered)
        '''
        if hasattr(child_ds, "targets"):
            return child_ds, child_ds.targets
        if isinstance(child_ds, Subset):
            targets = torch.tensor(child_ds.dataset.targets, dtype=torch.float) # float to allow nan
            # set targets that are not in the subset to nan, so that they won't be found by the subset search
            mask_not_in_subset = ~torch.isin(torch.arange(len(targets)), torch.tensor(child_ds.indices))
            targets[mask_not_in_subset] = torch.nan 

            return child_ds.dataset, targets, 

        raise NotImplementedError(f"Unknown dataset class {child_ds.__class__}, unable to extract the targets for a balanced subset.")

    def _get_child_dataset(self, train) -> Dataset:
        '''
        Override this. Needs to use self.train_transform and self.train_label_transform for the training dataset
        '''
        raise NotImplementedError()


    # MARK: preloading and encoding
    def _init_preloading(self, train, target_device):
        '''
        Moving the data to the target device before creating the dataloader usually raises errors
        https://discuss.pytorch.org/t/cuda-initialization-error-when-dataloader-with-cuda-tensor/43390
        '''
        data_key = "train" if train else "test"
        self.datasetset_preloaded[data_key] = True
        if data_key in self.dataloaders: # key is not in dataloaders if the dataloader was a temporary batchsize override version
            ConsoleLogger.log(f"Deleting {data_key} dataloader.")
            del self.dataloaders[data_key] # delete the previous dataloader - if the dataset has been encoded, the old dataloader refers to the old unencoded dataset version
        self.target_device = target_device


    def preload_dataset(self, train, target_device="cuda"):
        data_key = "train" if train else "test"
        ConsoleLogger.log(f"Preloading the {data_key} dataset (no encoding).", level=logging.INFO)

        self.init_wrapped_child_dataset(train)
        self.wrapped_child_datasets[data_key] = _PreloadedDataset(self.wrapped_child_datasets[data_key])
        self._init_preloading(train, target_device)
        return self

    def preload_dataset_with_encoder(self, train, encoder, batchsize_override=None, target_device="cuda"):
        data_key = "train" if train else "test"
        ConsoleLogger.log(f"Preloading and encoding the {data_key} dataset.", level=logging.INFO)
        
        self.init_wrapped_child_dataset(train)
        self.wrapped_child_datasets[data_key] = _PreloadedDatasetWithEncoder(self.wrapped_child_datasets[data_key], self.get_dataloader(train, batchsize_override=batchsize_override), encoder, train and self.return_index)
        self._init_preloading(train, target_device)
        return self
    
    def encode_and_save_dataset(self, encoder, use_existing_folder=False, save_location=ENCODED_DATA_DIR):
        '''
        Use the encoder on the entire dataset, and save the result in a temporary folder (default is datasets/encoded_data), to be deleted later.

        Useful when there is some costly encoding required, but the dataset too large to be kept in memory.
        Note that it (currently) always encodes both train and test data, to avoid any confusion with two child_datasets for train/test data.
        
        * use_existing_folder: if False, it will always create a new dataset
        * encoder: 
            * default: applied to all input samples, in batches and after dataset transformation. 
            * if the encoder module has the attribute "use_raw_data", it will be given singular samples with no transformation instead (usually pil images). Dataset transformations are done on the encoded data
        '''

        if not use_existing_folder:
            if os.path.exists(save_location):
                ConsoleLogger.log(f"Deleting the previous content of the encoded data dir ({save_location})", logging.WARN)
                shutil.rmtree(save_location) # faster to delete the entire dir than every single file in it
            os.makedirs(save_location)

        for data_key, is_train in zip(["train", "test"], [True, False]):
            self.init_wrapped_child_dataset(is_train)
            dataset = self.wrapped_child_datasets[data_key]
            base_dataset, targets = self._get_child_ds_and_targets(dataset)
            base_ds_indices = None if not isinstance(dataset, Subset) else dataset.indices

            self.wrapped_child_datasets[data_key] = _SavedDatasetWithEncoder(base_dataset, self.get_dataloader(is_train), base_ds_labels=targets, encoder=encoder, subfolder=data_key, save_location=save_location, base_ds_indices=base_ds_indices)
            ConsoleLogger.log(f"Deleting {data_key} dataloader to incorporate changes to the {data_key} dataset.")
            del self.dataloaders[data_key]


class _DatasetWithIndex(Dataset):
    def __init__(self, base_ds) -> None:
        super().__init__()
        self.base_ds = base_ds

    def __len__(self):
        return len(self.base_ds)
    
    def __getitem__(self, index):
        return index, self.base_ds.__getitem__(index)


class _PreloadedDataset(Dataset):
    def __init__(self, base_ds) -> None:
        super().__init__()
        self.base_ds = base_ds

        self.items = []
        for i in tqdm(range(len(base_ds))):
            self.items.append(base_ds.__getitem__(i))

        self.options = {
            "base_ds": base_ds,
        }

    def __len__(self):
        return len(self.items)
    
    def __getitem__(self, index):
        return self.items[index]
    

class _PreloadedDatasetWithEncoder(Dataset):
    def __init__(self, base_ds, base_ds_dataloader, encoder, with_index):
        super().__init__()
        self.with_index = with_index

        item_list, label_list = [], []
        encoder.to("cuda")
        with torch.no_grad():
            if with_index:
                for _, items, labels in tqdm(base_ds_dataloader):
                    items = encoder(items.to("cuda"))
                    item_list.append(items)
                    label_list.append(labels)
            else:
                for items, labels in tqdm(base_ds_dataloader):
                    items = encoder(items.to("cuda"))
                    item_list.append(items)
                    label_list.append(labels)

        self.items = torch.cat(item_list).cpu() # raises Errors when kept on the gpu before dataloader init

        if len(label_list[0].shape) > 1:
            self.labels = torch.vstack(label_list)
        else:
            self.labels = torch.hstack(label_list)

        self.options = {
            "base_ds": base_ds,
            "encoder": encoder,
            "with_index": with_index,
        }    
    def __len__(self):
        return len(self.items)
    
    def __getitem__(self, index):
        if not self.with_index:
            return self.items[index], self.labels[index]
        return index, (self.items[index], self.labels[index])
    
    
class _SavedDatasetWithEncoder(Dataset):
    def __init__(self, base_ds, base_ds_dataloader, base_ds_labels, encoder: torch.nn.Module, subfolder, save_location, save_mode:Literal["pt", "jpeg"]="jpeg", base_ds_indices=None) -> None:
        '''
        * base_ds: instance of torch Datasets. For subsets, use the underlying full dataset and pass base_ds_indices.

        * version 2 provides a pt savemode. Default remains jpeg, since jpeg loading is just as fast as pt (for caltech 256x256 images)
        '''
        super().__init__()
        assert not isinstance(base_ds, Subset), "base_ds for _SavedDatasetWithEncoder cannot be a Subset. Pass the original dataset and the subset indices instead."
        assert save_mode in ["pt", "jpeg"]

        self.labels = base_ds_labels.to(torch.long) if isinstance(base_ds_labels, torch.Tensor) else torch.tensor(base_ds_labels, dtype=torch.long)
        self.target_folder = join(save_location, subfolder, save_mode)
        encoded_dataset_available = os.path.isdir(self.target_folder)
        self.base_ds_indices = base_ds_indices
        self.save_mode = save_mode

        if encoded_dataset_available:
            ConsoleLogger.log(f"Using encoded dataset from {self.target_folder}", logging.INFO)
        else:
            ConsoleLogger.log(f"Encoding the dataset and saving it to {self.target_folder}")
            encoder.to("cuda")
            os.makedirs(self.target_folder)

        printed_shape = False
        with torch.no_grad():
            if hasattr(encoder, "use_raw_data"):
                ConsoleLogger.log(f"Encoder {encoder.__class__} is build to be used on raw data.")

                self.dataset_transform = base_ds.transform

                if not encoded_dataset_available:
                    base_ds.transform = None
                    for item_index, (item, label) in tqdm(enumerate(base_ds), total=len(base_ds)):
                        if base_ds_indices is None or item_index in base_ds_indices:
                            encoded_item = encoder(item)

                            self._save_item(encoded_item, join(self.target_folder, f"{item_index}"))
                            # pil_image = Image.fromarray(encoded_item)
                            # pil_image.save(join(save_location, subfolder, f"{item_index}.jpeg"), "JPEG")
                            if not printed_shape:
                                ConsoleLogger.log(f"A sample of the new encoded dataset has shape {encoded_item.shape}")
                                printed_shape = True

                    base_ds.transform = self.dataset_transform # base_ds will not be needed further for this instance of _SavedDatasetWithEncoder, but might be used for another purpose (e.g. a test set)

            else: 
                ConsoleLogger.log(f"Encoder {encoder.__class__} is build to be used on batched and transformed data.")
                self.dataset_transform = None

                if not encoded_dataset_available:
                    for batch_index, (item_batch, _) in tqdm(enumerate(base_ds_dataloader), total=len(base_ds_dataloader)):
                        batch_size = item_batch.shape[0]

                        encoded_item_batch = encoder(item_batch.to("cuda"))
                        if not printed_shape:
                            ConsoleLogger.log(f"A batch of the new encoded dataset has shape {encoded_item_batch.shape}")
                            printed_shape = True
                            
                        for item_in_batch_index, encoded_item in enumerate(encoded_item_batch):
                            self._save_item(encoded_item, join(self.target_folder, f"{batch_index * batch_size + item_in_batch_index}"))
                            # pil_image = torchvision.transforms.functional.to_pil_image(item)
                            # pil_image.save(join(save_location, subfolder, f"{batch_index * batch_size + item_in_batch_index}.jpeg"), "JPEG")

        self.options = {
            "base_ds": base_ds,
            "encoder": encoder,
            "subfolder": subfolder,
            "encoded_dataset_available": encoded_dataset_available,
            "save_mode": save_mode,
            "version": "2",
        }    

    def _save_item(self, item, path):
        if self.save_mode == "pt":
            torch.save(item, path + ".pt")
        elif self.save_mode == "jpeg":
            # torchvision.io.write_jpeg(item.to(torch.uint8), join(ENCODED_DATA_DIR, subfolder, f"{batch_index * batch_size + item_in_batch_index}.jpeg"), quality=100) # does not accept 1 channel images
            # torchvision.utils.save_image(item, join(ENCODED_DATA_DIR, subfolder, f"{batch_index * batch_size + item_in_batch_index}.jpeg")) # slow
            pil_image = torchvision.transforms.functional.to_pil_image(item)
            pil_image.save(path + ".jpeg", "JPEG")
    

    def __len__(self):
        return len(self.labels) if self.base_ds_indices is None else len(self.base_ds_indices)
    
    def __getitem__(self, index):
        if self.base_ds_indices is not None:
            index = self.base_ds_indices[index]

        if self.save_mode == "jpeg":
            image = Image.open(join(self.target_folder, f"{index}.jpeg"))
        else:
            image = torch.load(join(self.target_folder, f"{index}.pt"), weights_only=False)

        if self.dataset_transform:
            return self.dataset_transform(image), self.labels[index]

        return image, self.labels[index]
