import torchvision.datasets as datasets
from torchvision import transforms
from torch.utils.data import Dataset


from datasets.dataset_base import CustomDataset, DOWNLOAD_FOLDER

class DatasetCifar10(CustomDataset):
    def __init__(self, batch_size: int, num_workers: int=2, pin_memory=False, train_set_size=-1, train_transform=None, train_target_transform_with_index=None, return_index=False):
        super().__init__(ds_id='cifar', batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, train_set_size=train_set_size, train_transform=train_transform, train_target_transform_with_index=train_target_transform_with_index, return_index=return_index)

    def _get_child_dataset(self, train) -> Dataset:
        return datasets.CIFAR10(
            root=DOWNLOAD_FOLDER,
            train=train,
            download=True,
            transform=self._get_transform(train=train),
        )

    def get_num_classes(self) -> int:
        return 10

    def _get_transform(self, train):
        if train and self.train_transform != None:
            return self.train_transform
        
        return_transform = []
        return_transform.append(transforms.ToTensor())

        return transforms.Compose(return_transform)