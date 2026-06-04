from os import listdir, mkdir
from os.path import join
import numpy as np
import torchvision.datasets as datasets
from torch.utils.data import Dataset, Subset
from torchvision import transforms
from tqdm import tqdm
from PIL import Image

from datasets.dataset_base import CustomDataset, DOWNLOAD_FOLDER
from sklearn.model_selection import train_test_split

class DatasetCaltech256(CustomDataset):
    '''
    Downloaded from https://data.caltech.edu/records/nyy15-4j048, 
    This class expects images resized using save_scaled_version("size_256", size=256) 
    29780 samples
    '''
    def __init__(self, batch_size: int, train_ratio=.8, num_workers=2, pin_memory=True, train_set_size=-1, train_transform=None, return_index=False, train_target_transform_with_index=None):
        super().__init__("caltech256", batch_size, num_workers, pin_memory, train_set_size, train_transform, return_index=return_index, train_target_transform_with_index=train_target_transform_with_index)

        # torch Caltech256 class was buggy
        self.full_ds = datasets.ImageFolder(
            root=join(DOWNLOAD_FOLDER, "caltech256", "size_256"), 
            transform=transforms.ToTensor(),
        )

        labels = np.array([sample[1] for sample in self.full_ds.imgs])
        self.train_indeces, self.test_indeces = train_test_split(np.arange(labels.shape[0]), train_size=train_ratio, stratify=labels, random_state=0)

        self.options.update({
            "train_ratio": train_ratio,
        })

    def get_num_classes(self) -> int:
        return 256

    def _get_child_dataset(self, train) -> Dataset:
        return Subset(self.full_ds, self.train_indeces if train else self.test_indeces)
    

def save_scaled_version(new_folder, size=None, org_folder="256_ObjectCategories_org"):
    height = width = n = 0
    mkdir(join(DOWNLOAD_FOLDER, "caltech256", new_folder))
    for category in tqdm(listdir(join(DOWNLOAD_FOLDER, "caltech256", org_folder))):
        if size != None:
            mkdir(join(DOWNLOAD_FOLDER, "caltech256", new_folder, category))

        for file in listdir(join(DOWNLOAD_FOLDER, "caltech256", org_folder, category)):
            if file.endswith(".jpg"):
                image = Image.open(join(DOWNLOAD_FOLDER, "caltech256", org_folder, category, file))
                height += image.size[0]
                width += image.size[1]
                n+=1

                if size != None:
                    image = image.resize((size, size))
                    filename = file.split(".")[0]
                    image.save(join(DOWNLOAD_FOLDER, "caltech256", new_folder, category, f"{filename}.jpeg"))

    print(height/n, width/n)

if __name__ == "__main__":
    save_scaled_version("size_256", size=256)