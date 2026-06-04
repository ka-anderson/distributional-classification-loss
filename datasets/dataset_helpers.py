import logging
import numpy as np
import torch

from training.logger import ConsoleLogger


def label_subset(set_size, labels_to_keep, data, labels):
    samples_per_label = np.inf
    for label in labels_to_keep:
        samples_per_label = np.minimum(samples_per_label, (labels==label).sum())
    if samples_per_label * len(labels_to_keep) < set_size:
        ConsoleLogger.log(f"Not all classes contain {set_size//len(labels_to_keep)} items, using the maximum of {samples_per_label} items per class.", source="dataset_helpers", level=logging.WARNING)
    else:
        samples_per_label = set_size // len(labels_to_keep)

    all_indeces = np.arange(0, data.shape[0])
    train_indices = []
    for label in labels_to_keep:
        train_indices.extend(np.random.choice(all_indeces[labels == label], size=int(samples_per_label), replace=False))

    # Indeces have to be sorted, even when the training set is shuffled later, otherwise the test acc. (not the train acc.) is very low (but still higher than random guessing). 
    # I still have not found out why.
    # np.random.shuffle(train_indices)
    train_indices.sort()

    target_subset = labels[train_indices]
    indexed_target_subset = - np.ones_like(target_subset)
    for index, label in enumerate(labels_to_keep):
        indexed_target_subset[target_subset == label] = index
    
    train_indices = torch.tensor(train_indices)
    indexed_target_subset = torch.tensor(indexed_target_subset)
    
    return data[train_indices], indexed_target_subset

def norm_to_zero_one(x):
    x_min, x_max = torch.min(x), torch.max(x)
    return (x - x_min)/(x_max - x_min)

