from datasets.raw_datasets import CustomRawDataset
from evaluation.metrics import BinaryAccuracy, ClassificationAccuracy
from training.test_interfaces.test_interface_base import TestInterface

class RawTestInterface(TestInterface):
    '''
    To be used on raw datasets (see datasets/raw_datasets), using no dataloader.
    acc = distance(model_out, target)

    * include_training_set: if False, only evaluate metrics on the test set
    * save_best: if the model outperforms the previous best test accuracy, pass the key that makes the trainer save a model
    * log_all_accuracies: if False, log only the best recorded accuracies. Otherwise, tell the trainer to save the every recorded accuracy into a file. Note that (1) the TestInterface might not be called every epoch and (2) large logfiles eventually slow down the training.
    '''    
    def __init__(self, model, raw_dataset: CustomRawDataset, num_classes, log_all_accuracies=False, save_best=False) -> None:
        super().__init__(model, raw_dataset)
        self.metric_postfix = "." if log_all_accuracies else ""
        self.save_best = save_best

        train_data, train_labels = raw_dataset.get_data(True)
        test_data, test_labels = raw_dataset.get_data(False)
        self.data = {"train": train_data, "test": test_data}
        self.labels = {"train": train_labels, "test": test_labels}
        self.distance_module = self._get_distance_module(num_classes)

        self.best_acc = {"train": -1, "test": -1}

        self.options = {
            "log_all_accuracies": log_all_accuracies,
            "save_best": save_best,
        }

    def _get_distance_module(self, num_classes):
        raise NotImplementedError()

    def to(self, device):
        for key in ["train", "test"]:
            self.data[key] = self.data[key].to(device)
            self.labels[key] = self.labels[key].to(device)

        return super().to(device)

    def eval(self, logger):
        def calc(dataset_key, save_best):
            pred = self.model(self.data[dataset_key])
            acc = self.distance_module(pred, self.labels[dataset_key])

            metrics = {f"acc_{dataset_key}{self.metric_postfix}": acc}
            if acc > self.best_acc[dataset_key]:
                self.best_acc[dataset_key] = acc
                metrics[f"best_{dataset_key}_acc."] = acc
                if save_best:
                    metrics["save_model"] = "best"

            return metrics
        
        train_metrics = calc("train", save_best=False)
        test_metrics = calc("test", save_best=self.save_best)

        return train_metrics | test_metrics

class RawBinaryClassificationTestInterface(RawTestInterface):
    def __init__(self, model, raw_dataset: CustomRawDataset, log_all_accuracies=False) -> None:
        super().__init__(model, raw_dataset, num_classes=2, log_all_accuracies=log_all_accuracies)

    def _get_distance_module(self, num_classes):
        return BinaryAccuracy(neg_label=0, binarize_target=True)

class RawClassificationTestInterface(RawTestInterface):
    def _get_distance_module(self, num_classes):
        return ClassificationAccuracy(num_classes=num_classes)
   

