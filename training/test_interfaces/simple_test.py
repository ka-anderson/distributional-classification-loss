from datasets.dataset_base import CustomDataset
from evaluation.metrics import BinaryAccuracy, ClassificationAccuracy
from training.logger import ConsoleLogger
from training.test_interfaces.test_interface_base import TestInterface
import torch


class SimpleTestInterface(TestInterface):
    '''
    acc = distance(model_out, target)

    * include_training_set: if False, only evaluate metrics on the test set
    * save_best: if the model outperforms the previous best test accuracy, pass the key that makes the trainer save a model
    * log_all_accuracies: if False, log only the best recorded accuracies. Otherwise, tell the trainer to save the every recorded accuracy into a file. Note that (1) the TestInterface might not be called every epoch and (2) large logfiles eventually slow down the training.
    '''    
    def __init__(self, model, dataset: CustomDataset|dict[str,CustomDataset], include_training_set=True, save_best=False, log_all_accuracies=False) -> None:
        super().__init__(model, dataset)
        self.include_training_set = include_training_set
        self.save_best = save_best
        self.metric_postfix = "." if log_all_accuracies else ""

        if type(dataset) != dict:
            dataset = {"": dataset}

        self.test_dataloader = {k: v.get_dataloader(train=False) for k, v in dataset.items()}

        if include_training_set:
            self.train_dataloader = {k: v.get_dataloader(train=True) for k, v in dataset.items()}

        self.best_test_acc = self.initial_best()

        self.options = {
            "include_training_set": include_training_set,
            "save_best": save_best,
            "log_all_accuracies": log_all_accuracies,
        }

    def eval(self, logger):
        def calc(dataloader):
            acc = torch.tensor(0, device=self.device, dtype=torch.float)
            for img, label in dataloader:
                img, label = img.to(self.device), label.to(self.device)
                pred = self.model(img)
                acc += self.distance(pred, label, img)
            return acc / len(dataloader)

        metrics = {}
        for dataset_key in self.test_dataloader.keys():
            test_acc = calc(self.test_dataloader[dataset_key])
            metrics[f"{dataset_key}acc_test{self.metric_postfix}"] = test_acc

            if self.include_training_set:
                metrics[f"{dataset_key}acc_train{self.metric_postfix}"] = calc(self.train_dataloader[dataset_key])

            if self.is_better(old_value=self.best_test_acc, new_value=test_acc):
                self.best_test_acc = test_acc
                metrics[f"{dataset_key}best_test_acc."] = test_acc
                if self.save_best:
                    metrics["save_model"] = "best"
        return metrics

    def distance(self, pred, target, input):
        raise NotImplementedError()
    
    def initial_best(self) -> int|float:
        return 0
    def is_better(self, old_value, new_value):
        return new_value > old_value


class RegressionTestInterface(SimpleTestInterface):
    def distance(self, pred, target, input):
        return torch.abs(pred - target).mean()
    def initial_best(self):
        return torch.inf
    def is_better(self, old_value, new_value):
        return new_value < old_value

    
class ReconstructionTestInterface(SimpleTestInterface):
    def distance(self, pred, target, input):
        return torch.abs(pred - input).mean()
    def initial_best(self):
        return torch.inf
    def is_better(self, old_value, new_value):
        return new_value < old_value


class ClassificationTestInterface(SimpleTestInterface):
    '''
    Version 2: limits the logit vector to the first [num_classes] items
    '''
    def __init__(self, model, dataset, num_classes=None, include_training_set=True, save_best=False, log_all_accuracies=False) -> None:
        super().__init__(model, dataset, include_training_set, save_best, log_all_accuracies)

        if num_classes == None:
            if type(dataset) != dict:
                num_classes = dataset.get_num_classes()
                ConsoleLogger.info(f"num_classes parameter was not provided, inferring num_classes={num_classes} from the dataset.")
            else:
                raise Exception("Cannot infer num_classes from a dict of multiple datasets.")

        self.acc = ClassificationAccuracy(num_classes=num_classes)
        self.options.update({"version": "2"}) # type: ignore

    def distance(self, pred, target, input):
        return self.acc(pred, target)

class BinaryClassificationTestInterface(SimpleTestInterface):
    def __init__(self, model, dataset, neg_label, binarize_target=False, include_training_set=True, save_best=False, log_all_accuracies=False) -> None:
        super().__init__(model, dataset, include_training_set, save_best, log_all_accuracies)
        self.bin_acc = BinaryAccuracy(neg_label=neg_label, binarize_target=binarize_target)
        self.options.update({
            "neg_label": neg_label,
            "binarize_target": binarize_target,
        })

    def distance(self, pred, target, input):
        return self.bin_acc(pred, target)