import logging
from torch.optim.optimizer import Optimizer as Optimizer
from datasets.raw_datasets import CustomRawDataset
from models.divergence_loss import divergence_between_labels
from nn_density_accuracy_v3.models.vaes import VariationalLayer
from training.logger import ConsoleLogger, TrainingLogger
from training.train_interfaces.train_interface_base import TrainInterface
import torch
from torch.profiler import record_function

class BaseProbabilisticClassificationTrainInterface(TrainInterface):
    USES_PROFILER = True

    def __init__(self, optimizer:torch.optim.Optimizer, encoder:torch.nn.Module, 
                 mean_scale, max_k, kl_weight, std_warmup_epochs, 
                 latent_repetitions, target_std, div_estimation_strategy,
                 kde_h=0.5, zero_row_sum=True, legacy_kl_std=True) -> None:
        '''
        * zero_row_sum: True - Sum over all rows (=class logits) with equal weight. False - Mean over all logits not representing the target class, therefore assigning them lower weights than for the target class logit.
        * legacy_kl_std: 
            * Many earlier runs alter only the target std of the pointwise loss, the target std for the kl term is always 1. When legacy_kl_std=False, both loss terms aim for the same std. 
            * The legacy version also summed over all class dimensions, hence computing a KL div for a multivariate Gaussian. The new version averages over all dimensions.
        '''
        super().__init__(optimizer, loss_fn=None, model=encoder)

        self.kl_weight = kl_weight
        self.std_warmup_epochs = std_warmup_epochs
        self.latent_repetitions = latent_repetitions
        self.mean_scale = mean_scale
        self.target_std = target_std
        self.zero_row_sum = zero_row_sum
        self.kde_h = kde_h
        self.legacy_kl_std = legacy_kl_std
        self.div_estimation_strategy = div_estimation_strategy
        self.num_labels = None # Raw Interface initializes this automatically

        self.k = torch.arange(1, max_k, 1, dtype=torch.int)
        self.var_layer = VariationalLayer(latent_repetitions=latent_repetitions)

        self.options.update({
            "std_warmup_epochs": std_warmup_epochs,
            "zero_row_sum": zero_row_sum,
            "kde_h": kde_h,
            "mean_scale": mean_scale,
            "kl_weight": kl_weight,
            "max_k": max_k,
            "latent_repetitions": latent_repetitions,
            "target_std": self.target_std,
            "legacy_kl_std": self.legacy_kl_std,
            "div_estimation_strategy": self.div_estimation_strategy,
        })

    def kl_distance(self, log_var, mean, labels_scaled_one_hot, target_std=torch.tensor(1)):
        if self.legacy_kl_std:
            return torch.mean(-0.5 * torch.sum(1 + log_var - (labels_scaled_one_hot - mean).pow(2) - log_var.exp(), dim = 1), dim = 0)
        
        var = log_var.exp()
        target_log_var = torch.log(target_std.pow(2))
        return torch.mean(0.5 * (target_log_var - log_var) + ((mean - labels_scaled_one_hot).pow(2) + var)/(2*target_std) - 0.5)
    

    def minibatch(self, input_batch, label_batch, labels_one_hot, labels_one_hot_scaled, epoch):
        with record_function("traininter_model_forward"):
            model_out = self.model(input_batch)
            latent, mean, log_var = self.var_layer(model_out)

        std = min(self.target_std, epoch/self.std_warmup_epochs * self.target_std) if self.std_warmup_epochs != 0 else self.target_std

        if self.kl_weight > 0:
            with record_function("traininter_loss_computation_kl"):
                target_std = 0 if self.legacy_kl_std else torch.tensor(max(1e-10, std), device=self.device)
                kl_distance = self.kl_distance(log_var, mean, labels_one_hot_scaled, target_std=target_std) 
        else:
            kl_distance = -1

        label_batch_r = label_batch.repeat(self.latent_repetitions)
        labels_one_hot_r = labels_one_hot.repeat(self.latent_repetitions, 1)

        with record_function("traininter_loss_computation_div"):
            divergence = divergence_between_labels(latent, label_batch_r, std, self.k, num_classes=self.num_labels, margin=self.mean_scale, strategy=self.div_estimation_strategy, kde_h=self.kde_h, labels_one_hot=labels_one_hot_r, zero_row_sum=self.zero_row_sum)

            loss = self.kl_weight * kl_distance + divergence

        self.optimizer.zero_grad()
        with record_function("traininter_backward"):
            loss.backward()
        with record_function("traininter_optimizer_step"):
            self.optimizer.step()

        return kl_distance, divergence, loss
    
class ProbabilisticClassificationTrainInterface(BaseProbabilisticClassificationTrainInterface):
    def __init__(self, optimizer:torch.optim.Optimizer, encoder:torch.nn.Module, 
                 mean_scale, num_labels,
                 max_k, kl_weight, std_warmup_epochs, 
                 latent_repetitions, target_std, div_estimation_strategy, 
                 kde_h=0.5,
                 zero_row_sum=True,
                 legacy_kl_std=True) -> None:        
        super().__init__(optimizer, encoder, 
                 mean_scale, max_k, kl_weight, std_warmup_epochs, 
                 latent_repetitions, target_std, div_estimation_strategy, kde_h, zero_row_sum, legacy_kl_std)

        self.num_labels = num_labels
        self.options.update({
            "num_labels": num_labels,
        })
    
    def call_for_all_tensors(self, func):
        self.k = func(self.k)

    def train(self, dataloader, logger: TrainingLogger, epoch: int) -> dict:
        size = len(dataloader.dataset)

        for batch_index, (x, labels) in enumerate(dataloader):
            x, labels = x.to(self.device), labels.to(self.device)
            labels_one_hot = torch.nn.functional.one_hot(labels, num_classes=self.num_labels)
            kl_distance, divergence, loss = self.minibatch(x, labels, labels_one_hot, self.mean_scale * labels_one_hot, epoch)

            with record_function("traininter_logger_substep"):
                logger.substep({
                    "kl_distance": kl_distance,
                    "divergence": divergence,
                    "loss": loss,
                }, batch_index * x.shape[0], size)
            
        return logger.flush_substep_metrics()
    

class RawProbabilisticClassificationTrainInterface(BaseProbabilisticClassificationTrainInterface):
    def __init__(self, optimizer:torch.optim.Optimizer, encoder:torch.nn.Module,
                 raw_dataset: CustomRawDataset, mean_scale,
                 max_k, kl_weight, sampling_seed, batchsize, std_warmup_epochs,
                 latent_repetitions, target_std, div_estimation_strategy, 
                 kde_h=0.5,
                 zero_row_sum=True,
                 legacy_kl_std=True) -> None:
        
        super().__init__(optimizer, encoder, 
                 mean_scale, max_k, kl_weight, std_warmup_epochs, 
                 latent_repetitions, target_std, div_estimation_strategy, kde_h, zero_row_sum, legacy_kl_std)
        
        self.batchsize = batchsize

        raw_data = raw_dataset.get_data(train=True)
        self.data = raw_data[0]
        if self.data.shape[0] % batchsize != 0:
            batched_samples = (self.data.shape[0] // batchsize) * batchsize
            batched_sample_ratio = batched_samples / self.data.shape[0]
            ConsoleLogger.log(f"Sample count ({self.data.shape[0]}) is no multitude of the batchsize ({batchsize}), training will drop the last partial batch (dropping {1-batched_sample_ratio} of the dataset)",
                              level=logging.DEBUG if batched_sample_ratio > .9 else logging.ERROR)

        self.labels_one_hot = torch.nn.functional.one_hot(raw_data[1]) * 2 - 1
        self.labels_one_hot_scaled = mean_scale * self.labels_one_hot
        self.num_labels = self.labels_one_hot.shape[1]
        self.labels = raw_data[1]
        self.generator = torch.Generator(device="cuda") # ugly workaround, generators can not be moved to cuda after init
        self.generator.manual_seed(sampling_seed)

        self.var_layer = VariationalLayer(latent_repetitions=latent_repetitions)

        self.options.update({
            "data": raw_dataset,
            "sampling_seed": sampling_seed,
            "batchsize": batchsize,
            "num_labels": self.num_labels,
        })

    def to(self, device, distributed=False, find_unused_parameters=False):
        sampling_seed = self.generator.seed()
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(sampling_seed)

        return super().to(device, distributed, find_unused_parameters)

    def call_for_all_tensors(self, func):
        self.k = func(self.k)
        self.data = func(self.data)
        self.labels = func(self.labels)
        self.labels_one_hot = func(self.labels_one_hot)
        self.labels_one_hot_scaled = func(self.labels_one_hot_scaled)

    def train(self, dataloader, logger: TrainingLogger, epoch: int) -> dict:
        train_indices = torch.randperm(self.data.shape[0], generator=self.generator, device=self.device)

        for batch_idx in range(self.data.shape[0]//self.batchsize):
            with record_function("traininter_batch_selection"):
                batch_indices = train_indices[batch_idx*self.batchsize:(batch_idx+1)*self.batchsize]
                data_subset = self.data[batch_indices]
                onehot_label_subset = self.labels_one_hot[batch_indices]
                onehot_label_scaled_subset = self.labels_one_hot_scaled[batch_indices]
                label_subset = self.labels[batch_indices]

            kl_distance, divergence, loss = self.minibatch(data_subset, label_subset, onehot_label_subset, onehot_label_scaled_subset, epoch)

            with record_function("traininter_logger_substep"):
                logger.substep({
                    "kl_distance": kl_distance,
                    "divergence": divergence,
                    "loss": loss,
                })

        return logger.flush_substep_metrics()