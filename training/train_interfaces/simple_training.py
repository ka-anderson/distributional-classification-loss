# from training.logger import Logger
import torch
from datasets.raw_datasets import CustomRawDataset
from training.train_interfaces.train_interface_base import TrainInterface
from training.logger import TrainingLogger

class ClassificationTrainInterface(TrainInterface):
    '''
    Simple default training:
    dataloader sample = X, y
    loss = lossfn(model(X), y)
    '''
    def __init__(self, optimizer:torch.optim.Optimizer, loss_fn, model) -> None:
        super().__init__(optimizer, loss_fn, model)
        self.using_bce_loss = type(self.loss_fn) == type(torch.nn.BCEWithLogitsLoss())

    def train(self, dataloader, logger:TrainingLogger, epoch):

        size = len(dataloader.dataset)
        self.model.train()
        for batch, (X, y) in enumerate(dataloader):
            X, y = X.to(self.device), y.to(self.device)
            if self.using_bce_loss:
                y = y.type(torch.float)
            else:
                y = y.type(torch.long)

            pred = self.model(X)
            loss = self.loss_fn(pred, y)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            logger.substep({"loss": loss}, batch * len(X), size)

        return logger.flush_substep_metrics()
    
class RawDatasetClassificationTrainInterface(TrainInterface):
    '''
    Classification, but without the torch dataloader, using a single tensor as dataset instead. If the entire dataset fits into the GPU memory, skipping the torch worker logic saves CPU time. The smaller the dataset, the greater the gain.
    '''
    def __init__(self, optimizer:torch.optim.Optimizer, loss_fn, model, raw_dataset: CustomRawDataset, batchsize, sampling_seed) -> None:
        super().__init__(optimizer, loss_fn, model)

        self.batchsize = batchsize

        raw_data = raw_dataset.get_data(train=True)
        self.data = raw_data[0]
        self.labels = raw_data[1]

        self.generator = torch.Generator(device="cuda") # ugly workaround, generators can not be moved to cuda after init
        self.generator.manual_seed(sampling_seed)

        if type(self.loss_fn) == type(torch.nn.BCEWithLogitsLoss()): 
            self.labels = self.labels.type(torch.float)

        self.options.update({
            "raw_dataset": raw_dataset,
            "batchsize": batchsize,
        })
    
    def to(self, device, distributed=False, find_unused_parameters=False):
        sampling_seed = self.generator.seed()
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(sampling_seed)

        return super().to(device, distributed, find_unused_parameters)

    def call_for_all_tensors(self, func):
        self.data = func(self.data)
        self.labels = func(self.labels)

    def train(self, dataloader, logger: TrainingLogger, epoch: int) -> dict:
        train_indices = torch.randperm(self.data.shape[0], generator=self.generator, device=self.device)

        for batch_idx in range(self.data.shape[0]//self.batchsize):
            batch_indices = train_indices[batch_idx*self.batchsize:(batch_idx+1)*self.batchsize]
            data_subset = self.data[batch_indices]
            label_subset = self.labels[batch_indices]

            pred = self.model(data_subset)
            loss = self.loss_fn(pred, label_subset)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            logger.substep({"loss": loss})

        return logger.flush_substep_metrics()

