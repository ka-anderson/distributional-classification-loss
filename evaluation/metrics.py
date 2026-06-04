import torch

class BinaryAccuracy(torch.nn.Module):
    '''
    rounds the output to either 1 or neg_label (-1 or 0) and counts how many predictions match the target
    '''
    def __init__(self, neg_label=-1, binarize_target=False) -> None:
        super(BinaryAccuracy, self).__init__()
        self.binarize_target = binarize_target
        self.neg_label = neg_label
        self.split = (1 + neg_label) / 2

    def forward(self, x, target, x_org=None):
        x[x < self.split] = self.neg_label
        x[x >= self.split] = 1

        if self.binarize_target:
            target[target < self.split] = self.neg_label
            target[target >= self.split] = 1

        return torch.sum(x == target) / target.shape[0]

class ClassificationAccuracy(torch.nn.Module):
    def __init__(self, num_classes=None) -> None:
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x, target, x_org=None):
        if self.num_classes:
            x = x[:, :self.num_classes]
        x = torch.argmax(x, dim=1)
        return torch.sum(x == target) / target.shape[0]
    
class ReconstructionMSE(torch.nn.Module):
    def forward(self, x, target, x_org):
        return torch.nn.functional.mse_loss(x, x_org)

class ReconstructionMAE(torch.nn.Module):
    def forward(self, x, target, x_org):
        return torch.nn.functional.l1_loss(x, x_org)

class MSEWrapper(torch.nn.Module):
    def forward(self, x, target, x_org):
        return torch.nn.functional.mse_loss(x, target)
    
class MAEWrapper(torch.nn.Module):
    def forward(self, x, target, x_org):
        return torch.nn.functional.l1_loss(x, target)

METRICS = {
    "mse": MSEWrapper,
    "mae": MAEWrapper,
    "bin_acc": BinaryAccuracy,
    "class_acc": ClassificationAccuracy,
    "rec_mse": ReconstructionMSE,
    "rec_mae": ReconstructionMAE,
}