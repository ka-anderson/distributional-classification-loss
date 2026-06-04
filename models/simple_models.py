from typing import Literal
import torch
from torch import nn
from torchvision.models import resnet18, resnet34, resnet50, resnet101, resnet152

from models.model_helpers import ResidualWrapper
from models.model_helpers import IdentityModule

    
ACTIVATIONS = {
    "relu": nn.ReLU,
    "lrelu": nn.LeakyReLU,
    "sigmoid": nn.Sigmoid,
    "tanh": nn.Tanh,
    "softmax": nn.Softmax,
    "softplus": nn.Softplus,
    "no_activation": IdentityModule,
}

# MARK: ResNet
class CustomResNet(nn.Module):
    def __init__(self, size:Literal["18", "34", "50", "101", "152"], weights:str|None="DEFAULT", in_dim=3, out_dim=1000, flatten_out=False, out_activation:Literal["relu", "lrelu", "sigmoid", "tanh", "no_activation", "heavyside", "softmax"]|None=None) -> None:
        '''
        * flatten_out: the output of a ResNet is usually shaped [BS, out_dim]. If the out_dim is 1, it can be useful to skip the 1-dimension and use shape [BS]
        * out_activation: applied to the final network output (e.g. to enforce outputs between 0 and 1 via sigmoid)
        '''
        super().__init__()
        assert flatten_out == False or out_dim == 1, "output can only be flattened to [BS] if there is exactly one output channel"

        in_dim = int(in_dim)
        out_dim = int(out_dim)
        out_activation = None if out_activation == "no_activation" else out_activation

        self.flatten_out = flatten_out

        sizes = {
            "18": resnet18,
            "34": resnet34,
            "50": resnet50,
            "101": resnet101,
            "152": resnet152,
        }
        self.model = sizes[size](weights=weights)

        if in_dim != 3:
            self.model.conv1 = torch.nn.Conv2d(in_channels=in_dim, out_channels=64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
        if out_dim != 1000:
            self.model.fc = torch.nn.Linear(in_features=self.model.fc.in_features, out_features=out_dim)
            
        if out_activation != None:
            self.model = torch.nn.Sequential(self.model, ACTIVATIONS[out_activation]())

        self.options = {
            "size": size,
            "weights": weights,
            "in_dim": in_dim,
            "out_dim": out_dim,
            "flatten_out": flatten_out,
            "out_activation": out_activation,
        }
        
    def forward(self, x):
        x = self.model(x)
        if self.flatten_out:
            x = torch.flatten(x, start_dim=0)
        return x

# MARK: ConvStack
class ConvStack(nn.Module):
    '''
    network structure when using regular convs: 
        * Convs for channels[0] to channels[n-1], each followed by activation and BN
        * final_activation
        * average pooling over each output feature map
        * one linear layer going from channels[n-1] to channels[n]
        * output_activation
        * flattening (optionally turn the output from [BS, C, 1, 1] into [BS, C])
    '''
    def __init__(self, channels:"list[int]", k, s, p, out_h: int = 1, out_w: int = 1, activation="relu", final_activation="no_activation", flatten_out=False, output_activation="no_activation"):
        super().__init__()
        assert flatten_out == False or (out_h == 1 and out_w == 1), "output can only be flattened to a vector if both width and height are 1"

        self.out_h = out_h
        self.out_w = out_w
        self.channels = channels
        self.flatten_out = flatten_out

        self.layers = nn.Sequential()
        self.setup_layers(activation, final_activation, k, s, p)
        self.output_activation = ACTIVATIONS[output_activation]()

        self.options = {
            "channels": channels,
            "k": k,
            "s": s,
            "p": p,
            "out_w": out_w,
            "out_h": out_h,
            "activation": activation,
            "final_activation": final_activation,
            "flatten_out": flatten_out,
        }
    
    def setup_layers(self, activation, final_activation, k, s, p):
        for i in range(len(self.channels) - 2):
            self.layers.add_module(f"conv_{i}", nn.Conv2d(in_channels=self.channels[i], out_channels=self.channels[i+1], kernel_size=k, stride=s, padding=p))
            if i < (len(self.channels) - 2):
                self.layers.add_module(f"bn_{i}", nn.BatchNorm2d(self.channels[i+1]))
                self.layers.add_module(f"{activation}_{i}", ACTIVATIONS[activation]())

        self.linear = nn.Linear(self.channels[-2], self.channels[-1] * self.out_h * self.out_w)
        self.layers.add_module(f"{final_activation}", ACTIVATIONS[final_activation]())

    def forward(self, x):
        x = self.layers(x)

        x = x.mean([-2, -1])
        x = self.linear(x)
        x = self.output_activation(x)

        if not self.flatten_out:
            x = x.view((x.shape[0], self.channels[-1], self.out_h, self.out_w))
        else:
            if self.channels[-1] > 1:
                x = x.view((x.shape[0], self.channels[-1]))
            else:
                x = x.view((x.shape[0]))

        return x
    
class UpsampleConvStack(ConvStack):
    '''
    Starting with a linear layer to 16*channels[1] items, followed by reshape to channels[1]x4x4 images. 
    One upsampling (scale factor 2) step after each convolution. For k=3, s=1, p=1, the size is doubled in each step.
    '''
    def __init__(self, channels: "list[int]", k, s, p, out_h: int = 1, out_w: int = 1, activation="lrelu", final_activation="no_activation"):
        super().__init__(channels, k, s, p, out_h, out_w, activation, final_activation)

        del self.options["flatten_out"]

    def setup_layers(self, activation, final_activation, k, s, p):
        self.linear = nn.Linear(self.channels[0], self.channels[1] * 16)

        for i in range(1, len(self.channels) - 1):
            self.layers.add_module(f"conv_{i}", nn.Conv2d(in_channels=self.channels[i], out_channels=self.channels[i+1], kernel_size=k, stride=s, padding=p))
            self.layers.add_module(f"up_{i}", nn.Upsample(scale_factor=2, mode="nearest"))
            if i < (len(self.channels) - 1):
                self.layers.add_module(f"bn_{i}", nn.BatchNorm2d(self.channels[i+1]))
                self.layers.add_module(f"{activation}_{i}", ACTIVATIONS[activation]())

        self.layers.add_module(f"{final_activation}", ACTIVATIONS[final_activation]())

    def forward(self, x):
        x = torch.flatten(x, start_dim=1)
        x = self.linear(x)
        x = x.view(x.shape[0], self.channels[1], 4, 4)


        x = self.layers(x)
        return x

class TransposedConvStack(ConvStack):
    '''
    Starting with a linear layer to 16*channels[1] items, followed by reshape to channels[1]x4x4 images. 
    for k=4, s=2, p=1, the image size is doubled in each step
    '''

    def __init__(self, channels: "list[int]", k, s, p, out_h: int = 1, out_w: int = 1, activation="lrelu", final_activation="no_activation"):
        super().__init__(channels, k, s, p, out_h, out_w, activation, final_activation)

        del self.options["flatten_out"]

    def setup_layers(self, activation, final_activation, k, s, p):
        self.linear = nn.Linear(self.channels[0], self.channels[1] * 16)

        for i in range(1, len(self.channels) - 1):
            self.layers.add_module(f"conv_{i}", nn.ConvTranspose2d(in_channels=self.channels[i], out_channels=self.channels[i+1], kernel_size=k, stride=s, padding=p))
            if i < (len(self.channels) - 2):
                self.layers.add_module(f"bn_{i}", nn.BatchNorm2d(self.channels[i+1]))
                self.layers.add_module(f"{activation}_{i}", ACTIVATIONS[activation]())

        self.layers.add_module(f"{final_activation}", ACTIVATIONS[final_activation]())
        

    def forward(self, x):
        if len(x.shape) > 2:
            x = torch.flatten(x, start_dim=1)
        x = self.linear(x)
        x = x.view(x.shape[0], self.channels[1], 4, 4)

        x = self.layers(x)
        return x

# MARK: MLP
class MLP(nn.Module):
    def __init__(self, out_channels: int, in_channels: int, hidden_channels:"list[int]", activation="relu", final_activation="no_activation", flatten_out=False) -> None:
        '''
        activation and final_activation must be "sigmoid", "tanh", "relu" or "lrelu" (leaky relu with slope 0.01), or "no_activation"
        '''
        super().__init__()
        assert activation in ACTIVATIONS and final_activation in ACTIVATIONS
        self.flatten_out = flatten_out
        self.out_channels = out_channels

        channels = [in_channels] + hidden_channels + [out_channels]

        self.layers = nn.Sequential()
        for i in range(len(channels) - 1):
            self.layers.add_module(f"layer_{i}", self.basic_block(channels[i], channels[i+1]))
            if i < (len(channels) - 2): # not the output layer               
                self.layers.add_module(f"{activation}_{i}", ACTIVATIONS[activation]())
        self.layers.add_module("final_activation", ACTIVATIONS[final_activation]())

        self.options = {
            "out_channels": out_channels,
            "in_channels": in_channels,
            "hidden_channels": hidden_channels,
            "activation": activation,
            "final_activation": final_activation,
            "flatten_out": flatten_out,
        }

    def basic_block(self, in_channels, out_channels) -> torch.nn.Module:
        return nn.Linear(in_channels, out_channels)

    def forward(self, x):
        if len(x.shape) == 1:
            # if the inputs are scalars. Linear expects 1 row per sample.
            x = torch.unsqueeze(x, 1)
        elif len(x.shape) > 2:
            x = torch.flatten(x, start_dim=1)

        x = self.layers(x)
        
        if self.flatten_out or self.out_channels == 1:
            x = torch.flatten(x)
        
        return x
    
class MLPForFeatureExtraction(MLP):
    '''
    Without the if(len..) part because torch symbolic tracing does not support those
    '''
    def forward(self, x):
        x = torch.flatten(x, start_dim=1)
        return self.layers(x)
        

class BatchnormMLP(MLP):
    def basic_block(self, in_channels, out_channels):
        return torch.nn.Sequential(
            nn.Linear(in_channels, out_channels),
            torch.nn.BatchNorm1d(out_channels),
        )
    
class ResidualMLP(MLP):
    def basic_block(self, in_channels, out_channels):
        fc_layer = nn.Linear(in_channels, out_channels)
        if in_channels == out_channels: 
            fc_layer = ResidualWrapper(fc_layer)
        return fc_layer