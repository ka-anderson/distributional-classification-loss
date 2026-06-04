# Baseline: MedMNIST Cross Entropy Training

Includes the baseline runs for both BloodMNIST and PathMNIST. 

As for all experiments, we used a pretrained ResNet18 (with the final layer adapted to the class count). A grid search over batch size and learning rate yielded 

as the best hyperparameters for 28x28 BloodMNIST
* lr 0.001, bs 8 for 2 samples per class
* lr 0.001, bs 8 for 20 samples per class
* lr 0.0001, bs 16 for 200 samples per class
* lr 0.001, bs 160 for the entire dataset, 

as the best hyperparameters for 128x128 PathMNIST. 
* lr 0.0001, bs 18 for 2 samples per class
* lr 0.0001, bs 18 for 20 samples per class
* lr 0.0001, bs 90 for 20 samples per class
* lr 0.0001, bs 180 for the entire dataset, 

Note that we use the [original implementation}(https://pypi.org/project/medmnist/) of MedMNIST, which stores each dataset as a single numpy file. Loading the file for 128x128 images was quite slow on our machines, made worse by an additional integrity check performed on the file for every run. To somewhat alleviate the issue, we skip the integrity check (by unceremoniously overriding the method) and retain the loaded data file over all experiments using the same dataset. When more experiments are planned, we would recommend reimplementing some parts of the dataset code instead.