# Baseline: Cifar10 Cross Entropy Training

As for all experiments, we used a pretrained ResNet18 (with the final layer adapted to the class count). A grid search over batch size and learning rate yielded 
* lr 0.001, bs 10 for 2 samples per class
* lr 0.0001, bs 10 for 20 samples per class
* lr 0.0001, bs 20 for 200 samples per class
* lr 0.001, bs 512 for the entire dataset
as the best parameters