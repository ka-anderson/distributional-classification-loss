# Baseline: Caltech256 Cross Entropy Training

As for all experiments, we used a pretrained ResNet18 (with the final layer adapted to the class count). A grid search over batch size and learning rate yielded 
* lr 0.0001, bs 16 for 2 samples per class
* lr 0.00001, bs 16 for 20 samples per class
* lr 0.00001, bs 16 for the entire dataset
as the best parameters