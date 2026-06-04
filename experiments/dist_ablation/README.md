# Ablation Study

As for all experiments, we used a pretrained ResNet18 (with the final layer adapted to the class count). Since different loss variations (might) require different hyperparameters, we repeated the hyperparameter search done for Cifar10, for the hyperparameters that are still valid in the reduced formulation. Generally, the best hyperparameters remained unchanged.

* run 0: Only the non-parametric (pointwise) term
* run 1: Only the parametric term
* run 4: Only the pointwise term, with target standard deviation set to 0

We present only the relevant results extracted from a larger row of experiments, but retain the original indices.