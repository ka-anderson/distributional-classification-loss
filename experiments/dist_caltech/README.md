# Caltech Training with distributional Loss

As for all experiments, we used a pretrained ResNet18 (with the final layer adapted to the class count). For the best hyperparameters, we performed a hierarchical grid search - determining the best batchsize and learning rate first and the loss-specific parameters second, after fixing batch size and learning rate. The specialized hyperparameters are 

* **kl**: the weight of the parametric loss term (computed via the closed form KL divergence equation), $\lambda$ in the paper,
* **rep**: the factor by which the number of samples generated from the probabilistic encoder is augmented (rep $n$ means drawing exactly $n$ logits for each input),
* **scale**: the mean of the target distribution ($m$) in the paper,
* **var**: the standard deviation of the target distributions (the somewhat confusing name *var* stems from older experiments and refers to standard deviation, not variance). 

Theoretically, fixing either mean or standard deviation and altering only the other should suffice to find the most appropriate target distribution. However, some applications are more easily tuned by adjusting the scale, others by adjusting the standard deviation, making it ultimately beneficial to evaluate different values for both.

### Some conclusions about beneficial Caltech256 hyperparameters:
* learning rate 0.01, 0.0001 and 0.00001 can work
* very small datasets continue to benefit from very small batchsizes
* compared to other datasets, the parametric term seems less relevant, the best weight usually being 1 (compared to other datasets with the best weight 64). 
* all density estimation strategies profit from more latent repetitions ("rep")
* larger target means are almost always useful, but increasing it beyond 64 decreases the test accuracy again

Given the inferior performance compared to the other datasets, we additionally evaluated different optimizers and learning rate schedules, and a wider range of kde bandwidths, but as expected, the outcome of the strategy remains unaffected by those additional hyperparameters.