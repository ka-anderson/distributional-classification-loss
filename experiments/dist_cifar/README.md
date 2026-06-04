# Cifar10 Training with distributional Loss

As for all experiments, we used a pretrained ResNet18 (with the final layer adapted to the class count). For the best hyperparameters, we performed a hierarchical grid search - determining the best batchsize and learning rate first and the loss-specific parameters second, after fixing batch size and learning rate. The specialized hyperparameters are 

* **kl**: the weight of the parametric loss term (computed via the closed form KL divergence equation), $\lambda$ in the paper,
* **rep**: the factor by which the number of samples generated from the probabilistic encoder is augmented (rep $n$ means drawing exactly $n$ logits for each input),
* **scale**: the mean of the target distribution ($m$) in the paper,
* **var**: the standard deviation of the target distributions (the somewhat confusing name *var* stems from older experiments and refers to standard deviation, not variance). 

Theoretically, fixing either mean or standard deviation and altering only the other should suffice to find the most appropriate target distribution. However, some applications are more easily tuned by adjusting the scale, others by adjusting the standard deviation, making it ultimately beneficial to evaluate different values for both.

### Some conclusions about beneficial Cifar10 hyperparameters:
* learning rate 0.0001 is likely best for all experiments
* very small datasets continue to benefit from very small batchsizes
* the effect of altering the standard deviation is negligible
* kde-based runs profit from more latent repetitions ("rep"), nn based runs don't
* larger target means are almost always useful (64 performs significantly better than 1)
* unstable runs (most notably when using small datasets or higher learning rates) can be stabilized by increasing the weight of the parametric term ("kl")
