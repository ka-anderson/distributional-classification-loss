# PathMNIST Training with distributional Loss

As for all experiments, we used a pretrained ResNet18 (with the final layer adapted to the class count). For the best hyperparameters, we performed a hierarchical grid search - determining the best batchsize and learning rate first and the loss-specific parameters second, after fixing batch size and learning rate. The specialized hyperparameters are 

* **kl**: the weight of the parametric loss term (computed via the closed form KL divergence equation), $\lambda$ in the paper,
* **rep**: the factor by which the number of samples generated from the probabilistic encoder is augmented (rep $n$ means drawing exactly $n$ logits for each input),
* **scale**: the mean of the target distribution ($m$) in the paper,
* **var**: the standard deviation of the target distributions (the somewhat confusing name *var* stems from older experiments and refers to standard deviation, not variance). 

Theoretically, fixing either mean or standard deviation and altering only the other should suffice to find the most appropriate target distribution. However, some applications are more easily tuned by adjusting the scale, others by adjusting the standard deviation, making it ultimately beneficial to evaluate different values for both.

### Some conclusions about beneficial BloodMNIST hyperparameters:
* learning rate 0.0001 is best for most experiments, rarely outperformed by mr 0.001
* contrary to the other datasets, larger batchsizes seem generally better
* especially when the non-parametric term is based on nn-distances, a low weight for the parametric term (0.01) is best
* more repetitions are more beneficial for nn based non-parametric losses
* smaller target means compared to other datasets (16) are often best

Note that we use the [original implementation}(https://pypi.org/project/medmnist/) of MedMNIST, which stores each dataset as a single numpy file. Loading the file for 128x128 images was quite slow on our machines, made worse by an additional integrity check performed on the file for every run. To somewhat alleviate the issue, we skip the integrity check (by unceremoniously overriding the method) and retain the loaded data file over all experiments using the same dataset. When more experiments are planned, we would recommend reimplementing some parts of the dataset code instead.