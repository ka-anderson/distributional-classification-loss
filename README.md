# Distributional Loss for Robust Classification

*Kathleen Anderson and Thomas Martinetz*, ICANN 2026

This paper proposes a novel loss formulation for supervised classification tasks. Rather than enforcing a direct mapping from each input sample to a single assigned label, we define an optimization objective over all classifier outputs as a bimodal Gaussian distribution. This softer target formulation implicitly captures class ambiguity, mitigates overfitting, and encourages the learning of more robust decision boundaries, all without requiring additional label information. Experimental results demonstrate consistent improvements in robustness, with particularly pronounced gains in low-data regimes, while requiring only minimal modifications to standard training pipelines.

**Please be aware that this repository is an excerpt of our research code, which is made not as a lightweight library, but as a flexible research environment.**

## Setup
To run the experiments in the exact same manner as we did, use the provided docker container:

```
docker build --build-arg currUID=$(id -u) -t nn_density_v3_img:latest -f misc/Dockerfile .
docker run -dit --ipc=host --memory=20G --gpus all -v /location/of/data/folder/:/data/ --name=nn_density_v3 nn_density_v3_img
```
`/location/of/data/folder/` refers to the parent folder of the repository. Automatic dataset downloads are put into `/location/of/data/folder/dataset_downloads`, this setting can be changed in datasets/dataset_base.py

The experiments have been finetuned to run on RTX 4090 GPU(s).

## Experiments
In the `experiments` folder, there are folders for both the baseline experiments and our distributional loss. For all results presented in the paper, we include a `log.json` and an `opt.json` file, containing the evaluated metrics and all details required to repeat the run. Every experiment folder also includes an evaluation notebook, used to summarize the metrics from the `log.json` files.

To (re)run an experiment, run the train.py file in the corresponding folder.
