from typing import Literal
import torch

def divergence_between_sets_scalar(a, b, k: torch.Tensor|list):
    '''
    Simplified version of divergence_between_sets, inputs are two sets of scalars
    '''
    # one row in aa_differences corresponds to one scalar from a.
    aa_differences = torch.abs(a.unsqueeze(0).T - a.unsqueeze(0))
    ab_differences = torch.abs(a.unsqueeze(0).T - b.unsqueeze(0))

    k_mult_aa = a.shape[0] // b.shape[0]
    k_dist_aa = torch.sort(aa_differences, dim=1)[0][:, k * k_mult_aa]
    k_dist_ab = torch.sort(ab_differences, dim=1)[0][:, k]

    return torch.mean((k_dist_aa - k_dist_ab)**2)
        

def stacked_vector_difference_matrix(a, b):
    '''
    in: two matrices, one row = one set of points
    out: stack of 2d distance matrices.
        * one 2d matrix for each input row
        * matrix rows: one point from a
        * matrix columns: distances between that point in a and all points in b
    '''
    num_rows = a.shape[0]
    a_expanded = a.view(num_rows, -1, 1)
    b_expanded = b.view(num_rows, 1, -1)

    return a_expanded - b_expanded

def reduced_distance(a, b, row_reduce, dims_to_sum):
    if row_reduce == "mean":
        return torch.mean((a - b)**2)
    if row_reduce == "sum":
        return torch.sum(torch.mean((a - b)**2, dim=dims_to_sum))  
    if row_reduce == "none":
        return torch.mean((a - b)**2, dim=dims_to_sum)
    raise Exception(f"Unknown row reduce: {row_reduce}")

def divergence_between_sets(a, b, 
                            k: torch.Tensor|list, 
                            strategy:Literal["nn", "kde", "NNk", "KDEa"], 
                            kernel_fn=lambda u: 1 / torch.sqrt(2 * torch.tensor(torch.pi)) * torch.exp(-1 / 2 * u * u),
                            kde_h=0.5,
                            row_reduce:Literal["mean", "sum", "none"]="mean",
    ):
    '''
    Compare the dist. of all points in row i in a to the dist. of row i in b (row = dim0)
    A "point" here is a single scalar element.
    '''
    a, b = torch.flatten(a, start_dim=1), torch.flatten(b, start_dim=1)
    # distances: 
    # one matrix (dim0) for every input row (e.g all logits corresponding to one class)
    # one matrix row (dim1) for every point in a
    # one matrix col (dim2) for the distance between the row point and a point in b
    aa_differences = stacked_vector_difference_matrix(a, a) 
    ab_differences = stacked_vector_difference_matrix(a, b)

    if strategy in ["nn", "NNk", "KDEa"]:
        k_mult_aa = a.shape[1] // b.shape[1]
        k_dist_aa = torch.sort(torch.abs(aa_differences), dim=2)[0][:, :, k * k_mult_aa]
        # k_dist_aa = torch.sort(torch.abs(aa_differences), dim=2)[0][:, :, (k * k_mult_aa).to(torch.int)]
        k_dist_ab = torch.sort(torch.abs(ab_differences), dim=2)[0][:, :, k]

        if strategy == "nn":
            return reduced_distance(k_dist_aa, k_dist_ab, row_reduce, dims_to_sum=(1,2))
        
        if strategy == "NNk":
            return reduced_distance(kernel_fn(k_dist_aa/(kde_h * 2)), kernel_fn(k_dist_ab/(kde_h * 2)), row_reduce, dims_to_sum=(1,2))
        
        if strategy == "KDEa":
            aa_kernel_distances = kernel_fn(aa_differences / (torch.mean(k_dist_aa, dim=2).unsqueeze(-1) * 2 * kde_h))
            ab_kernel_distances = kernel_fn(ab_differences / (torch.mean(k_dist_ab, dim=2).unsqueeze(-1) * 2 * kde_h))
            densities_aa = torch.sum(aa_kernel_distances, dim=1)
            densities_ab = torch.sum(ab_kernel_distances, dim=1)
            return reduced_distance(densities_aa, densities_ab, row_reduce, dims_to_sum=(1))
        
    if strategy == "kde":
        aa_kernel_distances = kernel_fn((aa_differences) / kde_h)
        ab_kernel_distances = kernel_fn((ab_differences) / kde_h)
        densities_aa = torch.sum(aa_kernel_distances, dim=1)
        densities_ab = torch.sum(ab_kernel_distances, dim=1)
        return reduced_distance(densities_aa, densities_ab, row_reduce, dims_to_sum=(1))

    raise Exception(f"Unknown strategy: {strategy}.")


def divergence_between_labels(latents, labels, target_std, k:torch.Tensor|list, num_classes, margin, strategy:Literal["nn", "kde", "nn_kernel", "kde_adapt"], kde_h=None, labels_one_hot=None, zero_row_sum=True):
    '''
    Evaluate the distribution that a point has in the set of all points matching/not matching its label, and compute the divergence to the 1/0 truncated Gaussian
    * margin: -1 for the target means 0 and 1. Positive number to set target means to -margin, +margin
    * labels_one_hot: will be computed if not provided. But it is usually needed for different parts as well, no need to compute it twice.
    * zero_row_sum: 
        * if True, sum over all label zero rows - every label gets the same weight.
        * if False, mean over all label zero rows - all non-label logits are averaged i.e. non-label logit divergence is divided by the number of non-label logits.
    '''
    mean_one_items = torch.gather(latents, 1, labels.unsqueeze(1))

    labels_one_hot = labels_one_hot if labels_one_hot is not None else torch.nn.functional.one_hot(labels, num_classes=latents.shape[1])
    # mask = torch.ones_like(latents).scatter_(1, labels.unsqueeze(1), 0.) # https://discuss.pytorch.org/t/how-could-i-delete-one-element-from-each-row-of-a-tensor/84362
    mask = torch.ones_like(latents) - labels_one_hot
    mean_zero_items = latents[mask.to(torch.bool)].view(latents.shape[0], num_classes-1)
    
    if target_std > 0:
        if margin == -1:
            mean_one_target = torch.nn.init.trunc_normal_(torch.empty_like(mean_one_items), mean=1, std=target_std, a=0, b=1) 
            mean_zero_target = torch.nn.init.trunc_normal_(torch.empty_like(mean_zero_items), mean=0, std=target_std, a=0, b=1) 
        else:
            mean_one_target = torch.nn.init.trunc_normal_(torch.empty_like(mean_one_items), mean=margin, std=target_std, a=0, b=20 + margin) 
            mean_zero_target = torch.nn.init.trunc_normal_(torch.empty_like(mean_zero_items), mean=-margin, std=target_std, a=-20-margin, b=0) 
        
    else:
        mean_one_target = torch.ones_like(mean_one_items)
        mean_zero_target = torch.zeros_like(mean_zero_items)

    mean_zero_loss = divergence_between_sets(mean_zero_items.T, mean_zero_target.T, k, row_reduce="sum" if zero_row_sum else "mean", strategy=strategy, kde_h=kde_h) # one "row" corresp. to one latent element ("digit" 0-9)
    mean_one_loss = divergence_between_sets(mean_one_items.unsqueeze(0), mean_one_target.unsqueeze(0), k, strategy=strategy, kde_h=kde_h)

    return mean_zero_loss + mean_one_loss
