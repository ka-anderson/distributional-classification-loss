import torch


class VariationalLayer(torch.nn.Module):
    '''
    To be put in between an encoder (input -> intermediate latent) and a decoder (sampled latent -> output/reconstructed input). 
    Turns them into a VAE, by adding a mean/var split to the encoder and implementing the reparameterization. 

    For latent_repetitions != 1, draws [latent_repetitions] samples from the mean/logvar distribution and stacks them:
    ([l_a, l_b, l_c] with shape [3, latent_size] is translated to [l_a1, l_b1, l_c1, l_a2, l_b2, l_c2] with shape [6, latent_size]), by using torch.repeat(num_repeats, 1)

    Expects (stacked) mean and var as input, returns sampled latent.
    '''
    def __init__(self, return_latent_only=False, return_mean_only=False, variance_scale=1, latent_repetitions=1) -> None:
        super(VariationalLayer, self).__init__()
        self.return_latent_only = return_latent_only
        self.return_mean_only = return_mean_only
        self.variance_scale = variance_scale
        self.latent_repetitions = latent_repetitions

        self.options = {
            "return_latent_only": return_latent_only,
            "return_mean_only": return_mean_only,
            "variance_scale": variance_scale,
            "latent_repetitions": latent_repetitions,
            "version": 2,
        }

    def forward(self, intermediate_latent):
        if torch.is_tensor(intermediate_latent): # mean and logvar stacked horizontally. Mean comes first.
            split = intermediate_latent.shape[1] // 2
            mean = intermediate_latent[:, :split]
            logvar = intermediate_latent[:, split:]
        else: # tuple with (mean, logvar)
            mean = intermediate_latent[0]
            logvar = intermediate_latent[1]
        
        if self.return_mean_only:
            return mean

        if self.latent_repetitions == 1:
            stacked_mean, stacked_logvar = mean, logvar
        else:
            stacked_mean = mean.repeat(self.latent_repetitions, 1)
            stacked_logvar = logvar.repeat(self.latent_repetitions, 1)

        epsilon = torch.randn_like(stacked_logvar, device=logvar.device) 
        latent = stacked_mean + torch.exp(self.variance_scale * stacked_logvar) * epsilon

        if self.return_latent_only:
            return latent
        return latent, mean, logvar
