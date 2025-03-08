import torch
import xarray as xr

def get_posterior(
    prior_dist,
    design,
    model_sample,
    data_likelihood,
    nuisance_sample=None,
    ):
    
    local_x_min = prior_dist.mean[0] - prior_dist.stddev[0]*3
    local_x_max = prior_dist.mean[0] + prior_dist.stddev[0]*3
    
    local_y_min = prior_dist.mean[1] - prior_dist.stddev[1]*3
    local_y_max = prior_dist.mean[1] + prior_dist.stddev[1]*3
    
    local_d_min, local_d_max = 0, 3000    # meters
    
    horizontal_spacing = 500 # meters
    vertical_spacing = 50 # meters

    x_grid = torch.arange(local_x_min, local_x_max, horizontal_spacing, dtype=torch.float32)
    y_grid = torch.arange(local_y_min, local_y_max, horizontal_spacing, dtype=torch.float32)                                  
    z_grid = torch.arange(local_d_min, local_d_max, vertical_spacing, dtype=torch.float32)
    
    Nx, Ny, Nz = len(x_grid), len(y_grid), len(z_grid)
    
    posterior_grid = torch.stack(torch.meshgrid(x_grid, y_grid, z_grid, indexing='ij'), dim=-1).reshape(-1, 3)
    
    true_data = data_likelihood.forward_function(
        model_sample.unsqueeze(0), design)
    
    prior_log_prob = prior_dist.log_prob(posterior_grid)

    if nuisance_sample is not None:
        likelihood_dist = data_likelihood(
            torch.tensor([nuisance_sample]),
            posterior_grid,
            design)
    else:
        likelihood_dist = data_likelihood(
            posterior_grid,
            design)
        
    likelihood_log_prob = likelihood_dist.log_prob(true_data)
    
    evidence_log_prob = torch.logsumexp(
        likelihood_log_prob + prior_log_prob, dim=0)
    
    posterior_log_prob = likelihood_log_prob + prior_log_prob - evidence_log_prob
    posterior_log_prob = posterior_log_prob.reshape(Nx, Ny, Nz)
    prior_log_prob = prior_log_prob.reshape(Nx, Ny, Nz)
    
    posterior_log_prob = xr.DataArray(
        posterior_log_prob,
        coords=[x_grid, y_grid, z_grid],
        dims=['x', 'y', 'z'],)
    
    prior_log_prob = xr.DataArray(
        prior_log_prob,
        coords=[x_grid, y_grid, z_grid],
        dims=['x', 'y', 'z'],)
    
    return posterior_log_prob, prior_log_prob