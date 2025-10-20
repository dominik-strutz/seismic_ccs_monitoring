import torch
import torch.distributions as dist
import math

# def sd2pd(sd):
#     # Chandrakumar2024-yp
#     # torch.log(sd)  = 0.93 * torch.log10(sd) - 0.33
#     pd = torch.pow(10, 0.93 * torch.log10(sd) - 0.33)
#     return pd

def shannon_hartley_theorem(snr, f_max, K=10):
    '''
    Calculate the an estimate of the arrival picking error based on the Shannon-Hartley theorem.
    
    Parameters:
    -----------
    snr: torch.Tensor
        Signal-to-noise ratio in amplitude(signal)/amplitude(noise)
    f_max: torch.Tensor
        Maximum frequency of the signal in Hz
    K: float
        Empirical constant (Aki 1976)
    Returns:
    --------
    eps_sq: torch.Tensor
        Squared error in seconds.Shaped (len(snr), len(f_max)), dimensions of length one are removed.
    '''
    
    if isinstance(snr, (int, float)):
        snr = torch.tensor(snr)
    
    if snr.ndim == 0:
        snr = snr.unsqueeze(0).unsqueeze(-1)
    elif snr.ndim == 1:
        snr = snr.unsqueeze(-1)
        
    if isinstance(f_max, (int, float)):
        f_max = torch.tensor(f_max)
        
    if f_max.ndim == 0:
        f_max = f_max.unsqueeze(0).unsqueeze(0)
    elif f_max.ndim == 1:
        f_max = f_max.unsqueeze(0)
    
    
    # K = 20 empirical constant (Aki 1976)
    snr = 20 * torch.log10(snr) # convert amplitude the logarithmic scale used in Fuggi et al. 2024

    eps_sq = torch.pow(torch.log2(1 + snr/K) * 2 * f_max, -2)
    eps_sq = eps_sq.where(snr > -1e-10, torch.tensor(10.0)**2) # set to large value if snr is zero
    
    eps_sq = torch.minimum(eps_sq, torch.tensor(10.0)**2) # set travel time error to 100 seconds if snr is zero
    
    return eps_sq

def ML2amp_P(ml, r):
    '''
    Convert magnitude to amplitude (zero-to-peak displacement amplitude measured by a seismometer, where its response has been converted to that of a short-period Wood-Anderson seismometer, an instrument that is no longer in routine use. This correction is broadly comparable to a 2 Hz high-pass filter and a gain correction of 2080)

    Parameters:
        ml (torch.Tensor): Local magnitude
        r (torch.Tensor): Epicentral distance in km

    Returns:
        torch.Tensor: Amplitude in horizontal displacement station_noisein nm. Shape is (len(ml), len(r))
    '''
    if ml.dim() == 0:
        ml = ml.unsqueeze(0)
    if r.dim() == 0:
        r = r.unsqueeze(0)
    
    A = torch.pow(10, (ml + 0.95 - 0.0014 * (r/1000) - 0.86 * torch.log10(r/1000)))
            
    return A

def ML2amp_S(ml, r):
    '''
    Convert magnitude to amplitude (zero-to-peak displacement amplitude measured by a seismometer, where its response has been converted to that of a short-period Wood-Anderson seismometer, an instrument that is no longer in routine use. This correction is broadly comparable to a 2 Hz high-pass filter and a gain correction of 2080)

    Parameters:
        ml (torch.Tensor): Local magnitude
        r (torch.Tensor): Epicentral distance in km

    Returns:
        torch.Tensor: Amplitude in horizontal displacement station_noisein nm. Shape is (len(ml), len(r))
    '''
    if ml.dim() == 0:
        ml = ml.unsqueeze(0)
    if r.dim() == 0:
        r = r.unsqueeze(0)
    
    # Kendall Equation 11 (Luckett 2019) S-WAVE
    A = torch.pow(10, (ml - 1.11 * torch.log10(r/1000) - 0.00189 * r/1000 + 1.16*torch.exp(-0.2*r/1000) + 2.09))
        
    return A 

class Data_Likelihood:
    def __init__(
        self,
        forward_function,
        frequency,
        sigma_vel,
        ):
        
        self.forward_function = forward_function
        self.frequency        = frequency
        self.sigma_vel        = sigma_vel
        self.K_sh             = 10
    
    def __call__(self, nuisance_samples, model_samples, design):

        if model_samples.ndim == 1:
            model_samples = model_samples.unsqueeze(0)
        if design.ndim == 1:
            design = design.unsqueeze(0)

        if design.shape[-1] != 5:
            raise ValueError('Design must have shape (N, 5) where N is the number of receivers. Each row must be (x, y, z, noise_vert, noise_horiz)')

        model_shape = model_samples.shape
        model_samples = model_samples.flatten(start_dim=0, end_dim=-2)
        
        horizontal_distance = torch.cdist(model_samples[..., :2], design[..., :2])
        horizontal_distance = horizontal_distance.reshape(*model_shape[:-1], design.shape[0])

        mean = self.forward_function(model_samples, design)
        mean = mean.reshape(*model_shape[:-1], design.shape[0])
                
        station_noise_vert = design[..., 3]
        station_noise_horiz = design[..., 3]
        
        magnitude   = nuisance_samples

        signal_amplitude_P = ML2amp_P(magnitude, horizontal_distance)
        signal_amplitude_S = ML2amp_S(magnitude, horizontal_distance)
        
        snr_P = signal_amplitude_P / (math.sqrt(2) * station_noise_vert) # station noise is in micro meters
        snr_S = signal_amplitude_S / (math.sqrt(2) * station_noise_horiz)
        
        arrival_var_obs_P  = shannon_hartley_theorem(snr_P, self.frequency, self.K_sh)
        arrival_var_obs_S  = shannon_hartley_theorem(snr_S, self.frequency, self.K_sh)
                              
        arrival_var_vel  = mean * self.sigma_vel**2
        
        std =  torch.sqrt(arrival_var_obs_P + arrival_var_obs_S + arrival_var_vel)
        
        
        # if any of the std is below 1e-9, set it to 1e-9
        std = torch.maximum(std, torch.tensor(1e-9))
        
        return dist.Independent(dist.Normal(mean, std), 1)