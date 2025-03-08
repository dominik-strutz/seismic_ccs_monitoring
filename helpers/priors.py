import math
import torch

from torch.distributions import Exponential, Independent
from zuko.distributions import Truncated

def powerlaw_nuisance_distribution(
    Ml_lower = 1.0,
    Ml_upper = 2.0,
    b        = 1.0,
    ):

    # gamma is eqivalent of b in the exponential base
    # p(m) = 10^(-bm) = e^(-gamma m)
    gamma = -b * math.log(10)
    
    nuisance_distribution = Exponential(torch.tensor([-gamma]))
    nuisance_distribution = Truncated(nuisance_distribution, lower=Ml_lower, upper=Ml_upper)
    nuisance_distribution = Independent(nuisance_distribution, 1)
    
    return nuisance_distribution