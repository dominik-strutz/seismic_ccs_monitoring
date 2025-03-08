import math
from numbers import Number

import numpy as np
import shapely

import torch
import torch.distributions as dist
from torch import Tensor, Size
from torch.distributions import constraints, Distribution, Uniform, Normal
from torch.distributions.utils import broadcast_all

from scipy.spatial import ConvexHull
from matplotlib.path import Path

from zuko.distributions import BoxUniform


#################################################################################
################################# Empirical ####################################
#################################################################################


class Empirical(Distribution):
    r"""
    Taken from the Pyro library: https://docs.pyro.ai/en/stable/_modules/pyro/distributions/empirical.html#Empirical
     
    Empirical distribution associated with the sampled data. Note that the shape
    requirement for `log_weights` is that its shape must match the leftmost shape
    of `samples`. Samples are aggregated along the ``aggregation_dim``, which is
    the rightmost dim of `log_weights`.

    Example:

    >>> emp_dist = Empirical(torch.randn(2, 3, 10), torch.ones(2, 3))
    >>> emp_dist.batch_shape
    torch.Size([2])
    >>> emp_dist.event_shape
    torch.Size([10])

    >>> single_sample = emp_dist.sample()
    >>> single_sample.shape
    torch.Size([2, 10])
    >>> batch_sample = emp_dist.sample((100,))
    >>> batch_sample.shape
    torch.Size([100, 2, 10])

    >>> emp_dist.log_prob(single_sample).shape
    torch.Size([2])
    >>> # Vectorized samples cannot be scored by log_prob.
    >>> with pyro.validation_enabled():
    ...     emp_dist.log_prob(batch_sample).shape
    Traceback (most recent call last):
    ...
    ValueError: ``value.shape`` must be torch.Size([2, 10])

    :param torch.Tensor samples: samples from the empirical distribution.
    :param torch.Tensor log_weights: log weights (optional) corresponding
        to the samples.
    """

    arg_constraints = {}
    support = dist.constraints.real
    has_enumerate_support = True

    def __init__(self, samples, log_weights, validate_args=None):
        self._samples = samples
        self._log_weights = log_weights
        sample_shape, weight_shape = samples.size(), log_weights.size()
        if (
            weight_shape > sample_shape
            or weight_shape != sample_shape[: len(weight_shape)]
        ):
            raise ValueError(
                "The shape of ``log_weights`` ({}) must match "
                "the leftmost shape of ``samples`` ({})".format(
                    weight_shape, sample_shape
                )
            )
        self._aggregation_dim = log_weights.dim() - 1
        event_shape = sample_shape[len(weight_shape) :]
        self._categorical = dist.Categorical(logits=self._log_weights)
        super().__init__(
            batch_shape=weight_shape[:-1],
            event_shape=event_shape,
            validate_args=validate_args,
        )

    @property
    def sample_size(self):
        """
        Number of samples that constitute the empirical distribution.

        :return int: number of samples collected.
        """
        return self._log_weights.numel()

    def sample(self, sample_shape=torch.Size()):
        sample_idx = self._categorical.sample(
            sample_shape
        )  # sample_shape x batch_shape
        # reorder samples to bring aggregation_dim to the front:
        # batch_shape x num_samples x event_shape -> num_samples x batch_shape x event_shape
        samples = (
            self._samples.unsqueeze(0)
            .transpose(0, self._aggregation_dim + 1)
            .squeeze(self._aggregation_dim + 1)
        )
        # make sample_idx.shape compatible with samples.shape: sample_shape_numel x batch_shape x event_shape
        sample_idx = sample_idx.reshape(
            (-1,) + self.batch_shape + (1,) * len(self.event_shape)
        )
        sample_idx = sample_idx.expand((-1,) + samples.shape[1:])
        return samples.gather(0, sample_idx).reshape(sample_shape + samples.shape[1:])


    def log_prob(self, value):
        """
        Returns the log of the probability mass function evaluated at ``value``.
        Note that this currently only supports scoring values with empty
        ``sample_shape``.

        :param torch.Tensor value: scalar or tensor value to be scored.
        """
        if self._validate_args:
            if value.shape != self.batch_shape + self.event_shape:
                raise ValueError(
                    "``value.shape`` must be {}".format(
                        self.batch_shape + self.event_shape
                    )
                )
        if self.batch_shape:
            value = value.unsqueeze(self._aggregation_dim)
        selection_mask = self._samples.eq(value)
        # Get a mask for all entries in the ``weights`` tensor
        # that correspond to ``value``.
        for _ in range(len(self.event_shape)):
            selection_mask = selection_mask.min(dim=-1)[0]
        selection_mask = selection_mask.type(self._categorical.probs.type())
        return (self._categorical.probs * selection_mask).sum(dim=-1).log()


    def _weighted_mean(self, value, keepdim=False):
        weights = self._log_weights.reshape(
            self._log_weights.size()
            + torch.Size([1] * (value.dim() - self._log_weights.dim()))
        )
        dim = self._aggregation_dim
        max_weight = weights.max(dim=dim, keepdim=True)[0]
        relative_probs = (weights - max_weight).exp()
        return (value * relative_probs).sum(
            dim=dim, keepdim=keepdim
        ) / relative_probs.sum(dim=dim, keepdim=keepdim)

    @property
    def event_shape(self):
        return self._event_shape

    @property
    def mean(self):
        if self._samples.dtype in (torch.int32, torch.int64):
            raise ValueError(
                "Mean for discrete empirical distribution undefined. "
                + "Consider converting samples to ``torch.float32`` "
                + "or ``torch.float64``. If these are samples from a "
                + "`Categorical` distribution, consider converting to a "
                + "`OneHotCategorical` distribution."
            )
        return self._weighted_mean(self._samples)

    @property
    def variance(self):
        if self._samples.dtype in (torch.int32, torch.int64):
            raise ValueError(
                "Variance for discrete empirical distribution undefined. "
                + "Consider converting samples to ``torch.float32`` "
                + "or ``torch.float64``. If these are samples from a "
                + "`Categorical` distribution, consider converting to a "
                + "`OneHotCategorical` distribution."
            )
        mean = self.mean.unsqueeze(self._aggregation_dim)
        deviation_squared = torch.pow(self._samples - mean, 2)
        return self._weighted_mean(deviation_squared)

    @property
    def log_weights(self):
        return self._log_weights

    def enumerate_support(self, expand=True):
        # Empirical does not support batching, so expanding is a no-op.
        return self._samples

class Sobol_BoxUniform(BoxUniform):
    def __init__(self, lower, upper, ndims: int = 1):
        super().__init__(lower, upper, ndims)
        self.low = lower if torch.is_tensor(lower) else torch.tensor(lower)
        self.high = upper if torch.is_tensor(upper) else torch.tensor(upper)
    def rsample(self, sample_shape=torch.Size()):
        n = torch.prod(torch.tensor(sample_shape))
        output_shape = sample_shape + self.low.shape
        unscaled_samples =  torch.quasirandom.SobolEngine(
            dimension=self.low.shape[0],
            scramble=True,
            seed=torch.randint(0, 1000000, (1,)).item() ).draw(n).to(self.low.device).reshape(output_shape)
        return self.low + unscaled_samples * (self.high - self.low)
    def sample(self, sample_shape=torch.Size()):
        return self.rsample(sample_shape)


class Hull_Distribution(Distribution):
    def __init__(self, polygons, depth_dist, base_dist='uniform'):
        
        if isinstance(polygons, shapely.geometry.Polygon):
            polygons = [polygons]
                
        self.poly_area = sum([poly.area for poly in polygons])
        self.poly_volume = self.poly_area
        
        self.const_prob = 1.0 / self.poly_volume
        self.log_const_prob = np.log(self.const_prob)
                
        # self.bounds = self.shapley_poly.bounds
        self.bounds = np.array([poly.bounds for poly in polygons]).T
        
        self.bounds = np.array([
            np.min(self.bounds[0]),
            np.min(self.bounds[1]),
            np.max(self.bounds[2]),
            np.max(self.bounds[3])])
        
        
        self.bounds_area = (self.bounds[2]-self.bounds[0])*(self.bounds[3]-self.bounds[1])
        
        if base_dist == 'uniform':
            self.box_dist = BoxUniform(
                lower=self.bounds[:2], upper=self.bounds[2:])
        elif base_dist == 'sobol':
            self.box_dist = Sobol_BoxUniform(
                lower=self.bounds[:2], upper=self.bounds[2:])

        else:
            raise ValueError(f'base_dist must be "uniform" or "sobol", not {base_dist}')

        # self.convex_hull = ConvexHull(self.points)
        # self.hull_path = Path(np.array(self.shapley_poly.exterior.xy).T)
        self.hullpaths = [Path(np.array(poly.exterior.xy).T) for poly in polygons]
        self.depth_dist = depth_dist
        
        
    def sample(self, sample_shape: Size = 1) -> Tensor:
        
        if isinstance(sample_shape, int):
            sample_shape = (sample_shape,)
        if isinstance(sample_shape, tuple):
            sample_shape = torch.Size(sample_shape)
        if isinstance(sample_shape, list):
            sample_shape = torch.Size(sample_shape)
        
        n = torch.prod(torch.tensor(sample_shape))
        n_buffer = int(n*(self.bounds_area/self.poly_area)*3.0)

        while True:
            rand_points = self.box_dist.sample((n_buffer,))
                    
            mask_list = np.array([hull.contains_points(rand_points).astype(int) for hull in self.hullpaths])
            mask_list = torch.tensor(mask_list, dtype=torch.bool)
            mask = mask_list.sum(0) > 0
            
            rand_points = rand_points[mask]
                        
            if len(rand_points) >= n:
                break
        
        rand_points = rand_points[:n]
        depth = self.depth_dist.sample(sample_shape)
        rand_points = torch.cat([rand_points, depth[..., None]], dim=-1)
        rand_points = rand_points.reshape(sample_shape + (3,))
        
        return rand_points.float()