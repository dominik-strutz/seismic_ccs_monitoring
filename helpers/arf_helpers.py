import math
import torch
from shapely.geometry import Polygon

import matplotlib.pyplot as plt

def slowness_deg2m(slow):
    return slow * (1/111.0e3)

def polygon2coords(
    vertices, n,
    return_angle=True,
    depth_function=None):
    
    if depth_function is None:
        def depth_function(x, y):
            return 0.0
        
    if return_angle:
        n_coords = 4
    else:
        n_coords = 3
        
    coords = torch.zeros((n, n_coords))
    
    polygon = Polygon(vertices)    
    for i in range(n):
        point = polygon.exterior.interpolate(i / n, normalized=True)
        point_ahead = polygon.exterior.interpolate((i + 1e-6) / n, normalized=True)
        point_behind = polygon.exterior.interpolate((i - 1e-6) / n, normalized=True)
               
        coords[i, 0] = torch.tensor(point.x)
        coords[i, 1] = torch.tensor(point.y)
        
        coords[i, 2] = depth_function(point.x, point.y)

        if return_angle:
            cable_azi = torch.arctan2(
                torch.tensor(point_ahead.y) - torch.tensor(point_behind.y),
                torch.tensor(point_ahead.x) - torch.tensor(point_behind.x))
                        
            coords[i, 3] = torch.rad2deg(cable_azi)
        
    return coords


def calculate_arf_slow(
    coordinates,
    frequency,
    velocity,
    inclination_signal=None,
    azimuth_signal=None,
    kx_signal=None,
    ky_signal=None,
    mode = 'standard',
    slow_x = (-0.1, 0.1, 0.01),
    slow_y = (-0.1, 0.1, 0.01),
    ):
    """
    Calculate the array response function (ARF) of a set of coordinates.
    
    Parameters
    ----------
    coordinates : torch.Tensor
        A tensor of shape (N, 3) containing the coordinates of the receivers.
    frequency : float, optional
        The frequency of the signal in Hz.
    velocity : float, optional
        The velocity of the signal in m/s.
    slow_x : tuple, optional
        The slowness in the x direction.
    slow_y : tuple, optional
        The slowness in the y direction.
    ----------
    Returns
    -------
    torch.Tensor
        A tensor of shape (N, N) containing the ARF of the receivers.
    """
    
    # check that either k_x_signal and k_y_signal are provided or inclination_signal and azimuth_signal
    if inclination_signal is not None or azimuth_signal is not None:            
        if kx_signal is None and ky_signal is None:
            kx_signal = (1/velocity) * math.sin(math.radians(azimuth_signal)) * math.sin(math.radians(inclination_signal))
            ky_signal = (1/velocity) * math.cos(math.radians(azimuth_signal)) * math.sin(math.radians(inclination_signal))
            kz_signal = (1/velocity) * math.cos(math.radians(inclination_signal))
            
            slowness_signal = math.sqrt(kx_signal**2 + ky_signal**2 + kz_signal**2)
        else:
            raise ValueError('Provide either k_x_signal and k_y_signal or inclination_signal and azimuth_signal')
    else:
        if kx_signal is None and ky_signal is None:
            kx_signal = 0.0
            ky_signal = 0.0
        kz_signal = 0.0
            
    slowness_signal = math.sqrt(kx_signal**2 + ky_signal**2 + kz_signal**2)
            
    N_rec = coordinates.shape[0]
      

    mean_position = torch.mean(coordinates[:, :3], axis=0)
    relative_coordinates = coordinates[:, :3] - torch.tile(
        mean_position, (N_rec, 1)
    )

    if mode == 'DAS_p' or mode == 'DAS_s':
        if coordinates.shape[1] == 4:
            receiver_azimuth = coordinates[:, 3]
        else:
            raise ValueError('Receiver azimuths are required for DAS_p and DAS_s. Provide them as the 4th column of the coordinates.')

    slow_x_gridded = torch.arange(slow_x[0], slow_x[1] + slow_x[2], slow_x[2])
    slow_y_gridded = torch.arange(slow_y[0], slow_y[1] + slow_y[2], slow_y[2])
        
    n_slow_x = slow_x_gridded.shape[0]
    n_slow_y = slow_y_gridded.shape[0]
    
    slow_x_gridded, slow_y_gridded = torch.meshgrid(
        slow_x_gridded, slow_y_gridded, indexing='ij'
    )
    
    # use horizontal slowness and the velocity to calculate the inclination
    inclination = torch.atan2(
        torch.sqrt(slow_x_gridded ** 2 + slow_y_gridded ** 2), torch.tensor(1/velocity)
    )
    slow_z = torch.cos(inclination) / velocity

    wave_number = 2 * torch.pi * frequency
        
    steering_vectors = torch.exp(
        1j
        * wave_number
        * (
              ((slow_x_gridded.flatten().unsqueeze(-1) - kx_signal) * relative_coordinates[:, 0][None])
            + ((slow_y_gridded.flatten().unsqueeze(-1) - ky_signal) * relative_coordinates[:, 1][None])
            + ((slow_z.flatten().unsqueeze(-1) - kz_signal) * coordinates[:, 2][None])
        )
    )
    if mode == 'DAS_p' or mode == 'DAS_s':
        pp = torch.sqrt(slow_x_gridded ** 2 + slow_y_gridded ** 2) / slowness_signal
        pp = pp.reshape(-1, 1)
            
        ph = torch.deg2rad(receiver_azimuth)[None].expand(steering_vectors.shape[0], -1) - \
            torch.atan2(slow_y_gridded, slow_x_gridded).reshape(-1, 1)
    
        cp = torch.cos(ph)
        sp = torch.sin(ph)
        if mode == 'DAS_p':
            steering_vectors = steering_vectors * pp * cp**2
        elif mode == 'DAS_s':
            steering_vectors = steering_vectors * pp * cp * sp
                
    elif mode == 'standard':
        pass
    else:
        raise ValueError('Invalid mode')
    
    arf = steering_vectors.sum(axis=-1).abs() / N_rec
    
    arf = arf.reshape(n_slow_x, n_slow_y)
    
    
    return arf.float()


def calculate_arf_angle(
    coordinates,
    frequency,
    velocity,
    azimuth_signal=0.0,
    inclination_signal=0.0,
    inclination = (0, 90, 1),
    azimuth = (0, 360, 1),
    ):
    """
    Calculate the array response function (ARF) of a set of coordinates.

    Parameters
    ----------
    coordinates : torch.Tensor
        A tensor of shape (N, 3) containing the coordinates of the receivers.
    frequency : float, optional
        The frequency of the signal in Hz.
    velocity : float, optional
        The velocity of the signal in m/s.
    inclination : tuple, optional
        The inclination angles in degrees.
    azimuth : tuple, optional
        The azimuth angles in degrees.
    reference_receiver : int, optional
        The index of the reference receiver.

    Returns
    -------
    torch.Tensor
        A tensor of shape (N, N) containing the ARF of the receivers.
    """
    N = coordinates.shape[0]
    
    # slowness term will be multiplied below
    kx_signal = math.sin(math.radians(inclination_signal)) * math.sin(math.radians(azimuth_signal))
    ky_signal = math.sin(math.radians(inclination_signal)) * math.cos(math.radians(azimuth_signal))
    kz_signal = math.cos(math.radians(inclination_signal))

    mean_position = torch.mean(coordinates, axis=0)
    relative_coordinates = coordinates - torch.tile(
        mean_position, (N, 1)
    )
         
    inclination_gridded = torch.deg2rad(
        torch.arange(inclination[0], inclination[1] + inclination[2], inclination[2])
    )
    azimuth_gridded = torch.deg2rad(
        torch.arange(azimuth[0], azimuth[1] + azimuth[2], azimuth[2])
    )
    n_inc = inclination_gridded.shape[0]
    n_azi = azimuth_gridded.shape[0]

    inclination_gridded, azimuth_gridded = torch.meshgrid(
        inclination_gridded, azimuth_gridded, indexing='ij')
   
    wave_vector_x = (torch.sin(inclination_gridded) * torch.sin(azimuth_gridded)).flatten().unsqueeze(-1)
    wave_vector_y = (torch.sin(inclination_gridded) * torch.cos(azimuth_gridded)).flatten().unsqueeze(-1)
    wave_vector_z = (torch.cos(inclination_gridded)).flatten().unsqueeze(-1)
    wave_number = 2 * torch.pi * frequency * (1 / velocity)

    steering_vectors = torch.exp(
        1j
        * wave_number *
            (
                  ((wave_vector_x - kx_signal) * relative_coordinates[:, 0][None])
                + ((wave_vector_y - ky_signal) * relative_coordinates[:, 1][None])
                + ((wave_vector_z - kz_signal) * relative_coordinates[:, 2][None])
            ),
    )
    steering_vectors = steering_vectors / N
    steering_vectors = steering_vectors.reshape(n_inc, n_azi, N)
    
    arf = steering_vectors.sum(axis=-1).abs()
    return arf.float()

def plot_coordinates(ax, coordinates):
    
    # vary size from 100 to 10 between coordinates length 1 and 100, do not get smaller than 10
    s = max(5, 100 - 90 * (coordinates.shape[0] - 1) / 99)
    
    ax.scatter(coordinates[:, 0], coordinates[:, 1], marker='o', c='k', facecolor='none', s=s)
    
    max_extent = coordinates[:, :2].abs().max()
        
    ax.set_xlim(-max_extent*1.1, max_extent*1.1)
    ax.set_ylim(-max_extent*1.1, max_extent*1.1)
    ax.set_aspect('equal')
    ax.set_title('Array geometry')
    
    ax.set_xlabel('E [m]')
    ax.set_ylabel('N [m]')
    
    
def plot_arf_slow(
    ax, arf_slow, k_lim, **kwargs):

    im = ax.imshow(
        arf_slow.T, aspect='equal', origin='lower',
        extent=(-k_lim, k_lim, -k_lim, k_lim),
        **kwargs)
        
    def m2km(x, _):
        return f'{x*1000:g}' # * instead of / because we are converting from 1/m to 1/km
    
    ax.xaxis.set_major_formatter(m2km)
    ax.yaxis.set_major_formatter(m2km)
        
    ax.set_xlabel('Slowness x [s/km]')
    ax.set_ylabel('Slowness y [s/km]')
    ax.grid(
        color='k', linestyle='--', linewidth=0.5, alpha=0.5)
    
    return im

def plot_arf_angle(
    ax, arf_angle, inclination, azimuth, **kwargs):
    
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    
    im = ax.pcolormesh(
        torch.deg2rad(torch.arange(azimuth[0], azimuth[1] + azimuth[2], azimuth[2])),
        torch.arange(inclination[0], inclination[1] + inclination[2], inclination[2]),
        arf_angle,
        shading='auto',
        **kwargs)
    
    ax.set_xlabel('Inclination [deg]')
    ax.set_ylabel('Azimuth [deg]', labelpad=25)
    
    return im


def update_projection(axd, label, projection='polar', fig=None):
    # adapted from https://stackoverflow.com/a/75485793/2749397
    # by https://stackoverflow.com/users/15330539/kho
    if fig is None:
        fig = plt.gcf()
    subplotspec = axd[label].get_subplotspec()
    axd[label].remove()
    axd[label] = fig.add_subplot(subplotspec, projection=projection)