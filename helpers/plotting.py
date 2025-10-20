import torch
import numpy as np
import matplotlib.pyplot as plt

def plot_pdf_dist_EN(
    prior_dist,
    ax,
    endurance_data,
    hornsea_4_data,
    contour_kwargs=dict(),
    ):
    
    local_x_min = prior_dist.mean[0] - prior_dist.stddev[0]*3
    local_x_max = prior_dist.mean[0] + prior_dist.stddev[0]*3
    
    local_y_min = prior_dist.mean[1] - prior_dist.stddev[1]*3
    local_y_max = prior_dist.mean[1] + prior_dist.stddev[1]*3
    
    local_d_min, local_d_max =        0, 3000    # meters
    
    horizontal_spacing = 500 # meters
    vertical_spacing = 50 # meters

    x_grid = torch.arange(local_x_min, local_x_max, horizontal_spacing, dtype=torch.float32)
    y_grid = torch.arange(local_y_min, local_y_max, horizontal_spacing, dtype=torch.float32)
    z_grid = torch.arange(local_d_min, local_d_max, vertical_spacing, dtype=torch.float32)
    
    Nx, Ny, Nz = len(x_grid), len(y_grid), len(z_grid)

    prior_grid = torch.stack(torch.meshgrid(x_grid, y_grid, z_grid, indexing='ij'), dim=-1).reshape(-1, 3)

    prior_log_prob = prior_dist.log_prob(prior_grid)
    prior_log_prob = prior_log_prob.reshape(Nx, Ny, Nz)
    
    ax.contourf(
        x_grid, y_grid, prior_log_prob.exp().sum(-1).T, **contour_kwargs)

    if endurance_data is not None:
        ax.plot(endurance_data.x, endurance_data.y, color='tab:orange', linewidth=1.5, alpha=0.6, linestyle='--')
        ax.fill(endurance_data.x, endurance_data.y, color='tab:orange', alpha=0.01,)
        ax.plot([], [], color='tab:orange', linewidth=2, linestyle='--', label='Endurance area')
    
    if hornsea_4_data is not None:
        ax.plot(hornsea_4_data.x, hornsea_4_data.y, color='tab:purple', linewidth=1.5, alpha=0.6, linestyle='--')
        ax.fill(hornsea_4_data.x, hornsea_4_data.y, color='tab:purple', alpha=0.01)
        ax.plot([], [], color='tab:purple', linewidth=2, linestyle='--', label='Hornsea 4 area')
    
    
    ax.scatter(
        prior_dist.component_distribution.mean[..., 0],
        prior_dist.component_distribution.mean[..., 1],
        alpha=0.7, edgecolors='none',
        marker='.', color='black', label='Wells', s=100)
    
    ax.set_xlabel('Easting [km]')
    ax.set_ylabel('Northing [km]')

    ax.set_xlim(local_x_min, local_x_max)
    ax.set_ylim(local_y_min, local_y_max)

    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x/1e3:.0f}'))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y/1e3:.0f}'))

    ax.set_aspect('equal')

    ax.legend(facecolor='white', framealpha=1)


def plot_pdf_array_EN(
    pdf_array,
    ax,
    prior_dist=None,
    model_sample=None,
    endurance_data=None,
    hornsea_4_data=None,
    contour_kwargs=dict(),
    ):
    
    x_grid = pdf_array.coords['x'].values
    y_grid = pdf_array.coords['y'].values

    ax.contourf(
        x_grid, y_grid, np.exp(pdf_array.values).sum(-1).T, **contour_kwargs)

    if endurance_data is not None:
        ax.plot(endurance_data.x, endurance_data.y, color='tab:orange', linewidth=1.5, alpha=0.6, linestyle='--')
        ax.fill(endurance_data.x, endurance_data.y, color='tab:orange', alpha=0.01,)
        ax.plot([], [], color='tab:orange', linewidth=2, linestyle='--', label='Endurance area')
    
    if hornsea_4_data is not None:
        ax.plot(hornsea_4_data.x, hornsea_4_data.y, color='tab:purple', linewidth=1.5, alpha=0.6, linestyle='--')
        ax.fill(hornsea_4_data.x, hornsea_4_data.y, color='tab:purple', alpha=0.01)
        ax.plot([], [], color='tab:purple', linewidth=2, linestyle='--', label='Hornsea 4 area')
    
    if prior_dist is not None:
        ax.scatter(
            prior_dist.component_distribution.mean[..., 0],
            prior_dist.component_distribution.mean[..., 1],
            alpha=0.7, edgecolors='none',
            marker='.', color='black', label='Wells', s=100)

    if model_sample is not None:
        ax.scatter(model_sample[0], model_sample[1], s=40,
            marker='*', color='darkred', label='Model sample', linewidth=0.0)
    
    ax.set_xlabel('Easting [km]')
    ax.set_ylabel('Northing [km]')

    ax.set_xlim(model_sample[0] - 2e4, model_sample[0] + 2e4)
    ax.set_ylim(model_sample[1] - 2e4, model_sample[1] + 2e4)

    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x/1e3:.0f}'))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y/1e3:.0f}'))

    ax.set_aspect('equal')

    ax.legend(facecolor='white', framealpha=1)

def plot_posterior_array_EZ(
    posterior_log_prob,
    ax,
    prior_log_prob = None,
    prior_dist=None,
    model_sample=None,
    posterior_contour_kwargs=dict(),
    prior_contour_kwargs=dict(),
    ):
    
    x_grid = posterior_log_prob.coords['x'].values
    z_grid = posterior_log_prob.coords['z'].values
    
    ax.contourf(
    x_grid, z_grid, np.exp(posterior_log_prob.values).sum(1).T,
    **posterior_contour_kwargs)

    if prior_log_prob is not None:
        ax.contour(
            x_grid, z_grid, np.exp(prior_log_prob.values).sum(1).T,
            **prior_contour_kwargs, zorder=-10, linewidths=0.5)

    if prior_dist is not None:
        ax.scatter(
            prior_dist.component_distribution.mean[..., 0],
            prior_dist.component_distribution.mean[..., 2],
            alpha=1.0, edgecolors='none',
            marker='.', color='grey', label='Wells', s=100)

    if model_sample is not None:
        ax.scatter(model_sample[0], model_sample[2], s=40,
                    marker='*', color='darkred', label='Model sample', linewidth=0.0)

    ax.set_aspect(5)

    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x/1e3:.0f}'))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda z, _: f'{z/1e3:.1f}'))

    ax.set_xlim(model_sample[0] - 2e4, model_sample[0] + 2e4)
    ax.set_ylim(model_sample[2] - 1e3, model_sample[2] + 1e3)

    ax.set_xlabel('Easting [km]')
    ax.set_ylabel('Depth [km]')

    ax.invert_yaxis()

    
def plot_test_data_samples(
    seismic_stations,
    model_sample,
    BED_class,
    n_samples,
    show=False,
    ):    
    design = torch.from_numpy(
        seismic_stations[['x', 'y', 'depth', 'rms_noise_vert', 'rms_noise_hor']].values).float()
    # set elevation to 0
    design[:, 2] = 0
    
    test_data_dist, _ = BED_class.get_data_likelihood(
        design,
        n_model_samples=n_samples,
        n_nuisance_samples=1)

    clean_samples = test_data_dist.mean
    noisy_samples = test_data_dist.sample()

    # with style.context('./mpl_stylesheet.mplstyle'):
    fig = plt.figure(figsize=(12, 3))
    ax_dict = fig.subplot_mosaic(
        '''abc''',
        gridspec_kw={'width_ratios': [1, 1, 0.5]})

    sta_dist = np.sqrt((design.squeeze()[:, 1].expand(
        n_samples, -1).flatten().numpy()\
            -model_sample[1].numpy())**2 + \
        (design.squeeze()[:, 0].expand(
            n_samples, -1).flatten().numpy()\
                -model_sample[0].numpy())**2)/1e3

    ax_dict['a'].hist2d(
        sta_dist,
        clean_samples.flatten().numpy(),
        range=[(100, 250), (0, 20)],
        bins=[50, 100], cmap='Greens', cmin=1)

    ax_dict['b'].hist2d(
        sta_dist,
        noisy_samples.flatten().numpy(),
        range=[(100, 250), (0, 20)],
        bins=[50, 100], cmap='Greens', cmin=1)

    for ax in list(ax_dict.values())[:2]:
        
        np.random.seed(4)
        for i, (sta_code, sta) in enumerate(seismic_stations.iterrows()):                 
            ax.text(
                sta_dist[i],
                torch.mean(clean_samples[:, i]).item() + 1.0 + np.random.uniform(-1.0, 1.0),
                sta_code,
                fontsize=6,
                ha='right',
                va='bottom',
                color='black',)
            
        ax.set_ylim(0, 20)
        ax.set_xlim(100, 250)
        ax.set_ylabel('tt [s]')
        ax.set_xlabel('distance (km)')

    ax = ax_dict['c']
    ax.set_aspect('equal')

    ax.scatter(design[:, 0], design[:, 1], marker='^', color='tab:blue', label='Seismic stations', linewidth=0.0)

    for i, (sta_code, sta) in enumerate(seismic_stations.iterrows()):        
        ax.text(
            sta['x'],
            sta['y'],
            sta_code,
            fontsize=6,
            ha='left',
            va='bottom',
            color='black')

    ax.scatter(model_sample[0], model_sample[1], marker='*', color='tab:red', label='Model sample', linewidth=0.0)

    ax.set_xlim(-5e4, 3e5)
    ax.set_ylim(-5e4, 5e5)
    
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x/1e3:.0f}'))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y/1e3:.0f}'))

    ax.set_xlabel('Easting [km]')
    ax.set_ylabel('Northing [km]')

    if show:
        plt.show()
    else:
        return fig, ax_dict