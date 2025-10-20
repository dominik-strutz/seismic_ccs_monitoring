import math
import torch
import xarray as xr

class Forward_Function:
    def __init__(self, lookup_path):
        self.lookup_path = lookup_path
        try:
            self.lookup = xr.open_dataset(lookup_path)['t']
            print(f'Loaded lookup table from {lookup_path}')
        except FileNotFoundError:
            raise FileNotFoundError(f'Lookup table not found at {lookup_path}')
        
    def __call__(self, m, d):
            
        horizontal_distance = torch.cdist(m[..., :2], d[..., :2])
        source_depth = m[:, 2].expand(d.shape[0], m.shape[0]).T # defined as depth below sea leveldesign_list
        receiver_depth = -d[:, 2].expand(m.shape[0], d.shape[0]) # defined as depth below sea level

        data = self.lookup.interp(
            receiver_depth=xr.DataArray(receiver_depth.flatten(), dims=['interp']),
            distance=xr.DataArray(horizontal_distance.numpy().flatten(), dims=['interp']),
            source_depth=xr.DataArray(source_depth.flatten(), dims=['interp']),
            method='linear',
            assume_sorted=True,
            kwargs={'fill_value': None} # sometimes None, sometimes 'extrapolate'
        )
        data = torch.as_tensor(data.values.reshape(m.shape[0], d.shape[0]), dtype=torch.float32)
        data = torch.abs(data)
        # data = torch.cdist(m, d[..., :3], p=2) / 6000
        
        return data * (1 - (1.025/math.sqrt(3)))