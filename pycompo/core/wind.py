from __future__ import annotations
import xarray as xr
import numpy as np

from pycompo.core.sst_features import _calc_feature_bg_field

def calc_feature_bg_wind(
        feature_props: xr.Dataset,
        feature_centric_data: list[xr.Dataset],
        wind_vars: tuple[str, str],
        calc_sfcwind: bool=True,
        ) -> xr.Dataset:
    """ """
    # Calculate mean wind components for cutout region
    for var in wind_vars:
        feature_props = _calc_feature_bg_field(
            feature_props, feature_centric_data, var,
            )

    if calc_sfcwind:
        feature_props['bg_sfcwind'] = _calc_windspeed(
            feature_props[f'bg_{wind_vars[0]}'],
            feature_props[f'bg_{wind_vars[1]}'],
        )
        feature_props['bg_sfcwind_dir'] = _calc_winddir(
            feature_props[f'bg_{wind_vars[0]}'],
            feature_props[f'bg_{wind_vars[1]}'],
        )
    return feature_props


def add_wind_grads(
        feature_data_in: list,
        feature_props: xr.Dataset,
        grad_var: str,
        ) -> list:
    """ """
    feature_data_out = []
    for idx, _ in enumerate(feature_props['feature_id']):
        props = feature_props.isel(feature=idx)
        data = feature_data_in[idx]
        wind_grads = _calc_wind_grads(props, data, grad_var)

        data[f'downwind_{grad_var}_grad'] = wind_grads[0]
        data[f'crosswind_{grad_var}_grad'] = wind_grads[1]
        feature_data_out.append(data)

    return feature_data_out


def add_rotate_winds(
        feature_data_in: list,
        feature_props: xr.Dataset,
        ) -> list:
    """ """
    pairs = [
            ("uas_ano", "vas_ano"),
            ("uas", "vas"),
            ("ua_ano", "va_ano"),
            ("ua", "va"),
            #("uas_ano_conv", "vas_ano_conv"),
            #("uas_conv", "vas_conv"),
            #("ua_ano_conv", "va_ano_conv"),
            #("ua_conv", "va_conv"),
        ]
    feature_data_out = []
    for idx, _ in enumerate(feature_props['feature_id']):
        props = feature_props.isel(feature=idx)
        data = feature_data_in[idx]
        for u, v in pairs:
            if u in data.data_vars and v in data.data_vars:
                data[u], data[v] = _rotate_winds(props, data, (u, v))
            
        feature_data_out.append(data)

    return feature_data_out


def add_rotate_winds_conv(
        feature_data_in: list,
        feature_props: xr.Dataset,
        ) -> list:
    """ """
    pairs = [
        (
            "duas_ano_dx", "duas_ano_dy", "dvas_ano_dx", "dvas_ano_dy",
            "downwind_uas_ano_grad", "crosswind_vas_ano_grad",
            ),
        (
            "duas_dx", "duas_dy", "dvas_dx", "dvas_dy",
            "downwind_uas_grad", "crosswind_vas_grad",
            ),
        (
            "dua_ano_dx", "dua_ano_dy", "dva_ano_dx", "dva_ano_dy",
            "downwind_ua_ano_grad", "crosswind_va_ano_grad",
            ),
        (
            "dua_dx", "dua_dy", "dva_dx", "dva_dy",
            "downwind_ua_grad", "crosswind_va_grad",
            ),
        ]
    feature_data_out = []
    for idx, _ in enumerate(feature_props['feature_id']):
        props = feature_props.isel(feature=idx)
        data = feature_data_in[idx]
        for du_dx, du_dy, dv_dx, dv_dy, dur_dr, dus_ds in pairs:
            if (
                du_dx in data.data_vars and du_dy in data.data_vars and
                dv_dx in data.data_vars and dv_dy in data.data_vars
                ):
                data[dur_dr], data[dus_ds] = _rotate_winds_conv(
                    props, data, (du_dx, du_dy, dv_dx, dv_dy),
                    )
            
        feature_data_out.append(data)

    return feature_data_out

def _calc_windspeed(
        u: xr.DataArray | float,
        v: xr.DataArray | float,
        ) -> xr.DataArray | float:
    """Calculate surface wind speed from u and v components."""
    sfcwind_speed = np.sqrt(u**2 + v**2)
    
    if type(sfcwind_speed) == xr.DataArray:
        attrs = {
            'standard_name': "sfcwind",
            'units': "m s-1",
            'long_name': "10m windspeed",
        }
        sfcwind_speed = sfcwind_speed.rename('sfcwind').assign_attrs(attrs)
    return sfcwind_speed


def _calc_winddir(
        u: xr.DataArray | float,
        v: xr.DataArray | float,
        unit: str="deg"
        ) -> xr.DataArray | float:
    """Calculate surface wind direction from u and v components."""
    if unit not in ["rad", "deg"]:
        raise ValueError("Unit must be 'rad' or 'deg'.")
    
    if unit == "deg":
        wind_dir = np.arctan2(u, v) * 180. / np.pi + 180.
        wind_dir = xr.where(wind_dir == 360., 0., wind_dir)
    elif unit == "rad":
        wind_dir = np.arctan2(u, v) + np.pi
        wind_dir = xr.where(wind_dir == 2 *np.pi, 0., wind_dir)

    if type(wind_dir) == xr.DataArray:
        attrs = {
            'standard_name': "sfcwind_dir",
            'units': unit,
            'long_name': "10m wind direction",
        }
        wind_dir = wind_dir.rename('sfcwind').assign_attrs(attrs)
        
    return wind_dir


def _calc_wind_grads(
        feature_props: xr.Dataset,
        feature_data: xr.Dataset,
        grad_var: str,
        ) -> tuple[xr.DataArray, xr.DataArray]:
    """ """
    cos_winddir = feature_props['bg_uas'] / feature_props['bg_sfcwind']
    sin_winddir = feature_props['bg_vas'] / feature_props['bg_sfcwind']
    downwind_sst_grad = \
        cos_winddir * feature_data[f'd{grad_var}_dx'] + \
        sin_winddir * feature_data[f'd{grad_var}_dy']
    crosswind_sst_grad = \
        -sin_winddir * feature_data[f'd{grad_var}_dx'] + \
         cos_winddir * feature_data[f'd{grad_var}_dy']
    
    return (downwind_sst_grad, crosswind_sst_grad)


def _rotate_winds(
        feature_props: xr.Dataset,
        feature_data: xr.Dataset,
        wind_components: tuple[str, str],
        ) -> tuple[xr.DataArray, xr.DataArray]:
    """ """
    zonal_wind = wind_components[0]
    meridional_wind = wind_components[1]
    cos_winddir = feature_props['bg_uas'] / feature_props['bg_sfcwind']
    sin_winddir = feature_props['bg_vas'] / feature_props['bg_sfcwind']
    downwind = \
        cos_winddir * feature_data[zonal_wind] + \
        sin_winddir * feature_data[meridional_wind]
    crosswind = \
        -sin_winddir * feature_data[zonal_wind] + \
         cos_winddir * feature_data[meridional_wind]
    
    return (downwind, crosswind)


def _rotate_winds_conv(
        feature_props: xr.Dataset,
        feature_data: xr.Dataset,
        jacobian: tuple[str, str, str, str],
        ) -> tuple[xr.DataArray, xr.DataArray]:
    """ """
    du_dx = jacobian[0]
    du_dy = jacobian[1]
    dv_dx = jacobian[2]
    dv_dy = jacobian[3]
    cos_winddir = feature_props['bg_uas'] / feature_props['bg_sfcwind']
    sin_winddir = feature_props['bg_vas'] / feature_props['bg_sfcwind']
    dur_dr = \
        cos_winddir**2 * feature_data[du_dx] + \
        sin_winddir**2 * feature_data[dv_dy] + \
        cos_winddir * sin_winddir * (feature_data[du_dy] + feature_data[dv_dx])
    dus_ds = \
        sin_winddir**2 * feature_data[du_dx] + \
        cos_winddir**2 * feature_data[dv_dy] - \
        cos_winddir * sin_winddir * (feature_data[du_dy] + feature_data[dv_dx])
    
    return (-dur_dr, -dus_ds)