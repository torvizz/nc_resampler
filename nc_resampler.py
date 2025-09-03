"""
Resampling utilities for geospatial data using pyresample.

This module provides functions to resample xarray DataArrays to regular grids
using nearest-neighbor interpolation with pyresample's kd_tree implementation.
"""

import numpy as np
import xarray as xr
import argparse
import sys
from typing import Tuple, Dict, Any, Optional

from pyresample.geometry import AreaDefinition, SwathDefinition
from pyresample import kd_tree


def check_coords_names(xr_obj: xr.DataArray) -> Tuple[str, str]:
    """
    Identify latitude and longitude coordinate names in an xarray object.
    
    Args:
        xr_obj: xarray DataArray or Dataset to check for coordinate names
        
    Returns:
        Tuple containing (latitude_coord_name, longitude_coord_name)
        
    Raises:
        ValueError: If latitude or longitude coordinates cannot be identified
    """
    if 'latitude' in xr_obj.coords:
        lat_key = 'latitude'
    elif 'lat' in xr_obj.coords:
        lat_key = 'lat'
    else:
        raise ValueError('"lat" or "latitude" coordinate name not found')

    if 'longitude' in xr_obj.coords:
        lon_key = 'longitude'
    elif 'lon' in xr_obj.coords:
        lon_key = 'lon'
    else:
        raise ValueError('"lon" or "longitude" coordinate name not found')

    return lat_key, lon_key


def da_resampler(
    da: xr.DataArray,
    res: float,
    area_extent: Tuple[float, float, float, float],
    area_id: str = 'resample_area',
    description: str = 'resample_area',
    proj_id: str = 'wgs84',
    projection: str = 'EPSG:4326',
    fill_value: float = np.nan,
    radius_of_influence: float = 30000,
    epsilon: float = 1.5
) -> xr.DataArray:
    """
    Resample a DataArray to a regular grid using nearest-neighbor interpolation.
    
    Args:
        da: Input DataArray to resample
        res: Resolution of the output grid in degrees
        area_extent: Geographic extent as (west_lon, south_lat, east_lon, north_lat)
        area_id: Identifier for the target area
        description: Description of the target area
        proj_id: Projection identifier
        projection: Projection string (e.g., 'EPSG:4326' for WGS84)
        fill_value: Value to use for grid cells with no data
        radius_of_influence: Search radius for nearest neighbor (meters)
        epsilon: Allowed error in nearest neighbor search (0=exact)
        
    Returns:
        Resampled DataArray on a regular grid
        
    Example:
        >>> import xarray as xr
        >>> da = xr.DataArray(
        ...     np.random.rand(10, 10),
        ...     coords={'lat': np.linspace(-5, 5, 10), 
        ...             'lon': np.linspace(-5, 5, 10)}
        ... )
        >>> resampled = da_resampler(da, 1.0, (-5, -5, 5, 5))
    """
    lat_key, lon_key = check_coords_names(da)

    wlon, slat, elon, nlat = area_extent

    # Create latitude coordinates
    lats = np.hstack([
        np.arange(res/2, nlat, res)[::-1],  # Northern hemisphere
        np.arange(-res/2, slat, -res)       # Southern hemisphere
    ])
    height = len(lats)

    # Create longitude coordinates
    lons = np.arange(wlon + res/2, elon, res)
    width = len(lons)

    # Define target area
    area_def = AreaDefinition(
        area_id, description, proj_id, projection,
        width, height, area_extent
    )

    # Prepare source data
    var_arr = da.where(da[lon_key].notnull(), drop=True).data
    swath_lon = da[lon_key].where(da[lon_key].notnull(), drop=True).data
    swath_lat = da[lat_key].where(da[lat_key].notnull(), drop=True).data

    swath_def = SwathDefinition(lons=swath_lon, lats=swath_lat)

    # Perform resampling
    resampled_arr = kd_tree.resample_nearest(
        swath_def,
        var_arr,
        area_def,
        radius_of_influence=radius_of_influence,
        epsilon=epsilon,
        fill_value=fill_value,
    )

    # Create output DataArray
    resampled_da = xr.DataArray(
        resampled_arr,
        coords={'lat': ('lat', lats), 'lon': ('lon', lons)},
        dims=('lat', 'lon'),
        name=da.name,
        attrs=da.attrs
    )
    
    return resampled_da


def resample_from_file(
    input_file: str,
    output_file: str,
    variable: str,
    res: float,
    area_extent: Tuple[float, float, float, float],
    **kwargs
) -> None:
    """
    Resample a variable from a NetCDF file and save to a new file.
    
    Args:
        input_file: Path to input NetCDF file
        output_file: Path for output NetCDF file
        variable: Name of variable to resample
        res: Resolution of output grid in degrees
        area_extent: Geographic extent as (west_lon, south_lat, east_lon, north_lat)
        **kwargs: Additional arguments passed to da_resampler
    """
    # Load data
    ds = xr.open_dataset(input_file)
    da = ds[variable]
    
    # Resample
    resampled = da_resampler(da, res, area_extent, **kwargs)
    
    # Create dataset and save
    output_ds = resampled.to_dataset()
    output_ds.to_netcdf(output_file)
    print(f"Resampled data saved to {output_file}")


def parse_area_extent(area_extent_str: str) -> Tuple[float, float, float, float]:
    """
    Parse area extent string into tuple of floats.
    
    Args:
        area_extent_str: String in format "west_lon,south_lat,east_lon,north_lat"
        
    Returns:
        Tuple of (west_lon, south_lat, east_lon, north_lat)
    """
    try:
        values = [float(x.strip()) for x in area_extent_str.split(',')]
        if len(values) != 4:
            raise ValueError("Area extent must have exactly 4 values")
        return tuple(values)
    except ValueError as e:
        raise ValueError(f"Invalid area extent format: {e}")


def main():
    """Command-line interface for nc_resampler."""
    parser = argparse.ArgumentParser(
        description="Resample NetCDF data to a regular grid",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument("input_file", help="Input NetCDF file")
    parser.add_argument("output_file", help="Output NetCDF file")
    parser.add_argument("variable", help="Variable name to resample")
    parser.add_argument("resolution", type=float, help="Output resolution in degrees")
    parser.add_argument("area_extent", 
                       help="Geographic extent as 'west_lon,south_lat,east_lon,north_lat'")
    
    parser.add_argument("--area_id", default="resample_area", 
                       help="Identifier for the target area")
    parser.add_argument("--description", default="resample_area", 
                       help="Description of the target area")
    parser.add_argument("--proj_id", default="wgs84", 
                       help="Projection identifier")
    parser.add_argument("--projection", default="EPSG:4326", 
                       help="Projection string")
    parser.add_argument("--fill_value", type=float, default=np.nan, 
                       help="Fill value for missing data")
    parser.add_argument("--radius", type=float, default=30000, 
                       help="Radius of influence in meters")
    parser.add_argument("--epsilon", type=float, default=1.5, 
                       help="Epsilon parameter for resampling")
    
    args = parser.parse_args()
    
    try:
        area_extent = parse_area_extent(args.area_extent)
        
        resample_from_file(
            input_file=args.input_file,
            output_file=args.output_file,
            variable=args.variable,
            res=args.resolution,
            area_extent=area_extent,
            area_id=args.area_id,
            description=args.description,
            proj_id=args.proj_id,
            projection=args.projection,
            fill_value=args.fill_value,
            radius_of_influence=args.radius,
            epsilon=args.epsilon
        )
        
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()