# NetCDF Resampler

A Python tool for resampling geospatial NetCDF data to regular grids using nearest-neighbor interpolation.

## Features

- Resample xarray DataArrays to regular grids
- Command-line interface for batch processing
- Support for various latitude/longitude coordinate naming conventions
- Configurable resampling parameters
- Preservation of metadata and attributes

## Installation

### Prerequisites

- Python 3.8+
- [pyresample](https://pyresample.readthedocs.io/)
- [xarray](https://xarray.pydata.org/)
- [numpy](https://numpy.org/)

### Install dependencies

```bash
pip install -r requirements.txt