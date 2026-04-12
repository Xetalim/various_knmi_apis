import datetime

import h5py
import numpy as np
import xarray as xr
from pyproj import Proj, Transformer
from osgeo import gdal
import tempfile
import pandas as pd
import pathlib


def convert_accum_to_nc(h5_path, nc_path=None):
    """Convert an accumulated precipitation HDF5 file to a gridded NetCDF.

    Parameters
    ----------
    h5_path : str or pathlib.Path
        Path to the input HDF5 file.
    nc_path : str or pathlib.Path, optional
        Target NetCDF path. If omitted, a .nc file is written next to
        the input file.
    """

    h5_path = pathlib.Path(h5_path)
    if not h5_path.suffix:
        h5_path = h5_path.with_suffix(".h5")

    if not h5_path.is_file():
        raise FileNotFoundError(f"Input HDF5 file not found: {h5_path}")

    if nc_path is None:
        nc_path = h5_path.with_suffix(".nc")
    else:
        nc_path = pathlib.Path(nc_path)

    nc_path.parent.mkdir(parents=True, exist_ok=True)

    if nc_path.is_file():
        return str(nc_path)

    # Open h5 file into numpy array
    f = h5py.File(str(h5_path), "r")

    calibration_formulas = str(f["/image1/calibration"].attrs["calibration_formulas"])
    missing_data = int(f["/image1/calibration"].attrs["calibration_missing_data"])
    out_of_image = int(f["/image1/calibration"].attrs["calibration_out_of_image"])

    datetimefmt = "%d-%b-%Y;%H:%M:%S.%f"

    start_date = datetime.datetime.strptime(
        f["/overview"].attrs["product_datetime_start"].decode("utf-8"), datetimefmt
    )
    end_date = datetime.datetime.strptime(
        f["/overview"].attrs["product_datetime_end"].decode("utf-8"), datetimefmt
    )
    string_temp = [str(x) for x in calibration_formulas.split("=")][1]
    zscale = float([str(x) for x in string_temp.split("*")][0])
    string_temp = [str(x) for x in calibration_formulas.split("+")][1]
    try:
        zoffset = float(string_temp.replace("'", ""))
    except:
        zoffset = 0
    try:
        zoffset = float(string_temp.replace("']", ""))
    except:
        pass
    im = np.copy(f["image1"]["image_data"])
    im = im.astype(np.float32)
    f.close()
    arr = im

    # Define the stereographic projection and WGS84
    stereo_proj = Proj(
        "+proj=stere +x_0=0 +y_0=0 +lat_0=90 +lon_0=0 +lat_ts=60 +a=6378137 +b=6356752 +units=km"
    )
    wgs84_proj = "EPSG:4326"

    # Create a transformer
    transformer = Transformer.from_proj(stereo_proj, wgs84_proj)

    # Compute the grid cell size
    fac = 1
    x = np.linspace(0, 700 * fac, 700)
    y = np.linspace(-3650 * fac, -765 * fac - 3650 * fac, 765)
    x_grid, y_grid = np.meshgrid(x, y)

    # Transform the grid to WGS84
    lat, lon = transformer.transform(x_grid, y_grid)

    df = pd.DataFrame(
        {
            "accumulation": arr.flatten(),
            "longitude": lon.flatten(),
            "latitude": lat.flatten(),
        }
    )
    df = df[(df.accumulation != out_of_image) & (df.accumulation != missing_data)]

    # Use a real temporary directory for CSV/VRT/NetCDF intermediates.
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = pathlib.Path(tmpdir)
        f1 = tmpdir / "points.csv"
        f2 = tmpdir / "grid.nc"
        f3 = tmpdir / "points.vrt"

        df.to_csv(f1, index=False)

        with open(f3, "w") as fn_vrt:
            fn_vrt.write("<OGRVRTDataSource>\n")
            fn_vrt.write('\t<OGRVRTLayer name="%s">\n' % f1.stem)
            fn_vrt.write("\t\t<SrcDataSource>%s</SrcDataSource>\n" % f1)
            fn_vrt.write("\t\t<GeometryType>wkbPoint</GeometryType>\n")
            fn_vrt.write("\t\t\t<LayerSRS>WGS84</LayerSRS>\n")
            fn_vrt.write(
                '\t\t<GeometryField encoding="PointFromColumns" x="longitude" y="latitude" z="accumulation"/>\n'
            )
            fn_vrt.write("\t</OGRVRTLayer>\n")
            fn_vrt.write("</OGRVRTDataSource>\n")

        gdal.SetConfigOption("NUM_THREADS", "ALL_CPUS")
        gdal.SetConfigOption("GDAL_CACHEMAX", "2000")
        gdal.Grid(
            str(f2),
            str(f3),
            format="NetCDF",
            algorithm="nearest:nodata=9999:radius=0.01",
            outputType=gdal.GDT_Float32,
        )

        ds = xr.open_dataset(f2)
    new_ds = xr.Dataset(
        {"tp": (["time", "longitude", "latitude"], np.array([ds.Band1.values]), {})},
        coords={
            "longitude": (ds.lon.values),
            "latitude": (ds.lat.values),
            "time": (("time"), np.array([end_date])),
            "time_bounds": (["time", "nv"], np.array([[start_date, end_date]])),
        },
    )
    new_ds = new_ds.where(
        (new_ds["tp"] != out_of_image) & (new_ds["tp"] != missing_data)
    )
    new_ds["tp"] = new_ds["tp"] * zscale + zoffset
    new_ds.tp.attrs["units"] = "mm"
    new_ds.tp.attrs["cell_methods"] = "time: sum"
    new_ds["time"].attrs["bounds"] = "time_bounds"
    new_ds["time"].encoding = {
        "units": "minutes since 2020-01-01",
        "calendar": "standard",
    }
    new_ds["time_bounds"].encoding = {
        "units": "minutes since 2020-01-01",
        "calendar": "standard",
    }
    new_ds["longitude"].encoding = {"units": "degrees_east", "axis": "X"}
    new_ds["latitude"].encoding = {"units": "degrees_north", "axis": "Y"}

    new_ds.to_netcdf(str(nc_path))

    return str(nc_path)


def convert_to_nc(h5_path, nc_path=None):
    """Convert a 2D KNMI radar HDF5 file to NetCDF.

    Parameters
    ----------
    h5_path : str or pathlib.Path
        Path to the input HDF5 file.
    nc_path : str or pathlib.Path, optional
        Target NetCDF path. If omitted, a .nc file is written next to
        the input file.
    """

    h5_path = pathlib.Path(h5_path)
    if not h5_path.suffix:
        h5_path = h5_path.with_suffix(".h5")

    if not h5_path.is_file():
        raise FileNotFoundError(f"Input HDF5 file not found: {h5_path}")

    if nc_path is None:
        nc_path = h5_path.with_suffix(".nc")
    else:
        nc_path = pathlib.Path(nc_path)

    nc_path.parent.mkdir(parents=True, exist_ok=True)

    if nc_path.is_file():
        return str(nc_path)

    # Open h5 file into numpy array
    f = h5py.File(str(h5_path), "r")

    calibration_formulas = str(f["/image1/calibration"].attrs["calibration_formulas"])
    string_temp = [str(x) for x in calibration_formulas.split("=")][1]
    zscale = float([str(x) for x in string_temp.split("*")][0])
    string_temp = [str(x) for x in calibration_formulas.split("+")][1]
    try:
        zoffset = float(string_temp.replace("'", ""))
    except:
        zoffset = 0
    try:
        zoffset = float(string_temp.replace("']", ""))
    except:
        pass
    im = np.copy(f["image1"]["image_data"])
    im = im.astype(np.float32)
    f.close()
    arr = np.ma.masked_where(im == 255.0, im)

    # Define the stereographic projection and WGS84
    stereo_proj = Proj(
        "+proj=stere +x_0=0 +y_0=0 +lat_0=90 +lon_0=0 +lat_ts=60 +a=6378137 +b=6356752 +units=m"
    )
    wgs84_proj = "EPSG:4326"

    # Create a transformer
    transformer = Transformer.from_proj(stereo_proj, wgs84_proj)

    # Compute the grid cell size
    x = np.linspace(0, 700 * 1000, 700)
    y = np.linspace(-3650 * 1000, -765 * 1000 - 3650 * 1000, 765)
    x_grid, y_grid = np.meshgrid(x, y)

    # Transform the grid to WGS84
    lat, lon = transformer.transform(x_grid, y_grid)

    new_darray = xr.DataArray(
        data=arr, coords={"lon": (("lon", "lat"), lon), "lat": (("lon", "lat"), lat)}
    )
    new_ds = new_darray.to_dataset(name="reflectivity")
    new_ds["reflectivity"] = (new_ds["reflectivity"] * zscale + zoffset) / 10
    new_ds_nan = new_ds.where(new_ds["reflectivity"] >= 0)
    new_ds_nan.to_netcdf(str(nc_path))

    return str(nc_path)


if __name__ == "__main__":
    # Simple import-time check hook; no CLI behavior.
    print("2d_radar module loaded")
