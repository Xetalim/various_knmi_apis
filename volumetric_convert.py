import wradlib
import glob
import numpy as np
import datetime
import re
import xarray as xr
import matplotlib.pyplot as plt
from netCDF4 import Dataset
import knmi_api
import os
import tempfile
from pathlib import Path


def VOL_h5_to_nc(h5_path, nc_path=None):
    """Convert a KNMI HDF5 volume file to a gridded NetCDF file.

    Parameters
    ----------
    h5_path : str or pathlib.Path
        Path to the input HDF5 file.
    nc_path : str or pathlib.Path, optional
        Target path for the output NetCDF file. If not provided, the
        file is written next to the input file with the ``.nc``
        extension.
    """

    h5_path = Path(h5_path)
    if not h5_path.suffix:
        h5_path = h5_path.with_suffix(".h5")

    if not h5_path.is_file():
        raise FileNotFoundError(f"Input HDF5 file not found: {h5_path}")

    if nc_path is None:
        nc_path = h5_path.with_suffix(".nc")
    else:
        nc_path = Path(nc_path)

    nc_path.parent.mkdir(parents=True, exist_ok=True)

    h5file = wradlib.io.read_generic_hdf5(str(h5_path))
    elevations = []

    # what is the altitude of the radar?
    sitecoords = (
        h5file["radar1"]["attrs"]["radar_location"][0],
        h5file["radar1"]["attrs"]["radar_location"][1],
        0,
    )

    # define your cartesian reference system
    projstr = "+proj=utm +zone=32 +north"
    projstr = "+proj=sterea +lat_0=52.1561605555556 +lon_0=5.38763888888889 +k=0.9999079 +x_0=155000 +y_0=463000 +ellps=bessel +towgs84=565.4171,50.3319,465.5524,1.9342,-1.6677,9.1019,4.0725 +units=m +no_defs +type=crs"
    # proj = wradlib.georef.proj4_to_osr(projstr)
    proj = wradlib.georef.projection.projstr_to_osr(projstr)
    # containers to hold Cartesian bin coordinates and data
    xyz, poldata = np.array([]).reshape((-1, 3)), np.array([])

    for i in range(14):
        elevation = h5file["scan{i}".format(i=i + 1)]["attrs"]["scan_elevation"][0]
        elevations.append(elevation)
        # get the scan metadata for each elevation
        # where = raw["dataset%d/where"%(i+1)]
        # what  = raw["dataset%d/data1/what"%(i+1)]

        # define arrays of polar coordinate arrays (azimuth and range)
        # az = np.arange(0.,360.,360./where["nrays"])
        nrays = h5file["scan{i}".format(i=i + 1)]["attrs"]["scan_number_azim"][0]
        az = np.arange(0.0, 360.0, 360.0 / nrays)
        # r  = np.arange(where["rstart"], where["rstart"]+where["nbins"]*where["rscale"], where["rscale"])
        rstart = 0.0
        nbins = h5file["scan{i}".format(i=i + 1)]["attrs"]["scan_number_range"][0]
        rscale = h5file["scan{i}".format(i=i + 1)]["attrs"]["scan_range_bin"][0] * 1000
        r = np.arange(rstart, rstart + nbins * rscale, rscale)

        # derive 3-D Cartesian coordinate tuples
        polxyz = wradlib.vpr.volcoords_from_polar(
            sitecoords, elevation, az, r, crs=proj
        )

        # get the scan data for this elevation
        #   here, you can do all the processing on the 2-D polar level
        #   e.g. clutter elimination, attenuation correction, ...

        # parse gain and offset from calibration formula string
        match = re.match(
            "GEO=(\d+\.\d*)\*PV\+(-\d+\.\d*)",
            h5file["scan{i}/calibration".format(i=i + 1)]["attrs"][
                "calibration_Z_formulas"
            ].decode("utf8"),
        )
        gain = float(match.group(1))
        offset = float(match.group(2))
        data_ = offset + gain * h5file["scan{i}/scan_Z_data".format(i=i + 1)]["data"]

        # transfer to containers
        xyz, poldata = np.vstack((xyz, polxyz)), np.append(poldata, data_.ravel())
        # poldata = data_
    # poldata = wradlib.vpr.synthetic_polar_volume(xyz)
    polshape = (len(elevations), len(az), len(r))

    # generate 3-D Cartesian target grid coordinates
    maxrange = 300000
    minelev = np.min(elevations)
    maxelev = np.max(elevations)
    maxalt = 5000.0
    horiz_res = 2000.0
    vert_res = 250.0

    trgxyz, trgshape = wradlib.vpr.make_3d_grid(
        sitecoords, proj, maxrange, maxalt, horiz_res, vert_res
    )

    # interpolate to Cartesian 3-D volume grid
    tstart = datetime.datetime.now()
    gridder = wradlib.vpr.CAPPI(
        xyz, trgxyz, maxrange=maxrange, minelev=minelev, maxelev=maxelev
    )
    gridded = np.ma.masked_invalid(gridder(poldata)).reshape(trgshape)
    print("3-D interpolation took:", datetime.datetime.now() - tstart)

    # Write intermediate volume to a real temporary NetCDF file, then
    # reproject and save to the requested output path.
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_nc_path = Path(tmpdir) / "tmp.nc"

        ncfile = Dataset(str(tmp_nc_path), mode="w")
        xdim = ncfile.createDimension("x", trgshape[2])
        ydim = ncfile.createDimension("y", trgshape[1])
        zdim = ncfile.createDimension("z", trgshape[0])
        refl = ncfile.createVariable("refl", np.float64, ("z", "y", "x"))
        x = ncfile.createVariable("x", np.float64, ("x"))
        y = ncfile.createVariable("y", np.float64, ("y"))
        z = ncfile.createVariable("z", np.float64, ("z"))
        x.units = "m"
        y.units = "m"
        z.units = "m"
        refl.standard_name = "reflectivity"

        refl[:, :, :] = gridded
        x[:] = trgxyz[:, 0].reshape(trgshape)[0, 0, :]
        y[:] = trgxyz[:, 1].reshape(trgshape)[0, :, 0]
        z[:] = trgxyz[:, 2].reshape(trgshape)[:, 0, 0]
        ncfile.close()

        ds = xr.open_dataset(tmp_nc_path, mask_and_scale=False)
        ds_with_crs = ds.rio.write_crs("EPSG:28992")
        dst = ds_with_crs.rio.reproject("EPSG:4326", nodata=np.nan)

        dst.to_netcdf(str(nc_path))
        ds.close()

    return str(nc_path)


if __name__ == "__main__":
    knmi_api.get_3d_radar()
    # files = glob.glob("../data/radar_h5/RAD_NL61_VOL*.h5")
