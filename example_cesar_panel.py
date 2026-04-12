import datetime
import io
import tarfile

import xarray as xr
import hvplot.xarray  # noqa: F401 ensures hvplot is registered
import panel as pn

from knmi_api import CESAR_TOWER_METEO_LA1_T10, get_cesar_tower_meteo_period


def load_cesar_last_n_days(
    days: int = 7, target_dir: str = "data/cesar_tower_meteo_la1_t10"
) -> xr.Dataset:
    """Load CESAR Cabauw tower data for the last ``days`` days.

    This uses ``get_cesar_tower_meteo_period`` to download any missing
    daily NetCDF files and returns a combined xarray Dataset.
    """

    today = datetime.date.today()
    start = today - datetime.timedelta(days=days - 1)

    vfs_paths = get_cesar_tower_meteo_period(
        start_date=start,
        end_date=today,
        target_dir=target_dir,
        dataset=CESAR_TOWER_METEO_LA1_T10,
    )

    if not vfs_paths:
        raise RuntimeError("No CESAR tower files found for requested period")

    # ``get_cesar_tower_meteo_period`` returns virtual tar paths of the form
    # ``tar://<member>.nc::/absolute/path/to/cesar_tower_meteo_la1_t10_YYYYMMDD.tar.gz``.
    # We read the requested NetCDFs from the tar archives directly into
    # memory (BytesIO) and combine them, without creating any temporary
    # files on disk.

    datasets = []
    for vfs in vfs_paths:
        if not vfs.startswith("tar://") or "::" not in vfs:
            # Fallback: treat as a normal on-disk path.
            datasets.append(xr.open_dataset(vfs))
            continue

        rest = vfs[len("tar://") :]
        member_name, tar_path = rest.split("::", 1)

        try:
            with tarfile.open(tar_path, "r:gz") as tf:
                try:
                    member = tf.getmember(member_name)
                except KeyError:
                    continue
                fileobj = tf.extractfile(member)
                if fileobj is None:
                    continue
                data = fileobj.read()
        except tarfile.TarError:
            continue

        ds_single = xr.open_dataset(io.BytesIO(data))
        datasets.append(ds_single)

    if not datasets:
        raise RuntimeError("No CESAR NetCDF files could be read from tar archives")

    ds = xr.combine_by_coords(datasets, combine_attrs="override")
    ds.load()
    for d in datasets:
        d.close()

    return ds


def make_app(days: int = 7):
    """Create a simple Panel app with an hvplot of CESAR data."""

    pn.extension("bokeh")

    ds = load_cesar_last_n_days(days=days)
    data_vars = list(ds.data_vars)
    if not data_vars:
        raise RuntimeError("CESAR dataset has no data variables to plot")

    var_select = pn.widgets.Select(
        name="Variable",
        options=data_vars,
        value=data_vars[0],
    )

    @pn.depends(var_select)
    def var_plot(var):
        da = ds[var]
        if "long_name" in da.attrs:
            title = f"{da.long_name} at Cabauw"
        else:
            title = f"{var} at Cabauw"
        if var == "TA":
            da = da - 273.15  # Convert from Kelvin to Celsius for temperature
        if "time" in da.dims and "z" in da.dims:
            return da.hvplot(
                x="time",
                y="z",
                responsive=True,
                title=title,
                cmap="viridis",
            )
        return da.hvplot(
            title=title,
            responsive=True,
            cmap="viridis",
        )

    return pn.Column(
        f"# CESAR Cabauw",
        "Select which variable to visualise from the CESAR tower dataset.",
        var_select,
        var_plot,
    )


if __name__ == "__main__":
    app = make_app(days=7)
    pn.serve(app, show=True, port=5006)
