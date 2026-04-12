import datetime
import os
import shutil
import tarfile
import tempfile

import xarray as xr
import hvplot.xarray  # noqa: F401 ensures hvplot is registered
import panel as pn
import numpy as np

from knmi_api import CEILONET_CHM15K_BACKSCT_LA1_T05, get_ceilonet_backsct_period


def load_ceilonet_last_n_hours(
    hours: int = 6, target_dir: str = "data/ceilonet_chm15k_backsct_la1_t05"
) -> xr.Dataset:
    """Load Ceilonet CHM15k backscatter data for the last ``hours`` hours.

    Uses ``get_ceilonet_backsct_period`` to download any missing
    5-minute NetCDF files and returns a combined xarray Dataset,
    combined by time.
    """

    end = datetime.datetime.utcnow() - datetime.timedelta(minutes=30)
    start = end - datetime.timedelta(hours=hours)

    # ``get_ceilonet_backsct_period`` returns virtual tar paths of the form
    # ``tar://<member>.nc::/absolute/path/to/ceilonet_YYYYMMDD.tar.gz``.
    # We extract the requested NetCDFs into a temporary directory, open them
    # with xarray, load into memory, and then remove the temporary files.

    vfs_paths = get_ceilonet_backsct_period(
        start_time=start,
        end_time=end,
        target_dir=target_dir,
        dataset=CEILONET_CHM15K_BACKSCT_LA1_T05,
        station_id="06260",
    )

    if not vfs_paths:
        raise RuntimeError("No Ceilonet files found for requested period")

    tmpdir = tempfile.mkdtemp(prefix="ceilonet_extract_", dir=target_dir)
    extracted_paths = []

    try:
        for vfs in vfs_paths:
            # Expect pattern: "tar://<member>::<tar_path>"
            if not vfs.startswith("tar://") or "::" not in vfs:
                # Fallback: treat as a normal path.
                extracted_paths.append(vfs)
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

            out_path = os.path.join(tmpdir, os.path.basename(member_name))
            with open(out_path, "wb") as handle:
                handle.write(data)
            extracted_paths.append(out_path)

        if not extracted_paths:
            raise RuntimeError(
                "No Ceilonet NetCDF files could be extracted from tar archives"
            )

        ds = xr.open_mfdataset(extracted_paths, combine="by_coords").load()
    finally:
        # Dataset is fully loaded into memory; we can safely remove the
        # temporary extracted files to keep disk usage low.
        try:
            shutil.rmtree(tmpdir)
        except OSError:
            pass

    return ds


def make_app(hours: int = 6):
    """Create a simple Panel app with an hvplot of Ceilonet data."""

    pn.extension("bokeh")

    ds = load_ceilonet_last_n_hours(hours=hours)
    data_vars = list(ds.data_vars)
    if not data_vars:
        raise RuntimeError("Ceilonet dataset has no data variables to plot")

    # Only allow numeric variables in the selector and clim logic.
    numeric_vars = [v for v in data_vars if np.issubdtype(ds[v].dtype, np.number)]
    if not numeric_vars:
        raise RuntimeError("No numeric Ceilonet variables available for plotting")

    var_select = pn.widgets.Select(
        name="Variable",
        options=numeric_vars,
        value=numeric_vars[0],
    )

    # Global colour limits widget; values outside this range are set to NaN.
    # Derive finite numeric min/max from the first numeric variable.
    ref = ds[numeric_vars[0]]
    ref_vals = ref.values.astype(float)
    global_min = float(np.nanmin(ref_vals))
    global_max = float(np.nanmax(ref_vals))

    # If min/max are equal (or NaN), expand to a small numeric range so
    # the slider has a valid numeric span.
    if not np.isfinite(global_min) or not np.isfinite(global_max):
        global_min, global_max = 0.0, 140
    elif global_min == global_max:
        delta = 1.0 if global_min == 0.0 else abs(global_min) * 0.1
        global_min -= delta
        global_max += delta
    clim = pn.widgets.RangeSlider(
        name="clim",
        width=300,
        start=global_min,
        end=global_max,
        value=(global_min, global_max),
    )

    @pn.depends(var_select, clim.param.value)
    def var_plot(var, clim_value):
        da = ds[var]
        vmin, vmax = clim_value

        # Mask values outside clim to NaN.
        da_masked = da.where((da >= vmin) & (da <= vmax))

        # Many Ceilonet products are time-altitude cross-sections.
        if "time" in da_masked.dims and (
            "altitude" in da_masked.dims or "z" in da_masked.dims
        ):
            y_dim = "altitude" if "altitude" in da_masked.dims else "z"
            return da_masked.hvplot(
                x="time",
                y=y_dim,
                cnorm="eq_hist",
                clim=clim_value,
                title=f"{var} Ceilonet CHM15k backscatter (last {hours} hours)",
            )
        if "time" in da_masked.dims:
            return da_masked.hvplot(
                x="time",
                clim=clim_value,
                title=f"{var} Ceilonet CHM15k backscatter (last {hours} hours)",
            )
        return da_masked.hvplot(
            clim=clim_value,
            title=f"{var} Ceilonet CHM15k backscatter (last {hours} hours)",
        )

    return pn.Column(
        "# Ceilonet CHM15k backscatter – last hours",
        "Select which variable to visualise from the 5-minute Ceilonet dataset.",
        var_select,
        clim,
        var_plot,
    )


if __name__ == "__main__":
    app = make_app(hours=12)
    pn.serve(app, show=True)
