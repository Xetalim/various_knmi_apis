import datetime

import numpy as np
import panel as pn
import xarray as xr
import hvplot.xarray  # noqa: F401 ensures hvplot is registered

from example_ceilonet_panel import load_ceilonet_last_n_hours
from example_cesar_panel import load_cesar_last_n_days


def make_ceilonet_panel(hours: int = 6) -> pn.panel:
    """Ceilonet view without custom clim widgets.

    Reuses ``load_ceilonet_last_n_hours`` to get the dataset and then
    provides a simple variable selector and hvplot, without the extra
    colour-limit RangeSlider or masking logic.
    """

    ds = load_ceilonet_last_n_hours(hours=hours)
    data_vars = list(ds.data_vars)
    if not data_vars:
        raise RuntimeError("Ceilonet dataset has no data variables to plot")

    numeric_vars = [v for v in data_vars if np.issubdtype(ds[v].dtype, np.number)]
    if not numeric_vars:
        raise RuntimeError("No numeric Ceilonet variables available for plotting")

    var_select = pn.widgets.Select(
        name="Ceilonet variable",
        options=numeric_vars,
        value=numeric_vars[0],
        width=250,
    )

    @pn.depends(var_select)
    def var_plot(var):  # type: ignore[no-redef]
        da = ds[var]

        # Many Ceilonet products are time-altitude cross-sections.
        if "time" in da.dims and ("altitude" in da.dims or "z" in da.dims):
            y_dim = "altitude" if "altitude" in da.dims else "z"
            return da.hvplot(
                x="time",
                y=y_dim,
                cnorm="eq_hist",
                title=f"{var} Ceilonet CHM15k backscatter (last {hours} hours)",
            )
        if "time" in da.dims:
            return da.hvplot(
                x="time",
                title=f"{var} Ceilonet CHM15k backscatter (last {hours} hours)",
            )
        return da.hvplot(
            title=f"{var} Ceilonet CHM15k backscatter (last {hours} hours)",
        )

    return pn.Row(
        # "# Ceilonet CHM15k backscatter",
        # f"Last {hours} hours",
        var_select,
        var_plot,
        height=400,
    )


def make_cesar_panel(days: int = 7) -> pn.panel:
    """CESAR Cabauw tower view, reusing the existing loader."""

    ds = load_cesar_last_n_days(days=days)
    data_vars = list(ds.data_vars)
    if not data_vars:
        raise RuntimeError("CESAR dataset has no data variables to plot")

    filtered_data_vars = []
    for var in data_vars:
        da = ds[var]
        if not np.issubdtype(da.dtype, np.number):
            print(f"Skipping non-numeric variable '{var}' of dtype {da.dtype}")
            continue
        if da.ndim != 2 or "time" not in da.dims or "z" not in da.dims:
            print(f"Skipping variable '{var}' with unsupported dimensions {da.dims}")
            continue
        filtered_data_vars.append(var)

    # Build a mapping from human-readable label -> variable name so the
    # selector shows the long_name while the underlying value is the
    # original variable key.
    options = {}
    for var in filtered_data_vars:
        da = ds[var]
        label = da.attrs.get("long_name", var)
        options[label] = var

    # Fall back to plain variable names if no numeric/time-height variables.
    if not options:
        options = {var: var for var in data_vars}

    first_value = next(iter(options.values())) if options else None
    var_select = pn.widgets.Select(
        name="CESAR variable",
        options=options,
        value=first_value,
        width=250,
    )

    @pn.depends(var_select)
    def var_plot(var):  # type: ignore[no-redef]
        da = ds[var]
        if "long_name" in da.attrs:
            title = f"{da.long_name} at Cabauw"
        else:
            title = f"{var} at Cabauw"
        if var == "TA":
            # Convert from Kelvin to Celsius for temperature
            da = da - 273.15
        if "time" in da.dims and "z" in da.dims:
            return da.hvplot(
                x="time",
                y="z",
                title=title,
                cmap="viridis",
            )
        return da.hvplot(
            title=title,
            cmap="viridis",
        )

    return pn.Row(
        # "# CESAR Cabauw tower",
        # f"Last {days} days",
        var_select,
        var_plot,
        height=400,
    )


def make_app(hours: int = 6, days: int = 7) -> pn.panel:
    """Combined Panel app with Ceilonet and CESAR views.

    The Ceilonet view omits the custom clim RangeSlider. Both plots share
    the same time axis (where possible) and are at least 400px high,
    stacked vertically.
    """

    pn.extension("bokeh")

    # Load datasets once so we can compute a shared time range.
    # ds_ceilo = load_ceilonet_last_n_hours(hours=hours)
    ds_cesar = load_cesar_last_n_days(days=days)

    # def _time_bounds(ds: xr.Dataset):
    #     if "time" not in ds:
    #         return None
    #     t = ds["time"].values
    #     if t.size == 0:
    #         return None
    #     return (t.min(), t.max())

    # b1 = _time_bounds(ds_ceilo)
    # b2 = _time_bounds(ds_cesar)
    # xlim = None
    # if b1 and b2:
    #     tmin = max(b1[0], b2[0])
    #     tmax = min(b1[1], b2[1])
    #     if tmin < tmax:
    #         xlim = (tmin, tmax)
    xlim = None

    # # --- Ceilonet controls and plot ---
    # ceilo_vars = [
    #     v for v in ds_ceilo.data_vars if np.issubdtype(ds_ceilo[v].dtype, np.number)
    # ]
    # if not ceilo_vars:
    #     raise RuntimeError("No numeric Ceilonet variables available for plotting")

    # ceilo_select = pn.widgets.Select(
    #     name="Ceilonet variable",
    #     options=ceilo_vars,
    #     value=ceilo_vars[0],
    #     width=250,
    # )

    # @pn.depends(ceilo_select)
    # def ceilo_plot(var):  # type: ignore[no-redef]
    #     da = ds_ceilo[var]

    #     hv_kwargs = dict(height=400)
    #     if xlim is not None:
    #         hv_kwargs["xlim"] = xlim

    #     if "time" in da.dims and ("altitude" in da.dims or "z" in da.dims):
    #         y_dim = "altitude" if "altitude" in da.dims else "z"
    #         return da.hvplot(
    #             x="time",
    #             y=y_dim,
    #             cnorm="eq_hist",
    #             title=f"{var} Ceilonet CHM15k backscatter (last {hours} hours)",
    #             **hv_kwargs,
    #         )
    #     if "time" in da.dims:
    #         return da.hvplot(
    #             x="time",
    #             title=f"{var} Ceilonet CHM15k backscatter (last {hours} hours)",
    #             **hv_kwargs,
    #         )
    #     return da.hvplot(
    #         title=f"{var} Ceilonet CHM15k backscatter (last {hours} hours)",
    #         **hv_kwargs,
    #     )

    # ceilonet_panel = pn.Row(
    #     # "# Ceilonet CHM15k backscatter",
    #     # f"Last {hours} hours",
    #     ceilo_select,
    #     ceilo_plot,
    # )

    # --- CESAR controls and plot (long_name in selector) ---
    data_vars = list(ds_cesar.data_vars)
    if not data_vars:
        raise RuntimeError("CESAR dataset has no data variables to plot")

    filtered_data_vars = []
    for var in data_vars:
        da = ds_cesar[var]
        if not np.issubdtype(da.dtype, np.number):
            continue
        if da.ndim != 2 or "time" not in da.dims or "z" not in da.dims:
            continue
        filtered_data_vars.append(var)

    options = {}
    for var in filtered_data_vars:
        da = ds_cesar[var]
        label = da.attrs.get("long_name", var)
        options[label] = var

    if not options:
        options = {var: var for var in data_vars}

    first_value = next(iter(options.values())) if options else None
    cesar_select = pn.widgets.Select(
        name="CESAR variable",
        options=options,
        value=first_value,
        width=250,
    )

    @pn.depends(cesar_select)
    def cesar_image_plot(var):  # type: ignore[no-redef]
        da = ds_cesar[var]
        if "long_name" in da.attrs:
            title = f"{da.long_name} at Cabauw"
        else:
            title = f"{var} at Cabauw"

        if var == "TA":
            da = da - 273.15

        hv_kwargs = dict(responsive=True)
        if xlim is not None:
            hv_kwargs["xlim"] = xlim

        if "time" in da.dims and "z" in da.dims:
            return da.hvplot(
                x="time",
                y="z",
                title=title,
                cmap="viridis",
                **hv_kwargs,
            )
        return da.hvplot(
            title=title,
            cmap="viridis",
            **hv_kwargs,
        )

    @pn.depends(cesar_select)
    def cesar_line_plot(var):  # type: ignore[no-redef]
        """Time series view: one line per height (z) for the selected variable."""

        da = ds_cesar[var]
        if "long_name" in da.attrs:
            title = f"{da.long_name} at Cabauw"
        else:
            title = f"{var} at Cabauw"
        if var == "TA":
            da = da - 273.15

        hv_kwargs = dict(height=400)
        if xlim is not None and "time" in da.dims:
            hv_kwargs["xlim"] = xlim

        if "time" in da.dims and "z" in da.dims:
            return da.hvplot(
                x="time",
                by="z",  # one line per height
                title=title,
                **hv_kwargs,
            )
        return da.hvplot(
            title=title,
            **hv_kwargs,
        )

    cesar_panel = pn.Column(
        # "# CESAR Cabauw tower",
        # f"Last {days} days",
        cesar_select,
        cesar_line_plot,
    )

    # Show the two panels one below the other with shared time axis.
    return pn.Column(
        # ceilonet_panel,
        cesar_panel,
    )


if __name__ == "__main__":
    app = make_app(hours=12, days=30)
    pn.serve(app, show=True, port=5007)
