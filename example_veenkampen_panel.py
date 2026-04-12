import datetime
import json
import os
import sqlite3
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import hvplot.pandas  # noqa: F401 ensures hvplot is registered
import panel as pn


HOST = "https://maq-observations.nl"
SITES_ENDPOINT = "/wp-json/maq/v1/sites"
STATIONS_ENDPOINT = "/wp-json/maq/v1/sites/{site_id}/stations"
STREAMS_ENDPOINT = "/wp-json/maq/v1/sites/{site_id}/stations/{station_id}/streams"
MEASURES_ENDPOINT = "/wp-json/maq/v1/streams/{stream_id}/measures"

DB_PATH = os.path.join("data", "veenkampen.sqlite")
LOCAL_RC = ".wurapirc"
HOME_RC = os.path.expanduser("~/.wurapirc")


def _read_api_key_from_file(path: str) -> Optional[str]:
    """Try to read an API key from a simple rc-style file.

    Accepted formats (first non-comment line wins):
    - ``API_KEY=...`` or ``apikey=...``
    - A single line containing just the key
    """

    if not os.path.exists(path):
        return None

    with open(path, "r", encoding="utf-8") as f:
        content = f.read().strip()

    if not content:
        return None

    # First try key=value style
    for line in content.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            key = line.split("=", 1)[1].strip().strip("'\"")
            if key:
                return key

    # Fallback: first non-comment line is the key
    for line in content.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        return line

    return None


def load_api_key() -> str:
    """Load the WUR API key from .wurapirc (local or in $HOME).

    This looks for a file named ``.wurapirc`` in the current working
    directory first, then in the user's home directory. The file may
    either contain a line like ``API_KEY=...`` or simply the key on its
    own line.
    """

    key = _read_api_key_from_file(LOCAL_RC)
    if key is None:
        key = _read_api_key_from_file(HOME_RC)

    if not key:
        raise RuntimeError(
            f"Could not find API key in {LOCAL_RC} or {HOME_RC}. "
            "Please store your key there as either 'API_KEY=...' or a single line containing only the key."
        )

    return key


def make_session(api_key: str) -> requests.Session:
    """Create a ``requests.Session`` with the correct headers configured."""

    session = requests.Session()
    session.headers.update(
        {
            "Accept": "application/json",
            "Authorization": f"ApiKey {api_key}",
            "Content-Type": "text/csv",
        }
    )
    return session


def find_veenkampen_site_id(session: requests.Session) -> int:
    """Find the site id for Veenkampen, falling back to 1.

    Uses a simple substring search on the site name.
    """

    resp = session.get(HOST + SITES_ENDPOINT, timeout=30)
    resp.raise_for_status()
    sites = resp.json()
    if isinstance(sites, dict):
        sites = sites.get("sites")
    for site in sites or []:
        name = str(site.get("name") or "")
        if "Veen" in name:
            return int(site.get("id") or site.get("siteId"))
    # Documentation example uses site 1 for Veenkampen
    return 1


def get_first_station_id(session: requests.Session, site_id: int) -> int:
    """Return the first station id for a given site, falling back to 1."""

    url = HOST + STATIONS_ENDPOINT.format(site_id=site_id)
    resp = session.get(url, timeout=30)
    resp.raise_for_status()
    stations = resp.json()

    if isinstance(stations, dict):
        stations = stations.get("sites")

    if stations:
        first = stations[0]
        return int(first.get("id") or first.get("stationId") or 1)

    return 1


def get_streams(session: requests.Session, site_id: int, station_id: int) -> List[Dict]:
    """Retrieve the list of streams for a site/station."""

    url = HOST + STREAMS_ENDPOINT.format(site_id=site_id, station_id=station_id)
    resp = session.get(url, timeout=30)
    resp.raise_for_status()
    streams = resp.json()

    if isinstance(streams, dict):
        streams = streams.get("streams") or []
    return streams or []


def ensure_db_dir(path: str = DB_PATH) -> None:
    """Ensure the directory for the SQLite database exists."""

    directory = os.path.dirname(os.path.abspath(path))
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)


def fetch_measures_to_sqlite(
    session: requests.Session,
    stream_id: int,
    start_date: datetime.date,
    end_date: datetime.date,
    db_path: str = DB_PATH,
) -> pd.DataFrame:
    """Fetch measures for a stream and store them in a local SQLite database.

    The data is stored in a table named ``stream_<stream_id>``.
    """

    params = {
        "from": start_date.strftime("%Y-%m-%d"),
        "to": end_date.strftime("%Y-%m-%d"),
    }

    url = HOST + MEASURES_ENDPOINT.format(stream_id=stream_id)
    resp = session.get(url, params=params, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    if not data:
        return pd.DataFrame()

    # Many APIs wrap the actual list of measures in a top-level key
    # such as "measures", "data" or "results".
    if isinstance(data, dict):
        for key in ("measures", "data", "results"):
            if key in data and isinstance(data[key], list):
                data = data[key]
                break

    df = pd.DataFrame(data)
    if df.empty:
        return df

    # Try to identify a time column
    time_col_candidates = [
        c
        for c in df.columns
        if c.lower() in {"time", "timestamp", "datetime", "date", "datetime_utc"}
    ]

    time_col: Optional[str] = time_col_candidates[0] if time_col_candidates else None
    if time_col is not None:
        df[time_col] = pd.to_datetime(df[time_col])
        df = df.sort_values(time_col)

    # Ensure all columns are SQLite-friendly: convert dict/list objects to JSON strings
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].map(
                lambda v: json.dumps(v) if isinstance(v, (dict, list)) else v
            )

    ensure_db_dir(db_path)
    with sqlite3.connect(db_path) as conn:
        table_name = f"stream_{stream_id}"
        df.to_sql(table_name, conn, if_exists="replace", index=False)

    return df


def get_time_and_value_columns(df: pd.DataFrame) -> Tuple[Optional[str], List[str]]:
    """Heuristically determine time and numeric value columns for plotting."""

    time_col = None
    for c in df.columns:
        if c.lower() in {"time", "timestamp", "datetime", "date", "datetime_utc"}:
            time_col = c
            break

    if time_col is None:
        # Try to infer by datetime-convertible values
        for c in df.columns:
            if df[c].dtype == object:
                try:
                    pd.to_datetime(df[c])
                    time_col = c
                    break
                except Exception:
                    continue

    value_cols: List[str] = []
    for c in df.columns:
        if c == time_col:
            continue
        if np.issubdtype(df[c].dtype, np.number):
            value_cols.append(c)

    return time_col, value_cols


def make_app(days: int = 7):
    """Create a Panel app to view WUR Veenkampen data via hvplot.

    - Reads the API key from .wurapirc
    - Discovers the Veenkampen site and its first station
    - Lets you choose a stream and date range
    - Fetches data into a local SQLite database and plots it
    """

    pn.extension("bokeh")

    api_key = load_api_key()
    session = make_session(api_key)

    # Discover site / station / streams once on startup
    try:
        site_id = find_veenkampen_site_id(session)
        station_id = get_first_station_id(session, site_id)
        streams = get_streams(session, site_id, station_id)
    except Exception as exc:  # pragma: no cover - UI feedback
        return pn.Column(
            "# Veenkampen WUR data viewer",
            pn.pane.Markdown(
                f"**Error while initialising streams from API:** {exc}\n\n"
                "Please check your internet connection and API key in .wurapirc."
            ),
        )

    if not streams:
        return pn.Column(
            "# Veenkampen WUR data viewer",
            pn.pane.Markdown(
                "No streams were returned for the Veenkampen site/station.\n\n"
                "Check that your API key is valid and that the site/station ids are correct."
            ),
        )

    # Map readable labels to ids
    label_to_id: Dict[str, int] = {}
    for stream in streams:
        sid = int(stream.get("id") or stream.get("streamId"))
        name = str(stream.get("name") or stream.get("streamName") or sid)
        unit = str(stream.get("unit") or stream.get("unitName") or "")
        label = f"{sid}: {name} ({unit})" if unit else f"{sid}: {name}"
        label_to_id[label] = sid

    labels = sorted(label_to_id.keys())

    stream_select = pn.widgets.Select(
        name="Stream",
        options=labels,
        value=labels[0],
        width=350,
    )

    today = datetime.date.today()
    default_start = today - datetime.timedelta(days=days)

    # Panel DateRangeSlider expects datetimes
    start_dt = datetime.datetime.combine(default_start, datetime.time())
    end_dt = datetime.datetime.combine(today, datetime.time())

    date_range = pn.widgets.DateRangeSlider(
        name="Date range",
        start=start_dt - datetime.timedelta(days=365),
        end=end_dt,
        value=(start_dt, end_dt),
        width=500,
    )

    status_pane = pn.pane.Markdown("", height=40)

    @pn.depends(stream_select, date_range)
    def plot_view(selected_label, selected_range):  # type: ignore[override]
        # selected_range is a (start_dt, end_dt) tuple of datetimes
        start_dt_sel, end_dt_sel = selected_range
        start_date = start_dt_sel.date()
        end_date = end_dt_sel.date()

        stream_id = label_to_id[selected_label]

        try:
            status_pane.object = (
                f"Fetching data for stream **{stream_id}** from "
                f"{start_date.isoformat()} to {end_date.isoformat()}..."
            )
            df = fetch_measures_to_sqlite(session, stream_id, start_date, end_date)
        except Exception as exc:  # pragma: no cover - UI feedback
            status_pane.object = f"Error while fetching data: {exc}"
            return pn.pane.Markdown(
                f"**Failed to fetch data for stream {stream_id}.**\n\nError: {exc}"
            )

        if df.empty:
            status_pane.object = (
                f"No data for stream {stream_id} between "
                f"{start_date.isoformat()} and {end_date.isoformat()}."
            )
            return pn.pane.Markdown(
                f"No data returned for stream **{stream_id}** in the selected period."
            )

        time_col, value_cols = get_time_and_value_columns(df)
        if time_col is None:
            status_pane.object = "Loaded data, but could not identify a time column."
            return df.hvplot.table()

        if not value_cols:
            # Plot everything except the time column
            value_cols = [c for c in df.columns if c != time_col]

        status_pane.object = (
            f"Loaded {len(df)} records for stream {stream_id} "
            f"from {start_date.isoformat()} to {end_date.isoformat()}."
        )

        return df.hvplot(
            x=time_col,
            y=value_cols,
            title=(
                f"Stream {stream_id} at Veenkampen: "
                f"{start_date.isoformat()} – {end_date.isoformat()}"
            ),
            responsive=True,
            min_height=400,
        )

    return pn.Column(
        "# Veenkampen WUR data viewer",
        "Select a stream and date range to fetch and plot data. "
        "Data is cached into a local SQLite database (data/veenkampen.sqlite).",
        stream_select,
        date_range,
        status_pane,
        plot_view,
    )


if __name__ == "__main__":
    app = make_app(days=7)
    pn.serve(app, show=True)
