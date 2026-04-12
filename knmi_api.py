"""Utilities for interacting with the KNMI Open Data API.

This module provides a small wrapper around the KNMI Open Data API and a
set of convenience functions for listing and downloading various radar
and meteorological products.

The API access token is read from a file named ``.knmiapirc`` in the
current working directory. The file is expected to contain a single line
with the API token; leading and trailing whitespace is ignored.
"""

import logging
import sys
import os
import time
import datetime
import tarfile
from dataclasses import dataclass

import requests
from ratelimit import limits, sleep_and_retry


def _load_api_key_from_file(filename: str = ".knmiapirc") -> str:
    """Load the KNMI API key from a local configuration file.

    Parameters
    ----------
    filename:
        Name of the file in the current working directory containing the
        API token. By default ``.knmiapirc``.

    Returns
    -------
    str
        The API token read from the file.

    Raises
    ------
    FileNotFoundError
        If the configuration file does not exist.
    ValueError
        If the configuration file is empty.
    """

    path = os.path.join(os.getcwd(), filename)
    try:
        with open(path, "r", encoding="utf-8") as handle:
            content = handle.read().strip()
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"KNMI API key file '{filename}' not found in current working directory "
            f"({os.getcwd()})."
        ) from exc

    if not content:
        raise ValueError(
            f"KNMI API key file '{filename}' is empty; it must contain the API token on a single line."
        )

    return content


file_handler = logging.FileHandler(filename="downloadLog.log", mode="a")
file_handler.setLevel(logging.INFO)
stdout_handler = logging.StreamHandler(stream=sys.stdout)
stdout_handler.setLevel(logging.ERROR)
handlers = [file_handler, stdout_handler]

logging.basicConfig(
    format="%(asctime)s,%(msecs)d %(name)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    handlers=handlers,
)
logger = logging.getLogger(__name__)
logger.setLevel(os.environ.get("LOG_LEVEL", logging.INFO))
print(f"Starting logging at {os.getcwd()}/downloadLog.log")

# Resolve the API key at import time so all functions can use it.
API_KEY = _load_api_key_from_file()

KNMI10MIN = "Actuele10mindataKNMIstations", "2"


@dataclass(frozen=True)
class DatasetConfig:
    """Configuration for a KNMI Open Data dataset.

    Parameters
    ----------
    name:
        Dataset name as used in the KNMI catalogue/API.
    version:
        Version string of the dataset.
    """

    name: str
    version: str


class OpenDataAPI:
    """Simple wrapper around the KNMI Open Data REST API."""

    def __init__(self, api_token: str):
        self.base_url = "https://api.dataplatform.knmi.nl/open-data/v1"
        self.headers = {"Authorization": api_token}

    @sleep_and_retry
    @limits(calls=1, period=5)
    def __get_data(self, url, params=None):
        """Perform a rate-limited GET request and return the JSON body."""
        return requests.get(url, headers=self.headers, params=params).json()

    def list_files(self, dataset_name: str, dataset_version: str, params: dict):
        """List files for a dataset version.

        Parameters
        ----------
        dataset_name:
            Name of the dataset in the KNMI catalogue.
        dataset_version:
            Version identifier for the dataset.
        params:
            Additional query parameters (e.g. filtering, sorting).
        """
        return self.__get_data(
            f"{self.base_url}/datasets/{dataset_name}/versions/{dataset_version}/files",
            params=params,
        )

    def get_file_url(self, dataset_name: str, dataset_version: str, file_name: str):
        """Return a temporary download URL for a dataset file."""
        return self.__get_data(
            f"{self.base_url}/datasets/{dataset_name}/versions/{dataset_version}/files/{file_name}/url"
        )


@sleep_and_retry
@limits(calls=1, period=5)
def download_file_from_temporary_download_url(
    download_url, filename, path="data/radar_h5/"
):
    """Download a file from a temporary KNMI URL.

    Parameters
    ----------
    download_url:
        Temporary download URL as returned by the KNMI API.
    filename:
        Target filename on disk (without directory path).
    path:
        Directory in which the file will be stored. The directory is
        created if it does not yet exist.
    """

    try:
        os.makedirs(path, exist_ok=True)
        with requests.get(download_url, stream=True) as r:
            r.raise_for_status()
            with open(f"{path}" + filename, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
    except Exception:
        logger.exception("Unable to download file using download URL")
        sys.exit(1)

    logger.info(f"Successfully downloaded dataset file to {filename}")


def get_list(dataset_or_name, dataset_version=None, begin=None, sorting="desc"):
    """Return a list of available files for a dataset.

    Parameters
    ----------
    dataset_or_name:
        Either a :class:`DatasetConfig` instance or the dataset name as
        a string.
    dataset_version:
        Dataset version string when ``dataset_or_name`` is a plain
        string. Ignored when a :class:`DatasetConfig` is provided.
    begin:
        Optional :class:`datetime.datetime` lower bound for the
        ``created`` timestamp.
    sorting:
        Sort order, passed through to the KNMI API (default ``"desc"``).
    """

    if isinstance(dataset_or_name, DatasetConfig):
        dataset_name = dataset_or_name.name
        dataset_version = dataset_or_name.version
    else:
        dataset_name = dataset_or_name
        if dataset_version is None:
            raise ValueError(
                "dataset_version must be provided when dataset_or_name is a string"
            )

    api_key = API_KEY
    api = OpenDataAPI(api_token=api_key)

    # sort the files in descending order and only retrieve the first file
    params = {"maxKeys": 300, "orderBy": "created"}
    if begin:
        params["begin"] = begin.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    if sorting:
        params["sorting"] = sorting
    response = api.list_files(dataset_name, dataset_version, params)
    return response


def download_latest(dataset_name, dataset_version):
    """Download the latest file for the given dataset/version if needed.

    If the latest file is already present in ``data/radar_h5/`` the
    filename is returned without downloading it again.
    """
    api_key = API_KEY
    logger.info(f"Fetching latest file of {dataset_name} version {dataset_version}")

    api = OpenDataAPI(api_token=api_key)

    # sort the files in descending order and only retrieve the first file
    params = {"maxKeys": 1, "orderBy": "created", "sorting": "desc"}
    response = api.list_files(dataset_name, dataset_version, params)
    # print(response)
    if "error" in response:
        logger.error(f"Unable to retrieve list of files: {response['error']}")
        sys.exit(1)

    latest_file = response["files"][0].get("filename")
    logger.info(f"Latest file is: {latest_file}")
    if latest_file in os.listdir("data/radar_h5/"):
        logger.info(f"File {latest_file} already downloaded!")
        return latest_file
    else:
        # fetch the download url and download the file
        response = api.get_file_url(dataset_name, dataset_version, latest_file)
        download_file_from_temporary_download_url(
            response["temporaryDownloadUrl"], latest_file
        )
        return latest_file


def download_specific_file(
    filename, dataset_name="radar_forecast", dataset_version="1.0"
):
    """Download a specific file from a KNMI dataset.

    The target directory is chosen based on the file extension. If the
    file already exists, it is not downloaded again.
    """
    if ".h5" in filename:
        ext = "h5"
    elif ".nc" in filename:
        ext = "nc"
    elif ".tar" in filename:
        ext = "tar"
    elif ".gif" in filename:
        ext = "gif"
    elif ".txt" in filename:
        ext = "txt"
    else:
        raise NotImplementedError(f"Unsupported file type: {filename}")
    os.makedirs(f"data/radar_h5", exist_ok=True)
    os.makedirs(f"data/radar_nc", exist_ok=True)
    os.makedirs(f"data/radar_{ext}", exist_ok=True)
    if filename in os.listdir(f"data/radar_{ext}"):
        logger.info(f"File {filename} already downloaded!")
        return filename
    else:
        api_key = API_KEY
        api = OpenDataAPI(api_token=api_key)
        response = api.get_file_url(dataset_name, dataset_version, filename)
        if "error" in response:
            logger.error(f"Unable to retrieve file: {response['error']}")
            raise FileNotFoundError(f"Unable to retrieve file: {response['error']}")
        if "message" in response.keys():
            if response["message"] == "Not Found":
                logger.error(f"Unable to retrieve file {filename}: {response}")
                raise FileNotFoundError(
                    f"Unable to retrieve file {filename}: {response}"
                )
                # logger.error(f"Unable to retrieve file: {response['error']}")
                sys.exit(1)

        download_file_from_temporary_download_url(
            response["temporaryDownloadUrl"], filename, path=f"data/radar_{ext}/"
        )
        return filename


# Commonly used dataset definitions
RADAR_FORECAST = DatasetConfig("radar_forecast", "1.0")
RADAR_VOLUME_DEN_HELDER = DatasetConfig("radar_volume_denhelder", "2.0")
RADAR_3D_COMPOSITE = DatasetConfig("3d-radar-composite", "1.0")
MSG_CPP_PRODUCTS = DatasetConfig("msg_cpp_products", "1.0")
ACCUM_5MIN = DatasetConfig("nl_rdr_data_rtcor_5m", "1.0")
WEATHER_MAPS = DatasetConfig("weather_maps", "1.0")
DAILY_IN_SITU = DatasetConfig("daily-in-situ-meteorological-observations", "1.0")
SHORT_TERM_FORECAST = DatasetConfig("short_term_weather_forecast", "1.0")
CESAR_TOWER_METEO_LA1_T10 = DatasetConfig("cesar_tower_meteo_la1_t10", "v1.3")
CEILONET_CHM15K_BACKSCT_LA1_T05 = DatasetConfig(
    "ceilonet_chm15k_backsct_la1_t05", "v2.0"
)


def get_specific(filename: str, dataset: DatasetConfig) -> str:
    """Download a specific file for the given dataset configuration.

    This is a generic wrapper around :func:`download_specific_file` that
    takes a :class:`DatasetConfig` instead of separate name/version
    arguments.
    """

    return download_specific_file(filename, dataset.name, dataset.version)


def get_latest(dataset: DatasetConfig) -> str:
    """Download the latest file for the given dataset configuration.

    This wraps :func:`download_latest` and uses the dataset name and
    version from the provided :class:`DatasetConfig`.
    """

    return download_latest(dataset.name, dataset.version)


def get_2d_radar(filename):
    """Download a 2D radar forecast file and return its filename."""
    return get_specific(filename, RADAR_FORECAST)


def get_3d_radar(filename):
    """Download a 3D radar volume (Den Helder) file and return its filename."""
    return get_specific(filename, RADAR_VOLUME_DEN_HELDER)


def get_3d_radar_composite(filename):
    """Download a 3D radar composite file and return its filename."""
    return get_specific(filename, RADAR_3D_COMPOSITE)


def get_cpp(filename):
    """Download a MSG CPP product file and return its filename."""
    return get_specific(filename, MSG_CPP_PRODUCTS)


def get_accum(filename):
    """Download a 5-minute accumulated precipitation radar product."""
    return get_specific(filename, ACCUM_5MIN)


def get_cesar_tower_meteo_period(
    start_date,
    end_date,
    target_dir="data/cesar_tower_meteo_la1_t10",
    dataset=CESAR_TOWER_METEO_LA1_T10,
):
    """Ensure CESAR tower meteo data are available for a date range.

    For each day in ``[start_date, end_date]`` this function ensures the
    corresponding daily NetCDF file is available inside a per-day
    compressed tar archive named
    ``cesar_tower_meteo_la1_t10_YYYYMMDD.tar.gz`` in ``target_dir``.

    Missing days are downloaded from the KNMI Open Data API. Files for
    *today* and *yesterday* are always re-downloaded to ensure the most
    recent data. Returns a list of virtual file paths of the form
    ``tar://<filename>.nc::/absolute/path/to/cesar_tower_meteo_la1_t10_YYYYMMDD.tar.gz``
    ordered by date.
    """

    # Normalise date inputs (accept datetime.date or datetime.datetime).
    if isinstance(start_date, datetime.datetime):
        start = start_date.date()
    else:
        start = start_date

    if isinstance(end_date, datetime.datetime):
        end = end_date.date()
    else:
        end = end_date

    if end < start:
        raise ValueError("end_date must be on or after start_date")

    os.makedirs(target_dir, exist_ok=True)

    # Discover existing CESAR tar archives and the files they contain so we
    # can avoid re-downloading data and gradually migrate any loose NetCDF
    # files into per-day compressed archives.
    files_in_tar = {}
    for entry in os.listdir(target_dir):
        if not entry.endswith(".tar.gz"):
            continue
        tar_path = os.path.join(target_dir, entry)
        try:
            with tarfile.open(tar_path, "r:gz") as tar:
                for member in tar.getmembers():
                    if member.isfile() and member.name.endswith(".nc"):
                        files_in_tar[member.name] = tar_path
        except tarfile.TarError:
            logger.error("Unable to inspect CESAR tar archive %s", tar_path)

    # Use the listing API to find available remote files from the start
    # date onwards, then filter by date range and filename pattern.
    begin_dt = datetime.datetime.combine(start, datetime.time.min)
    listing = get_list(dataset, begin=begin_dt)
    files_meta = listing.get("files", [])

    selected = []  # (date, filename)
    for meta in files_meta:
        fname = meta.get("filename", "")
        try:
            datestr = fname.rsplit("_", 1)[-1].split(".")[0]
            file_date = datetime.datetime.strptime(datestr, "%Y%m%d").date()
        except (IndexError, ValueError):
            continue

        if start <= file_date <= end:
            selected.append((file_date, fname))

    selected.sort(key=lambda x: x[0])

    api = OpenDataAPI(api_token=API_KEY)
    paths = []
    base_path = target_dir if target_dir.endswith(os.sep) else target_dir + os.sep

    today = datetime.date.today()
    yesterday = today - datetime.timedelta(days=1)

    def ensure_in_tar(fname, file_date):
        """Ensure a given CESAR daily file is present in a per-day tar.

        Returns the absolute path to the tar archive containing ``fname`` or
        ``None`` if the file could not be retrieved.
        """

        tar_name = f"cesar_tower_meteo_la1_t10_{file_date.strftime('%Y%m%d')}.tar.gz"
        tar_path = os.path.join(target_dir, tar_name)
        local_path = os.path.join(target_dir, fname)

        must_refresh = file_date in (today, yesterday)

        # If we already know this file is present in a tar archive and it is
        # not a "fresh" day (today or yesterday), we can simply reuse the
        # existing tar without re-downloading or touching the archive.
        if not must_refresh and fname in files_in_tar:
            existing_tar = files_in_tar[fname]
            if os.path.exists(existing_tar):
                return os.path.abspath(existing_tar)

        # For today and yesterday, drop any existing archive so we
        # re-download and repack the latest data.
        if must_refresh and os.path.exists(tar_path):
            try:
                os.remove(tar_path)
            except OSError:
                logger.warning("Unable to remove stale CESAR tar %s", tar_path)

        if must_refresh or not os.path.exists(local_path):
            response = api.get_file_url(dataset.name, dataset.version, fname)
            if "error" in response:
                logger.error(
                    "Unable to retrieve CESAR tower file %s: %s",
                    fname,
                    response["error"],
                )
                return None
            download_file_from_temporary_download_url(
                response["temporaryDownloadUrl"], fname, path=base_path
            )

        # At this point we have a local NetCDF file; create or update the
        # per-day compressed tar archive and then remove the loose file to
        # save disk space. For compressed tars we recreate the archive when
        # adding new members.
        try:
            if not os.path.exists(tar_path):
                with tarfile.open(tar_path, "w:gz") as tar:
                    tar.add(local_path, arcname=fname)
            else:
                tmp_tar_path = tar_path + ".tmp"
                with tarfile.open(tar_path, "r:gz") as src, tarfile.open(
                    tmp_tar_path, "w:gz"
                ) as dst:
                    for member in src.getmembers():
                        fileobj = src.extractfile(member) if member.isfile() else None
                        dst.addfile(member, fileobj)
                    dst.add(local_path, arcname=fname)
                os.replace(tmp_tar_path, tar_path)
        except tarfile.TarError:
            logger.exception("Unable to add CESAR file %s to tar %s", fname, tar_path)
            return None

        try:
            os.remove(local_path)
        except OSError:
            logger.warning("Unable to remove temporary CESAR file %s", local_path)

        files_in_tar[fname] = tar_path
        return os.path.abspath(tar_path)

    for file_date, fname in selected:
        tar_path = ensure_in_tar(fname, file_date)
        if tar_path is None:
            continue

        vfs_path = f"tar://{fname}::{tar_path}"
        paths.append(vfs_path)

    return paths


def get_ceilonet_backsct_period(
    start_time,
    end_time,
    target_dir="data/ceilonet_chm15k_backsct_la1_t05",
    dataset=CEILONET_CHM15K_BACKSCT_LA1_T05,
    station_id: str = "06260",
):
    """Ensure Ceilonet CHM15k backscatter data are available for a period.

    This function constructs the expected 5-minute NetCDF filenames for
    the Ceilonet CHM15k backscatter dataset in the interval
    ``[start_time, end_time]`` and downloads any missing files
    directly, without using the listing endpoint. Local files are
    expected to have names like
    ``L2_0-20000-0-<station_id>_AYYYYMMDDHHMM.nc`` in ``target_dir``.

    Returns a list of local file paths, ordered by their timestamp.
    """

    # Normalise to datetimes.
    if isinstance(start_time, datetime.date) and not isinstance(
        start_time, datetime.datetime
    ):
        start_dt = datetime.datetime.combine(start_time, datetime.time.min)
    else:
        start_dt = start_time

    if isinstance(end_time, datetime.date) and not isinstance(
        end_time, datetime.datetime
    ):
        end_dt = datetime.datetime.combine(end_time, datetime.time.max)
    else:
        end_dt = end_time

    if end_dt < start_dt:
        raise ValueError("end_time must be on or after start_time")

    os.makedirs(target_dir, exist_ok=True)

    # Discover existing Ceilonet tar archives and the files they contain so we
    # can avoid re-downloading data and gradually migrate any loose NetCDF
    # files into per-day compressed archives.
    files_in_tar = {}
    for entry in os.listdir(target_dir):
        if not entry.endswith(".tar.gz"):
            continue
        tar_path = os.path.join(target_dir, entry)
        try:
            with tarfile.open(tar_path, "r:gz") as tar:
                for member in tar.getmembers():
                    if member.isfile() and member.name.endswith(".nc"):
                        files_in_tar[member.name] = tar_path
        except tarfile.TarError:
            logger.error("Unable to inspect Ceilonet tar archive %s", tar_path)

    # Any loose NetCDFs found in the target directory can be packed into tars
    # on demand when their timestamps are requested.

    # Align start and end to the 5-minute grid used by the product.
    start_aligned = start_dt.replace(second=0, microsecond=0)
    end_aligned = end_dt.replace(second=0, microsecond=0)

    start_mod = start_aligned.minute % 5
    if start_mod != 0:
        start_aligned += datetime.timedelta(minutes=(5 - start_mod))

    end_mod = end_aligned.minute % 5
    if end_mod != 0:
        end_aligned -= datetime.timedelta(minutes=end_mod)

    if end_aligned < start_aligned:
        return []

    api = OpenDataAPI(api_token=API_KEY)
    paths = []

    def ensure_in_tar(fname, file_datetime):
        """Ensure a given Ceilonet file is present in a per-day tar archive.

        Returns the absolute path to the tar archive containing ``fname`` or
        ``None`` if the file could not be retrieved.
        """

        if fname in files_in_tar:
            return os.path.abspath(files_in_tar[fname])

        tar_name = f"ceilonet_{station_id}_{file_datetime.strftime('%Y%m%d')}.tar.gz"
        tar_path = os.path.join(target_dir, tar_name)
        local_path = os.path.join(target_dir, fname)

        if not os.path.exists(local_path):
            response = api.get_file_url(dataset.name, dataset.version, fname)

            if "error" in response:
                logger.error(
                    "Unable to retrieve Ceilonet file %s: %s",
                    fname,
                    response["error"],
                )
                return None

            if response.get("message") == "Not Found":
                logger.error("Ceilonet file not found on server: %s", fname)
                return None

            base_path = (
                target_dir if target_dir.endswith(os.sep) else target_dir + os.sep
            )
            download_file_from_temporary_download_url(
                response["temporaryDownloadUrl"], fname, path=base_path
            )

        # At this point we have a local NetCDF file; (lazily) create or update
        # the per-day compressed tar archive and then remove the loose file to
        # save disk space. The tarfile module does not support appending to a
        # compressed tar ("a:gz"), so when the archive already exists we
        # recreate it with the existing members plus the new file.
        try:
            if not os.path.exists(tar_path):
                # First file for this day: create a new compressed archive.
                with tarfile.open(tar_path, "w:gz") as tar:
                    tar.add(local_path, arcname=fname)
            else:
                tmp_tar_path = tar_path + ".tmp"
                with tarfile.open(tar_path, "r:gz") as src, tarfile.open(
                    tmp_tar_path, "w:gz"
                ) as dst:
                    for member in src.getmembers():
                        fileobj = src.extractfile(member) if member.isfile() else None
                        dst.addfile(member, fileobj)
                    dst.add(local_path, arcname=fname)
                os.replace(tmp_tar_path, tar_path)
        except tarfile.TarError:
            logger.exception(
                "Unable to add Ceilonet file %s to tar %s", fname, tar_path
            )
            return None

        try:
            os.remove(local_path)
        except OSError:
            logger.warning("Unable to remove temporary Ceilonet file %s", local_path)

        files_in_tar[fname] = tar_path
        return os.path.abspath(tar_path)

    current = start_aligned
    while current <= end_aligned:
        fname = f"L2_0-20000-0-{station_id}_A{current.strftime('%Y%m%d%H%M')}.nc"

        tar_path = ensure_in_tar(fname, current)
        if tar_path is None:
            current += datetime.timedelta(minutes=5)
            continue

        # Use fsspec's tar filesystem so xarray can read directly from the
        # compressed archive without extracting members to disk.
        vfs_path = f"tar://{fname}::{tar_path}"
        paths.append(vfs_path)

        current += datetime.timedelta(minutes=5)

    return paths


def example_download_radar_forecast_sequence():
    """Example helper: download a small sequence of radar forecast files.

    This mirrors the commented snippet that downloaded four forecast
    files for a fixed date with short pauses in between.
    """

    latest_file = download_latest("radar_forecast", "1.0")
    for timestamp in ["0800", "0900", "1000", "1100"]:
        filename = f"RAD_NL25_PCP_FM_20240909{timestamp}.h5"
        download_specific_file(filename, "radar_forecast", "1.0")
        time.sleep(5)
    return latest_file


def example_download_weather_maps_december_2024():
    """Example helper: download a small set of December 2024 weather maps."""

    for day in ["17", "18", "19"]:
        for hhmm in ["0000", "0600", "1200", "1800"]:
            download_specific_file(f"AL_202412{day}{hhmm}.gif", "weather_maps", "1.0")


def example_download_weather_map_gif():
    """Example helper: download a single weather map GIF."""

    return download_specific_file("AL_202501051200.gif", "weather_maps", "1.0")


def example_short_term_forecast_listing():
    """Example helper: download and list short-term weather forecasts."""

    download_specific_file(
        "basisverwachting_202501042335.txt",
        "short_term_weather_forecast",
        "1.0",
    )
    begin = datetime.datetime(year=2025, month=1, day=4, hour=12)
    return get_list("short_term_weather_forecast", "1.0", begin=begin, sorting="asc")


def example_list_daily_in_situ_observations():
    """Example helper: list daily in-situ meteorological observations."""

    return get_list("daily-in-situ-meteorological-observations", "1.0")


if __name__ == "__main__":
    # Minimal CLI behavior: print a sample listing.
    print(example_list_daily_in_situ_observations())
