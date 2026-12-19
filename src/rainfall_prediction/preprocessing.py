"""Preprocessing utilities for daily IMD gridded rainfall NetCDF data."""

import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import xarray as xr
from shapely import Point


class DatasetPreprocessor:
    """Preprocess raw IMD daily NetCDF rainfall files into seasonal totals.

    Parameters
    ----------
    shp_path : str | Path
        Path to the shapefile describing administrative boundaries.
    admin_name : str, optional
        Country/admin filter in the shapefile, by default "India".
    region_name : str | None, optional
        State/province name to filter (e.g. "Kerala"). If None, masks to all
        polygons matching ``admin_name``.
    """

    def __init__(
        self,
        shp_path: str | Path,
        admin_name: str = "India",
        region_name: str | None = "Kerala",
    ) -> None:
        states = gpd.read_file(shp_path)
        mask_filter = states["admin"] == admin_name
        if region_name is not None:
            mask_filter &= states["name"] == region_name

        self.region_shape = states[mask_filter].to_crs(epsg=4326)
        if self.region_shape.empty:
            raise ValueError(
                f"No shapefile geometry found for admin={admin_name!r}, region={region_name!r}."
            )
        self.region_mask: xr.DataArray | None = None

    def process_netcdf(self, base_dir: str | Path) -> tuple[xr.DataArray, xr.DataArray]:
        """Aggregate raw daily NetCDF files into masked JJAS and OND seasonal totals.

        Parameters
        ----------
        base_dir : str | Path
            Directory containing ``raw/*.nc`` and where ``processed/{JJAS,OND}.nc``
            will be written.

        Returns
        -------
        tuple[xr.DataArray, xr.DataArray]
            Masked seasonal DataArrays for ``(JJAS, OND)``.
        """
        base_path = Path(base_dir)
        file_paths = sorted((base_path / "raw").glob("*.nc"))
        if not file_paths:
            raise FileNotFoundError(f"No .nc files found in {base_path / 'raw'}")

        jjas_complete: dict[int, xr.DataArray] = {}
        ond_complete: dict[int, xr.DataArray] = {}
        last_da: xr.DataArray | None = None

        for file_path in file_paths:
            year_match = re.search(r"(\d{4})", file_path.name)
            if not year_match:
                continue
            year = int(year_match.group(1))

            try:
                with xr.open_dataset(file_path) as ds:
                    da = ds["RAINFALL"].rename(
                        {"LATITUDE": "latitude", "LONGITUDE": "longitude"}
                    )
                    jjas_season = da.sel(TIME=da["TIME.month"].isin([6, 7, 8, 9])).sum(
                        dim="TIME"
                    )
                    ond_season = da.sel(TIME=da["TIME.month"].isin([10, 11, 12])).sum(
                        dim="TIME"
                    )
                    last_da = da
                jjas_complete[year] = jjas_season
                ond_complete[year] = ond_season
            except Exception as exc:  # noqa: BLE001
                print(f"Error processing {file_path.name}: {exc}")

        if not jjas_complete or last_da is None:
            raise RuntimeError("No NetCDF files were successfully processed.")

        jjas_da = xr.concat(
            list(jjas_complete.values()),
            dim=xr.IndexVariable("year", list(jjas_complete.keys())),
        )
        ond_da = xr.concat(
            list(ond_complete.values()),
            dim=xr.IndexVariable("year", list(ond_complete.keys())),
        )

        self.region_mask = self._create_mask(last_da)
        jjas_da = jjas_da.where(self.region_mask, drop=True)
        ond_da = ond_da.where(self.region_mask, drop=True)

        processed_dir = base_path / "processed"
        processed_dir.mkdir(parents=True, exist_ok=True)
        self._save_processed(jjas_da, processed_dir / "JJAS.nc")
        self._save_processed(ond_da, processed_dir / "OND.nc")

        return jjas_da, ond_da

    def _create_mask(self, rainfall_da: xr.DataArray) -> xr.DataArray:
        """Construct a boolean spatial mask over the configured region."""
        lat = rainfall_da["latitude"].values
        lon = rainfall_da["longitude"].values
        lon2d, lat2d = np.meshgrid(lon, lat)

        points = gpd.GeoDataFrame(
            {"latitude": lat2d.ravel(), "longitude": lon2d.ravel()},
            geometry=[Point(x, y) for x, y in zip(lon2d.ravel(), lat2d.ravel(), strict=True)],
            crs="EPSG:4326",
        )
        joined = gpd.sjoin(points, self.region_shape, predicate="intersects", how="left")
        mask = joined["index_right"].notna().to_numpy().reshape(len(lat), len(lon))

        return xr.DataArray(
            mask,
            coords={"latitude": lat, "longitude": lon},
            dims=("latitude", "longitude"),
            name="region_mask",
        )

    @staticmethod
    def _save_processed(da: xr.DataArray, save_path: Path) -> None:
        da.to_netcdf(save_path)
        print(f"Saved: {save_path}")

