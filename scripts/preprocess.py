"""CLI script to preprocess raw IMD NetCDF rainfall data into seasonal totals."""

import argparse
from pathlib import Path

from rainfall_prediction import DatasetPreprocessor


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess raw IMD NetCDF rainfall files.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory containing raw/*.nc files (default: data).",
    )
    parser.add_argument(
        "--shapefile",
        type=Path,
        default=Path("data/ne_10m_admin_1_states_provinces/ne_10m_admin_1_states_provinces.shp"),
        help="Path to Natural Earth admin-1 shapefile.",
    )
    parser.add_argument(
        "--region",
        type=str,
        default="all",
        help="Optional state/region name to mask, or 'all' for all of India (default: all).",
    )
    args = parser.parse_args()

    region_name = None if args.region.lower() == "all" else args.region
    preprocessor = DatasetPreprocessor(args.shapefile, region_name=region_name)
    preprocessor.process_netcdf(args.data_dir)


if __name__ == "__main__":
    main()

