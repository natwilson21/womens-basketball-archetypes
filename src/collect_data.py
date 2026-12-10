# Collect 2025-26 women's college basketball player statistics from the GitHub repository.
#Imports
import pandas as pd
import requests
from io import BytesIO
from pathlib import Path

# ---------------------------------------
#PROJECT CONFIGURATION
SEASON = 2026  # 2025-26 season

DATA_URL = (
    "https://github.com/sportsdataverse/sportsdataverse-data/"
    "releases/download/"
    "espn_womens_college_basketball_player_season_stats/"
    f"player_season_stats_{SEASON}.parquet"
)

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------
#DOWNLOAD DATA
print("Downloading 2025-26 player statistics...")

response = requests.get(DATA_URL, timeout=120)
response.raise_for_status()

raw_data = pd.read_parquet(BytesIO(response.content))

#Preserve the original dataset
raw_path = RAW_DIR / "player_season_stats_2025_26.parquet"
raw_data.to_parquet(raw_path, index=False)
print(f"Downloaded {len(raw_data):,} rows.")

# ---------------------------------------
#FILTER SEASON
season_data = raw_data[
    raw_data["season"] == SEASON
].copy()
print(f"Season records: {len(season_data):,}")

# ---------------------------------------
#INSPECT DATA
print("\nAvailable columns:")
print(season_data.columns.tolist())
print("\nAvailable statistical categories:")
print(season_data["category"].dropna().unique())
print("\nAvailable statistics:")

available_stats = (
    season_data[["category", "stat_name", "stat_display_name"]]
    .drop_duplicates()
    .sort_values(["category", "stat_name"])
)
print(available_stats.to_string(index=False))

# ---------------------------------------
#CONVERT DATA TO PLAYER ROWS
player_identifiers = [
    "season",
    "athlete_id",
    "athlete_display_name",
    "athlete_position_abbreviation",
    "team_id",
    "team_display_name"
]

#Each statistical category becomes its own column
season_data["stat_key"] = (
    season_data["category"].astype(str)
    + "__"
    + season_data["stat_name"].astype(str)
)

player_stats = season_data.pivot_table(
    index=player_identifiers,
    columns="stat_key",
    values="value",
    aggfunc="first"
).reset_index()

player_stats.columns.name = None

#Save the player-level dataset
output_path = (
    PROCESSED_DIR / "player_stats_2025_26.csv"
)

player_stats.to_csv(output_path, index=False)

print("\nPLAYER DATASET CREATED")
print(f"Players/records: {len(player_stats):,}")
print(f"Features: {len(player_stats.columns)}")
print(f"Saved to: {output_path}")
print("\nDataset preview:")
print(player_stats.head())
print("\nMissing values:")
print(
    player_stats.isnull()
    .sum()
    .sort_values(ascending=False)
    .head(15)
)