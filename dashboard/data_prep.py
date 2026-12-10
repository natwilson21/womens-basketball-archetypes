'''Loads and validates the processed player statistics and cluster centers,
 recreates the original feature-scaling transformation, 
 and calculates each player's distance from the four archetype centroids.
 It also combines the 13 clustering features into six broader statistical
 categories for radar chart visualizations and generates average profiles
 for each archetype. The resulting datasets are formatted for use 
 throughout the interactive Streamlit dashboard'''

#Imports
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
#File paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLAYER_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "player_archetypes_2025_26.csv"
)

CENTERS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "archetype_centers_k4.csv"
)

# --------------------------------------------------
#Archetype names
ARCHETYPE_NAMES = {
    0: "High-Usage Scoring Playmakers",
    1: "High-Volume Perimeter Shooters",
    2: "Interior Scoring and Rebounding Contributors",
    3: "Lower-Volume Guard/Wing Contributors"
}

# --------------------------------------------------
#Original 13 clustering features
FEATURE_COLS = [
    "points_per40",
    "field_goal_attempts_per40",
    "three_point_attempts_per40",
    "three_point_attempt_rate",
    "adjusted_fg_pct",
    "adjusted_three_pct",
    "adjusted_ft_pct",
    "assists_per40",
    "turnovers_per40",
    "offensive_rebounds_per40",
    "defensive_rebounds_per40",
    "steals_per40",
    "blocks_per40"
]

# --------------------------------------------------
#Six dashboard categories
RADAR_CATEGORIES = {
    "Scoring": [
        "points_per40",
        "field_goal_attempts_per40"
    ],

    "Perimeter Shooting": [
        "three_point_attempts_per40",
        "three_point_attempt_rate"
    ],

    "Shooting Efficiency": [
        "adjusted_fg_pct",
        "adjusted_three_pct",
        "adjusted_ft_pct"
    ],

    "Playmaking & Ball Security": [
        "assists_per40",
        "turnovers_per40"
    ],

    "Rebounding": [
        "offensive_rebounds_per40",
        "defensive_rebounds_per40"
    ],

    "Defense": [
        "steals_per40",
        "blocks_per40"
    ]
}

# --------------------------------------------------
#Load and prepare player data
def load_dashboard_data():
    #Load player-level clustering results
    players = pd.read_csv(PLAYER_DATA_PATH)
    players["archetype"] = players["cluster"].map(ARCHETYPE_NAMES)
    centers = pd.read_csv(CENTERS_PATH, index_col="cluster")
    centers = centers[FEATURE_COLS]

    #Check required columns
    required_cols = [
        "athlete_id",
        "athlete_display_name",
        "team_display_name",
        "position_group",
        "cluster"
    ] + FEATURE_COLS

    missing_cols = [
        col for col in required_cols
        if col not in players.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}"
        )

    #Validate feature data
    if players[FEATURE_COLS].isna().any().any():
        raise ValueError(
            "Missing values found in clustering features."
        )

    if not np.isfinite(
        players[FEATURE_COLS].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Infinite values found in clustering features."
        )

   #Recreate the original StandardScaler transformation
    scaler = StandardScaler()

    scaled_features = scaler.fit_transform(
        players[FEATURE_COLS]
    )

    assigned_centers = centers.loc[
        players["cluster"].to_numpy()
    ].to_numpy()

    players["distance_from_center"] = np.linalg.norm(
        scaled_features - assigned_centers,
        axis=1
    )

    scaled_df = pd.DataFrame(
        scaled_features,
        columns=FEATURE_COLS,
        index=players.index
    )

    #Create six combined radar categories
    radar_profiles = pd.DataFrame(index=players.index)
    for category, features in RADAR_CATEGORIES.items():
        category_features = scaled_df[features].copy()

        #Lower turnover rates are better for the radar display
        if "turnovers_per40" in category_features.columns:
            category_features["turnovers_per40"] *= -1

        radar_profiles[category] = category_features.mean(axis=1)

    #Calculate each player's distance to all four archetype centroids
    player_distances = np.linalg.norm(
        scaled_features[:, np.newaxis, :] -
        centers.to_numpy()[np.newaxis, :, :],
        axis=2
    )

    distance_df = pd.DataFrame(
        player_distances,
        columns=[f"distance_cluster_{i}" for i in centers.index],
        index=players.index
    )

    #Combine player information and radar profiles
    player_profiles = pd.concat([
        players[[
            "athlete_id",
            "athlete_display_name",
            "team_display_name",
            "position_group",
            "cluster",
            "archetype"
        ]],
        radar_profiles,
        distance_df
    ], axis=1)

    #Calculate average radar profiles for each archetype
    archetype_profiles = (
        player_profiles
        .groupby("cluster")[list(RADAR_CATEGORIES.keys())]
        .mean()
    )

    archetype_profiles["archetype"] = (
        archetype_profiles.index.map(ARCHETYPE_NAMES)
    )

    return players, player_profiles, archetype_profiles