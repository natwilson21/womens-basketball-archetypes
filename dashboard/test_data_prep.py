'''This script tests the data preparation module by loading the 
processed player and archetype profiles, inspecting dataset dimensions, 
and displaying example player-to-archetype distances. 
It also validates cluster assignments by checking whether each 
player's nearest archetype centroid matches the cluster assigned 
by the original K-Means model.'''

#Imports
from data_prep import load_dashboard_data

#Load prepared data
players, player_profiles, archetype_profiles = (
    load_dashboard_data()
)

print("Player profiles:", player_profiles.shape)
print("\nArchetype radar profiles:")
print(archetype_profiles.round(3))
print("\nExample player distances:")
print(
    player_profiles[
        [
            "athlete_display_name",
            "archetype",
            "distance_cluster_0",
            "distance_cluster_1",
            "distance_cluster_2",
            "distance_cluster_3"
        ]
    ].head()
)

distance_cols = [
    "distance_cluster_0",
    "distance_cluster_1",
    "distance_cluster_2",
    "distance_cluster_3"
]

closest_clusters = (
    player_profiles[distance_cols]
    .to_numpy()
    .argmin(axis=1)
)

matches = (
    closest_clusters == player_profiles["cluster"].to_numpy()
)

print("\nCLUSTER VALIDATION")
print("Matching assignments:", matches.sum())
print("Total players:", len(matches))
print("Match percentage:", round(matches.mean() * 100, 2), "%")