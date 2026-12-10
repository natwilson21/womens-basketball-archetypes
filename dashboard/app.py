import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from data_prep import (
    load_dashboard_data,
    ARCHETYPE_NAMES,
    RADAR_CATEGORIES
)

# --------------------------------------------------
# PAGE CONFIGURATION
st.set_page_config(
    page_title="Women's Basketball Archetypes",
    page_icon="🏀",
    layout="wide"
)

# --------------------------------------------------
# LOAD DATA
@st.cache_data
def get_data():
    return load_dashboard_data()

players, player_profiles, archetype_profiles = get_data()

# --------------------------------------------------
# DASHBOARD HEADER
st.title("Women's College Basketball Player Archetypes")

st.markdown(
    "Explore player statistical profiles and compare them "
    "against four archetypes identified through K-Means clustering."
)

st.caption("2025–26 Season | 3,229 Eligible Players | 363 Schools")

st.divider()

# --------------------------------------------------
# SCHOOL AND PLAYER SELECTION
col1, col2 = st.columns(2)
with col1:
    schools = sorted(players["team_display_name"].dropna().unique())
    selected_school = st.selectbox(
        "Select School",
        schools
    )

school_players = players[
    players["team_display_name"] == selected_school
].copy()

with col2:
    player_options = (
        school_players[
            ["athlete_id", "athlete_display_name"]
        ]
        .drop_duplicates()
        .sort_values("athlete_display_name")
    )

    selected_player_id = st.selectbox(
        "Select Player",
        player_options["athlete_id"],
        format_func=lambda x: player_options.loc[
            player_options["athlete_id"] == x,
            "athlete_display_name"
        ].iloc[0]
    )

# --------------------------------------------------
# SELECTED PLAYER PROFILE
selected_player = players[
    players["athlete_id"] == selected_player_id
].iloc[0]

selected_profile = player_profiles[
    player_profiles["athlete_id"] == selected_player_id
].iloc[0]

selected_archetype = selected_player["archetype"]
selected_cluster = int(selected_player["cluster"])

st.divider()
st.header(selected_player["athlete_display_name"])
st.caption(
    f'{selected_player["team_display_name"]} '
)

# --------------------------------------------------
# PLAYER SUMMARY
summary_cols = st.columns(3)
with summary_cols[0]:
    st.markdown(
        f"""
        <div style="color: var(--text-color); font-size: 0.875rem;
                    margin-bottom: 0.25rem;">
            Assigned Archetype
        </div>
        <div style="font-size: 1.75rem; font-weight: 400;
                    line-height: 1.3; overflow-wrap: break-word;">
            {selected_archetype}
        </div>
        <div style="color: #808495; font-size: 0.75rem;
                    margin-top: 0.25rem;">
            Cluster {selected_cluster}
        </div>
        """,
        unsafe_allow_html=True
    )

summary_cols[1].metric(
    "Distance from Assigned Archetype",
    f'{selected_player["distance_from_center"]:.2f}'
)

summary_cols[2].metric(
    "Position",
    selected_player["position_group"]
)

# --------------------------------------------------
# RADAR CHART
st.divider()
st.header("Player vs. Archetype Profiles")
categories = list(RADAR_CATEGORIES.keys())
fig = go.Figure()

# Selected player's profile
fig.add_trace(
    go.Scatterpolar(
        r=[selected_profile[c] for c in categories],
        theta=categories,
        fill="toself",
        name=selected_player["athlete_display_name"],
        line=dict(width=3)
    )
)

# Four archetype profiles
for cluster_id in archetype_profiles.index:
    archetype_name = ARCHETYPE_NAMES[int(cluster_id)]
    fig.add_trace(
        go.Scatterpolar(
            r=[
                archetype_profiles.loc[cluster_id, c]
                for c in categories
            ],
            theta=categories,
            name=archetype_name,
            line=dict(width=2, dash="dot")
        )
    )

fig.update_layout(
    polar=dict(
        radialaxis=dict(
            visible=True,
            title="Standardized Score"
        )
    ),
    showlegend=True,
    height=650,
    margin=dict(t=40, b=40, l=80, r=80),
    legend=dict(
        orientation="h",
        yanchor="top",
        y=-0.2
    )
)

st.plotly_chart(fig, use_container_width=True)

st.caption(
    "Radar values represent standardized composite statistical "
    "profiles. Higher values indicate stronger relative performance "
    "in that category. Turnovers are inverted for display."
)


# --------------------------------------------------
# ARCHETYPE DISTANCE COMPARISON
st.divider()
st.header("Archetype Similarity Comparison")

st.write(
    "Compare the selected player's distance from each of the "
    "four K-Means archetype centroids. Smaller distances indicate "
    "closer statistical profiles."
)

distance_data = []
for cluster_id in range(4):
    distance = selected_profile[
        f"distance_cluster_{cluster_id}"
    ]

    distance_data.append({
        "Archetype": ARCHETYPE_NAMES[cluster_id],
        "Distance": distance,
        "Cluster": cluster_id
    })

distance_df = pd.DataFrame(distance_data).sort_values(
    "Distance"
)

closest_archetype = distance_df.iloc[0]

st.success(
    f'Closest statistical match: {closest_archetype["Archetype"]}'
)

distance_fig = go.Figure(
    go.Bar(
        x=distance_df["Archetype"],
        y=distance_df["Distance"],
        text=distance_df["Distance"].round(2),
        textposition="outside"
    )
)

distance_fig.update_layout(
    xaxis_title="Archetype",
    yaxis_title="Euclidean Distance",
    height=450,
    showlegend=False
)

st.plotly_chart(
    distance_fig,
    use_container_width=True
)

st.dataframe(
    distance_df[
        ["Archetype", "Distance"]
    ].style.format({"Distance": "{:.3f}"}),
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Distance measures statistical proximity in the original "
    "13-feature standardized space. It is not a probability or "
    "a measure of player quality."
)
