# Women's College Basketball Player Archetype Analysis

An end-to-end basketball analytics project that uses Python, statistical
feature engineering, and machine learning to identify
statistical player archetypes in 2025-26 women's college basketball.

# 🏀 Live Interactive Dashboard
[Launch the Women's College Basketball Archetype Dashboard](https://womens-basketball-archetypes-2025-26.streamlit.app/)
</br>The project also includes an interactive Streamlit dashboard for
exploring players, comparing statistical profiles, and examining each
player's similarity to the four archetypes.

> **Project status:** Version 1.0\
> **Season analyzed:** 2025-26\
> **Primary tools:** Python, Pandas, NumPy, scikit-learn, Matplotlib,
> Seaborn, Plotly, Jupyter Notebook, and Streamlit

------------------------------------------------------------------------

## Table of Contents

-   [Project Overview](#project-overview)
-   [Research Questions](#research-questions)
-   [Project Objectives](#project-objectives)
-   [Data Source and Scope](#data-source-and-scope)
-   [Data Preparation](#data-preparation)
-   [Feature Engineering](#feature-engineering)
-   [Clustering Methodology](#clustering-methodology)
-   [Player Archetypes and Findings](#player-archetypes-and-findings)
-   [Model Evaluation and
    Limitations](#model-evaluation-and-limitations)
-   [Interactive Streamlit Dashboard](#interactive-streamlit-dashboard)
-   [Repository Structure](#repository-structure)
-   [Installation and Setup](#installation-and-setup)
-   [Running the Project](#running-the-project)
-   [Reproducibility Notes](#reproducibility-notes)
-   [Data and Interpretation
    Considerations](#data-and-interpretation-considerations)
-   [Future Improvements](#future-improvements)

------------------------------------------------------------------------

## Project Overview

Traditional basketball positions provide a useful way to describe player
roles, but players assigned to the same position can have very different
statistical contributions. This project explores whether statistical
performance data can provide another way to describe and compare women's
college basketball players.

Using 2025-26 player statistics, the analysis engineers 13 features
covering scoring, shooting volume, shooting efficiency, playmaking,
rebounding, and defense. The features are standardized and passed into a
K-Means clustering model to group players with similar statistical
profiles.

Four clusters were selected and interpreted as statistical archetypes.
The project then evaluates the resulting groups, identifies
representative players whose statistical profiles are closest to each
cluster center, and presents the results through an interactive
Streamlit dashboard.

The archetypes are **statistical groupings**, not official basketball
positions, scouting evaluations, or definitive descriptions of a
player's on-court role.

## Research Questions

The project is organized around the following questions:

1.  Can women's college basketball players be grouped into statistical
    archetypes using box-score performance data?
2.  Which statistical characteristics distinguish the resulting groups?
3.  How are traditional position groups distributed across the
    statistical archetypes?
4.  Which players most closely represent each archetype's average
    statistical profile?
5.  Can the resulting model be presented in an interactive dashboard
    that makes player-to-archetype comparisons accessible?

## Project Objectives

-   Collect and organize 2025-26 women's college basketball player
    statistics.
-   Apply playing-time eligibility criteria to reduce the influence of
    very limited appearances.
-   Engineer per-40-minute statistics and shooting features.
-   Address the instability of shooting percentages calculated from
    small attempt totals.
-   Evaluate feature distributions, missing values, outliers, and
    feature relationships.
-   Apply K-Means clustering to standardized player statistics.
-   Compare different cluster counts and feature-scaling approaches.
-   Evaluate cluster separation and consistency across random
    initializations.
-   Interpret the four clusters and identify representative players.
-   Examine the relationship between traditional position groups and
    cluster membership.
-   Develop an interactive Streamlit dashboard for player and archetype
    exploration.

------------------------------------------------------------------------

## Data Source and Scope

The project uses women's college basketball player statistics collected
from the ESPN data ecosystem through the SportsDataverse data workflow.

-   **Season:** 2025-26
-   **Season identifier used by the data source:** `2026`
-   **Initial dataset:** 8,307 player records
-   **Initial unique athlete IDs:** 8,307
-   **Teams represented in the initial dataset:** 663
-   **Eligible players after playing-time filters:** 3,229

The dataset should be described according to the coverage of the
underlying source. It should not be assumed to represent every NCAA
division, every college basketball player, or every competition level.

### Player eligibility

The primary clustering population includes players meeting both of the
following requirements:

| Requirement              | Minimum |
|--------------------------|--------:|
| Games played             | 10      |
| Average minutes per game | 10      |

Players who do not meet both requirements are excluded from the primary
clustering population. These thresholds help reduce the effect of very
limited playing time, but they are project-specific analysis choices
rather than universal standards for player evaluation.

After filtering, the eligible dataset contains **3,229 players**. The
remaining **5,078 records** are excluded from the primary clustering
population.

### Position grouping

Traditional position labels are consolidated for descriptive analysis:

| Source position labels | Group used in analysis |
|------------------------|------------------------|
| G, PG, SG              | Guard                  |
| F, SF, PF              | Forward                |
| C                      | Center                 |

Position is **not** used as an input feature in the K-Means model. It is
retained for post-clustering interpretation and to examine how
traditional position groups are distributed across the statistical
archetypes.

------------------------------------------------------------------------

## Data Preparation

The analysis is organized into separate notebooks so that data
collection, cleaning, feature engineering, clustering, and
interpretation can be reviewed independently.

### 1. Data collection

`src/collect_data.py` retrieves the source player statistics and saves
the dataset for the cleaning workflow.

Expected output:

-   `data/processed/player_stats_2025_26.csv`

Run the collection script from the project root directory before running
the data-cleaning notebook.

### 2. Data cleaning

`notebooks/01_data_cleaning.ipynb` loads the collected data, inspects
the dataset, applies the eligibility requirements, standardizes position
group labels, and prepares the eligible player population for feature
engineering.

Expected output:

-   `data/processed/eligible_players_2025_26.csv`

### 3. Analysis

`notebooks/02_analysis.ipynb` transforms the eligible player
data into the statistical features used by the clustering model. It
calculates per-40-minute production rates, aggregates shooting makes and
attempts, calculates adjusted shooting percentages, examines feature
quality, and saves the engineered dataset.

Expected output:

-   `data/processed/player_features_2025_26.csv`
-   `visualizations/02_analysis_visualizations/correlation_matrix_heatmap.png`

### 4. Player clustering

`notebooks/03_player_clustering.ipynb` standardizes the selected
features, evaluates candidate cluster counts, fits the final K-Means
model, assigns cluster labels, and exports player assignments and
cluster centers.

Expected outputs:

-   `data/processed/player_archetypes_2025_26.csv`
-   `data/processed/archetype_centers_k4.csv`
-   `visualizations/03_player_clusters_visualizations/standardScaler_vs_RobustScaler.png`
-   `visualizations/03_player_clusters_visualizations/silhouette_Scores.png`
-   `visualizations/03_player_clusters_visualizations/reversed_position_distribution_heatmap.png`
-   `visualizations/03_player_clusters_visualizations/position_Distribution_k4.png`
-   `visualizations/03_player_clusters_visualizations/k4heatmap.png`
-   `visualizations/03_player_clusters_visualizations/k5heatmap.png`
-   `visualizations/03_player_clusters_visualizations/cluster_stability_test.png`

### 5. Archetype interpretation

`notebooks/04_player_archetype_profiles.ipynb` compares the statistical
profiles of the four clusters, assigns descriptive archetype names,
identifies representative players, evaluates position associations, and
creates visualizations.

Expected outputs:

-   `data/processed/archetype_comparison_k4.csv`
-   `data/processed/representative_players_k4.csv`
-   `visualizations/04_player_archetype_visualizations/archetype_comparison_per40.png`
-   `visualizations/04_player_archetype_visualizations/player_archetype_distribution.png`

------------------------------------------------------------------------

## Feature Engineering

The final clustering model uses **13 statistical features**. Together,
these features represent several dimensions of player production.

| Statistical area             | Features |
|------------------------------|----------|
| Scoring                      | Points per 40 minutes |
| Shooting volume              | Field goal attempts per 40 minutes; three-point attempts per 40 minutes; three-point attempt rate |
| Shooting efficiency           | Adjusted field goal percentage; adjusted three-point percentage; adjusted free-throw percentage |
| Playmaking and ball security | Assists per 40 minutes; turnovers per 40 minutes |
| Rebounding                   | Offensive rebounds per 40 minutes; defensive rebounds per 40 minutes |
| Defense                      | Steals per 40 minutes; blocks per 40 minutes |

### Per-40-minute statistics

Traditional per-game totals can be influenced by differences in playing
time. Per-40-minute rates express a player's production relative to a
40-minute playing-time baseline:

$'
\{Per-40 Rate} = \frac{{Statistical Total}}{{Minutes Played}} \times 40
'$

This provides a common playing-time reference when comparing players
with different average minutes. It does not eliminate every difference
in role, pace, competition, or opportunity.

### Adjusted shooting percentages

Shooting percentages based on very few attempts can be unstable. For
example, a player who makes one three-pointer on one attempt has a raw
three-point percentage of 100%, but that result is based on a very small
sample.

To reduce the influence of small attempt totals, the project uses
empirical-prior adjustment. Each player's makes and attempts are
combined with a league-wide percentage and a selected prior weight:

\[ `\text{Adjusted Percentage}`{=tex} =
`\frac{\text{Player Makes} + (\text{Prior Weight} \times \text{League Percentage})}`{=tex}
{`\text{Player Attempts}`{=tex} + `\text{Prior Weight}`{=tex}}
`\times 100`{=tex} \]

The prior weights used in this project are:

| Shooting statistic          | Prior weight |
|-----------------------------|-------------:|
| Field goal percentage       | 50           |
| Three-point percentage     | 20           |
| Free-throw percentage      | 30           |

These weights are modeling choices used to reduce small-sample
volatility. They are not official basketball standards or empirically
established universal constants.

### Additional shooting features

-   **Field goal attempts per 40:** Measures overall shot volume
    relative to playing time.
-   **Three-point attempts per 40:** Measures perimeter shot volume
    relative to playing time.
-   **Three-point attempt rate:** Measures the share of field goal
    attempts that are three-point attempts.

Feature distributions, missing values, infinite values, potential
outliers, and correlations are inspected before clustering. Outlier
flags are used to investigate unusual observations; they do not
automatically indicate data errors, and legitimate high or low
performances are not removed solely for being unusual.

------------------------------------------------------------------------

## Clustering Methodology

### Algorithm: K-Means

K-Means is a machine learning algorithm that partitions
observations into a selected number of clusters based on similarity
across the input features.

The model uses the 13 engineered statistical features. Traditional
position is excluded from the model so that the resulting groups are
determined by statistical production rather than pre-existing position
labels.

### Feature scaling

The project compares `StandardScaler` and `RobustScaler`. The final
model uses `StandardScaler`, which transforms each feature to have a
mean of approximately zero and a standard deviation of approximately one
in the model's input population.

Scaling is important because the features use different units and
ranges. Without scaling, features with larger numerical magnitudes could
disproportionately influence distance calculations.

### Selecting the number of clusters

Candidate models with **2 through 10 clusters** are evaluated. Two
measures are considered:

-   **Inertia:** Measures the sum of squared distances between
    observations and their assigned cluster centers. Lower inertia
    indicates tighter clusters, but inertia generally decreases as the
    number of clusters increases.
-   **Silhouette score:** Measures how close observations are to their
    assigned cluster relative to other clusters. Higher values generally
    indicate better separation and cohesion.

The silhouette calculation uses a sample of 2,000 observations to reduce
computational cost.

### Final model configuration

| Parameter                  | Final setting |
|----------------------------|---------------:|
| Algorithm                  | K-Means        |
| Number of clusters         | 4              |
| Feature scaler             | StandardScaler |
| Random state               | 42             |
| Initializations (`n_init`) | 20             |
| Input features             | 13             |

The four-cluster solution was selected based on the combination of model
evaluation, cluster distributions, and the interpretability of the
resulting statistical profiles. The choice is an analytical judgment,
not proof that four archetypes are the only valid representation of the
player population.

------------------------------------------------------------------------

## Player Archetypes and Findings

The four clusters were assigned descriptive names based on their average
statistical profiles.

### 1. High-Usage Scoring Playmakers

Players in this group have the highest average scoring and field goal
attempt volume among the four archetypes, alongside the highest average
assist production.

Notable profile characteristics:

-   Highest average points per 40 minutes.
-   Highest average field goal attempts per 40 minutes.
-   Highest average assists per 40 minutes.
-   Relatively high steal production.

### 2. High-Volume Perimeter Shooters

This group is distinguished by its emphasis on three-point attempts and
perimeter shot volume.

Notable profile characteristics:

-   Highest average three-point attempts per 40 minutes.
-   Highest average three-point attempt rate.
-   Lower average assist and rebounding production than some other
    groups.

### 3. Interior Scoring and Rebounding Contributors

This group has the strongest average rebounding and shot-blocking
production, along with the highest adjusted field goal percentage.

Notable profile characteristics:

-   Highest average adjusted field goal percentage.
-   Highest average offensive and defensive rebounds per 40 minutes.
-   Highest average blocks per 40 minutes.
-   Largest forward and center representation among the four clusters.

The archetype is not synonymous with the center position. Players are
assigned to this group based on their statistical profiles, and the
cluster includes guards as well as forwards and centers.

### 4. Lower-Volume Guard/Wing Contributors

This group has the lowest average scoring and field goal attempt volume,
while contributing across several other statistical categories.

Notable profile characteristics:

-   Lowest average points per 40 minutes.
-   Lowest average field goal attempts per 40 minutes.
-   Moderate assist, rebounding, and defensive production relative to
    the other groups.

### Cluster distribution

| Archetype                                      | Players | Share of eligible population |
|------------------------------------------------|--------:|------------------------------:|
| High-Usage Scoring Playmakers                  | 720     | 22.3%                         |
| High-Volume Perimeter Shooters                 | 814     | 25.2%                         |
| Interior Scoring and Rebounding Contributors   | 770     | 23.8%                         |
| Lower-Volume Guard/Wing Contributors           | 925     | 28.6%                         |
| **Total**                                      | **3,229** | **100% (rounded)**          |

The percentages are rounded to one decimal place, so the displayed
values may not sum to exactly 100%.

### Representative players

Representative players are identified by calculating each player's
distance from the center of their assigned cluster. The players with the
smallest distances are the closest statistical matches to that cluster's
centroid.

These examples help contextualize the archetypes with actual player
records. They should not be interpreted as the best players in a
cluster, definitive examples of a playing style, or scouting
evaluations. The selection reflects statistical similarity to a
mathematical cluster center.

### Position association

Position groups are examined after clustering to understand how
traditional positions relate to the statistical archetypes.

The analysis uses a Chi-Square Test of Independence and Cramér's V:

-   The Chi-Square test evaluates whether position group and cluster
    membership are statistically associated.
-   Cramér's V describes the strength of that association.

The analysis produced a Chi-Square statistic of approximately
**1,347.80** and a Cramér's V of approximately **0.4568**, indicating a
meaningful association between traditional position group and cluster
membership in this dataset.

Position was not included as a clustering feature. The association is a
post-clustering finding and does not mean that the archetypes are
equivalent to traditional basketball positions.

------------------------------------------------------------------------

## Model Evaluation and Limitations

### Cluster separation

The final four-cluster model produced a silhouette score of **0.1394**.

This relatively low score suggests that player profiles overlap in the
13-dimensional feature space. The clusters provide a useful way to
organize statistical similarities, but they should not be described as
perfectly separated or completely distinct player types.

### Stability across random initializations

The final configuration was also evaluated across different random seeds
using the Adjusted Rand Index (ARI), which measures agreement between
clustering assignments.

| Stability measure  | Result |
|--------------------|-------:|
| Mean ARI            | 0.9882 |
| Median ARI          | 0.9915 |
| Minimum ARI         | 0.9587 |
| Maximum ARI         | 1.0000 |
| Standard deviation | 0.0106 |

The high mean ARI indicates that the assignments were highly consistent
across the tested random initializations. Stability does not, by itself,
establish that the clusters are the best possible basketball archetypes
or that they have strong separation.

### Important interpretation notes

-   Cluster labels are descriptive names assigned after examining
    cluster statistics. The numerical cluster IDs themselves have no
    inherent ranking.
-   A player's archetype is based on the selected box-score features,
    not tracking data, film evaluation, defensive assignments, or
    complete context.
-   Per-40-minute rates do not account for every difference in pace,
    role, competition, or opportunity.
-   Adjusted shooting percentages depend on the selected prior weights.
-   The silhouette score indicates overlap among player profiles.
-   A player's distance from a cluster center is a measure of
    statistical similarity in the scaled feature space, not a
    probability, talent rating, or prediction of future performance.
-   Representative players are the closest statistical matches to their
    assigned cluster centers, not necessarily the highest-performing
    players.
-   Results describe the source dataset and the 2025--26 season
    analyzed. They should not automatically be generalized to other
    seasons or competition levels.

------------------------------------------------------------------------

## Interactive Streamlit Dashboard

The project includes an interactive dashboard built with Streamlit and
Python. It provides a browser-based way to explore the player
classifications and compare individual statistical profiles with the
four archetypes.

### Dashboard capabilities

#### School and player selection

-   Select a school from the available teams.
-   Select a player from the chosen school.
-   View the selected player's name, school, position, assigned
    archetype, and cluster information.

#### Player statistical profile

A radar chart summarizes the selected player's statistics across six
combined categories:

1.  Scoring
2.  Perimeter Shooting
3.  Shooting Efficiency
4.  Playmaking & Ball Security
5.  Rebounding
6.  Defense

Each category combines related features from the original 13-feature
clustering model. The player's profile can be examined alongside the
average profiles of the four archetypes.

For the radar visualization, turnover production is directionally
adjusted so that lower turnover rates are represented more favorably.
This adjustment is for display and interpretation only; the original
turnover feature remains unchanged in the clustering model.

#### Archetype comparison

The dashboard calculates the selected player's distance to all four
archetype centroids in the original 13-dimensional standardized feature
space.

It displays:

-   The player's assigned archetype.
-   The closest archetype based on centroid distance.
-   Distance comparisons across all four archetypes.
-   A visual comparison of the player's statistical profile with the
    archetype averages.

A smaller distance indicates greater statistical similarity to a
centroid. Distance values are not probabilities or measures of player
quality.

### Dashboard files

| File                          | Purpose |
|-------------------------------|---------|
| `dashboard/app.py`            | Streamlit application interface and interactive visualizations |
| `dashboard/data_prep.py`      | Loads, validates, transforms, and prepares data for the dashboard |
| `dashboard/test_data_prep.py` | Tests the prepared datasets and checks whether nearest-centroid assignments match the original cluster labels |

### Run the dashboard locally

From the project root directory, run:

``` bash
streamlit run dashboard/app.py
```

Streamlit will start a local web server and provide a URL to open the
dashboard in a browser.

### Deploy the dashboard

The application can also be deployed through [Streamlit Community
Cloud](https://share.streamlit.io/) using the GitHub repository.

Typical deployment configuration:

-   **Repository:** The GitHub repository containing this project
-   **Branch:** The branch containing the finished project
-   **Main file path:** `dashboard/app.py`

The repository must include the processed CSV files required by the
dashboard and a `requirements.txt` file containing the necessary Python
dependencies.

------------------------------------------------------------------------

## Repository Structure

The repository is organized by project stage:

``` text
womens-basketball-archetypes/
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── player_stats_2025_26.csv
│       ├── eligible_players_2025_26.csv
│       ├── player_features_2025_26.csv
│       ├── player_archetypes_2025_26.csv
│       ├── archetype_centers_k4.csv
│       ├── archetype_comparison_k4.csv
│       └── representative_players_k4.csv
│
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_analysis.ipynb
│   ├── 03_player_clusters.ipynb
│   └── 04_player_archetype_profiles.ipynb
│
├── src/
│   └── collect_data.py
│
├── dashboard/
│   ├── app.py
│   ├── data_prep.py
│   └── test_data_prep.py
│
├── visualizations/
│   ├── 02_analysis_visualization
        └── correlation _matrix_heatnao.png
│   ├── 03_player_clusters_visualizations
        └── cluster_stability_test.png
        └── k4heatmap.png
        └── k5heatmap.png
        └── position_Distribution_k4.png
        └── reversed_position_distribution_heatmap.png
        └── silhouette_Scores.png
        └── standardScaler_vs_RobustScaler.png
│   ├── 04_player_archetype_visualizations
        └── archetype_comparison_per40.png
        └── archetype_distribution.png
        └── archetypeComparisonChart.png
        └── player_archetype_distribution.png
        └── PositionComposition.png
        └── standardized_player_archetype_profiles.png
        └── standardizedProfileHeatmap.png
│
├── .gitignore
├── requirements.txt
└── README.md
```

The tree represents the intended project organization. Some intermediate
files, such as the original source dataset, may be excluded from version
control depending on data access and redistribution terms. The
dashboard's required processed files must be made available to the
deployed application.

------------------------------------------------------------------------

## Installation and Setup

### Prerequisites

-   Python 3.10 or a compatible version supported by the dependencies.
-   Git, if cloning the repository.
-   Access to the source data workflow for collecting the original
    dataset.

### Clone the repository

``` bash
git clone <[https://github.com/natwilson21/womens-basketball-archetypes]>
cd womens-basketball-archetypes
```


### Create a virtual environment

Windows:

``` bash
python -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

``` bash
pip install -r requirements.txt
```

Use the repository's `requirements.txt` as the source of truth for
package versions and dependencies.

------------------------------------------------------------------------

## Running the Project

To reproduce the analysis from the beginning, run the steps in order:

1.  **Collect the source data**

    ``` bash
    python src/collect_data.py
    ```

2.  **Run the data-cleaning notebook**

    Open and execute `notebooks/01_data_cleaning.ipynb`.

3.  **Run the feature-engineering notebook**

    Open and execute `notebooks/02_feature_engineering.ipynb`.

4.  **Run the clustering notebook**

    Open and execute `notebooks/03_player_clustering.ipynb`.

5.  **Run the archetype-profiling notebook**

    Open and execute `notebooks/04_player_archetype_profiles.ipynb`.

6.  **Validate dashboard data preparation**

    From the project root, run:

    ``` bash
    python dashboard/test_data_prep.py
    ```

7.  **Launch the dashboard**

    ``` bash
    streamlit run dashboard/app.py
    ```

### Notebook execution order

The notebooks are separate execution environments. Variables created in
one notebook are not automatically available in another. Intermediate
datasets are saved as CSV files and loaded by the subsequent notebooks.

Run the notebooks in numerical order to ensure that each expected input
file has been generated.

------------------------------------------------------------------------

## Reproducibility Notes

-   The final K-Means model uses `random_state=42` and `n_init=20`.
-   The clustering feature list and feature order must remain consistent
    when scaling player data and comparing it with cluster centers.
-   The dashboard recreates the `StandardScaler` transformation using
    the same player population and feature order used by the final
    model.
-   The dashboard's distance calculations depend on the matching player
    dataset, feature definitions, and cluster-center file.
-   If the model is retrained, regenerate the player assignments and
    cluster centers together. Do not combine outputs from different
    model versions.
-   The dashboard validation script checks that the nearest centroid for
    each player matches the player's original cluster assignment.

------------------------------------------------------------------------

## Data and Interpretation Considerations

### Data redistribution

The original player statistics are retrieved from an external data
source. Before publishing or redistributing raw source files, review the
applicable source terms, licensing, and attribution requirements.

The `.gitignore` file may exclude raw data and other files that should
not be committed. However, the processed player and cluster-center CSV
files required by the dashboard must be available wherever the dashboard
is hosted.

### Statistical interpretation

This project is intended to explore statistical similarities among
players, not to rank players or assign definitive roles. Box-score
statistics provide only one view of basketball performance. Film,
tracking data, team context, opponent quality, lineup responsibilities,
and other information could provide additional context that is not
captured by this model.

### Season-specific results

The model describes the eligible players in the 2025-26 dataset.
Archetype profiles, cluster sizes, and player assignments may change
when additional seasons or different eligibility criteria are
introduced.

------------------------------------------------------------------------

## Future Improvements

Potential extensions include:

-   Add player-versus-player comparisons within the dashboard.
-   Add filters for position group and other player characteristics.
-   Build an archetype explorer that allows users to inspect each
    cluster's statistical profile and representative players.
-   Compare player archetypes across multiple college seasons.
-   Explore comparisons between college player profiles and WNBA
    statistical profiles, with appropriate adjustments for differences
    in competition level and statistical context.
-   Incorporate additional data, such as play-by-play or player-tracking
    metrics, to capture aspects of performance not represented by
    traditional box-score statistics.
-   Evaluate alternative clustering algorithms and feature sets.

------------------------------------------------------------------------

## Acknowledgments

This project uses women's college basketball statistics from the ESPN
data ecosystem through the SportsDataverse data workflow, along with
open-source Python libraries for data analysis, machine learning, and
application development.

Key technologies:

-   [Python](https://www.python.org/)
-   [Pandas](https://pandas.pydata.org/)
-   [NumPy](https://numpy.org/)
-   [scikit-learn](https://scikit-learn.org/)
-   [Matplotlib](https://matplotlib.org/)
-   [Seaborn](https://seaborn.pydata.org/)
-   [Plotly](https://plotly.com/python/)
-   [Streamlit](https://streamlit.io/)
-   [Jupyter](https://jupyter.org/)
-   [SportsDataverse](https://sportsdataverse.org/)

------------------------------------------------------------------------
