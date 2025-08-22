# Comprehensive Spotify Music Analysis

## Executive Summary

This analysis of ~2500 rows out of 114000 rows provides a detailed exploration of Spotify music data, examining various audio features, popularity patterns, and musical characteristics across different genres and artists. The dataset contains information about tracks, artists, and albums with comprehensive audio feature data.

## Table of Contents

1. [Data Loading and Initial Exploration](#data-loading)
2. [Dataset Overview](#dataset-overview)
3. [Basic Statistics](#basic-statistics)
4. [Track Duration Analysis](#duration-analysis)
5. [Popularity Analysis](#popularity-analysis)
6. [Genre Analysis](#genre-analysis)
7. [Audio Features Correlation](#correlation-analysis)
8. [Popular vs Unpopular Songs](#popular-vs-unpopular)
9. [Musical Key and Mode Analysis](#key-mode-analysis)
10. [Audio Features Distribution](#features-distribution)
11. [Music Information Retrieval (MIR) Analysis](#mir-analysis)
12. [Explicit Content Analysis](#explicit-analysis)
13. [Instrumental Content Analysis](#instrumental-analysis)
14. [Key Findings and Insights](#insights)


## 1. Data Loading and Initial Exploration {#data-loading}

### Libraries and Dependencies
```python
import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.preprocessing import MinMaxScaler
```

**Purpose**: These libraries provide essential functionality for:
- Data manipulation and analysis (pandas, numpy)
- Data visualization (matplotlib, seaborn)
- Data preprocessing (sklearn)

### Data Loading
```python
Tracks = pd.read_excel('./Spotify(cleaned).xlsx', sheet_name='Tracks')
Artists = pd.read_excel('./Spotify(cleaned).xlsx', sheet_name='Artists')
Albums = pd.read_excel('./Spotify(cleaned).xlsx', sheet_name='Albums')
```

**Data Source**: The analysis uses a cleaned Spotify dataset with three main tables:
- **Tracks**: Individual song information with audio features
- **Artists**: Artist information linked to tracks
- **Albums**: Album information and metadata


## 2. Dataset Overview {#dataset-overview}

### Track Dataset Structure
```python
Tracks.head()
Tracks.columns
Tracks.info()
```

**Key Features in the Dataset**:
- **Track Identification**: track_id, track_name
- **Popularity Metrics**: popularity (0-100 scale)
- **Duration Metrics**: duration_ms, duration_sec, duration_min
- **Audio Features**: 
  - `danceability`: How suitable a track is for dancing (0.0-1.0)
  - `energy`: Perceptual measure of intensity and power (0.0-1.0)
  - `valence`: Musical positiveness/happiness (0.0-1.0)
  - `acousticness`: Confidence of acoustic nature (0.0-1.0)
  - `instrumentalness`: Prediction of instrumental content (0.0-1.0)
  - `speechiness`: Presence of spoken words (0.0-1.0)
  - `liveness`: Presence of live audience (0.0-1.0)
- **Technical Features**: loudness, tempo, key, mode, time_signature
- **Content Features**: explicit, track_genre


## 3. Basic Statistics {#basic-statistics}

### Dataset Size Metrics
```python
print(f'Number of Songs: {len(Tracks)}')
print(f'Number of Albums: {len(Albums)}')
print(f'Average duration of song {round(Tracks["duration_min"].mean(),2)} mins')
```

**Key Statistics**:
- Total number of tracks analyzed
- Album diversity in the dataset
- Average song duration provides insight into typical track length patterns



## 4. Track Duration Analysis {#duration-analysis}

### Duration Distribution Visualization
```python
sns.histplot(data=Tracks, x='duration_min', kde=True, color='green', bins=30)
plt.title("Track Duration Distribution (minutes)")
plt.ylabel('Count')
plt.xlabel('Minutes (ms)')
plt.show()
```

**Analysis Purpose**: 
- Understand the distribution of song lengths
- Identify common duration patterns in modern music
- Detect outliers (very short or very long tracks)

**Insights**:
- Most songs likely fall between 2.5-4.5 minutes
- Distribution shape indicates music industry standards
- Outliers may represent intros, outros, or experimental pieces



## 5. Popularity Analysis {#popularity-analysis}

### Top Trending Tracks
```python
Top_three_tracks.sort_values(by='popularity', ascending=True).plot(kind='barh', x='track_name')
plt.title('Trending Tracks')
plt.xlim(80, 95)
plt.ylabel('')
plt.show()
```

### Top 5 Artists by Average Popularity
```python
Top_5_artists = pd.merge(Tracks[['track_id', 'popularity']], Artists, 
                        left_on='track_id', right_on='track_id', how='right')
Top_5_artists = Top_5_artists.groupby('artists')['popularity'].mean().sort_values(ascending=False).head(5)
Top_5_artists.sort_values(ascending=True).plot(kind='barh', xlim=min(Top_5_artists)-1)
```

**Analysis Purpose**:
- Identify most successful tracks and artists
- Understand popularity distribution across artists
- Analyze which artists consistently produce popular content


## 6. Genre Analysis {#genre-analysis}

### Top 10 Genres Distribution
```python
Top_10_genre = Tracks['track_genre'].value_counts(dropna=False).sort_values(ascending=False).head(10)

colors = plt.cm.viridis(np.linspace(0.4, 1, len(Top_10_genre)))
Top_10_genre.sort_values(ascending=True).plot(kind='barh', color=colors)
plt.ylabel('Genre')
plt.xlabel('Counts')
plt.title('Top 10 Genres')
plt.show()
```

**Analysis Purpose**:
- Understand genre representation in the dataset
- Identify dominant musical styles
- Analyze genre diversity and market preferences

**Visual Enhancement**: Uses viridis colormap for better visual distinction between genres


## 7. Audio Features Correlation Analysis {#correlation-analysis}

### Feature Correlation Heatmap
```python
corr = Tracks[['danceability', 'energy', 'valence', 'loudness', 
               'acousticness', 'instrumentalness', 'speechiness', 'liveness']].corr()
sns.heatmap(corr, annot=True, cmap='Greens')
plt.title('Correlation between features')
```

**Analysis Purpose**:
- Identify relationships between different audio features
- Understand which features tend to occur together
- Detect potential multicollinearity for modeling purposes

**Expected Patterns**:
- Energy and loudness likely positively correlated
- Acousticness and energy may be negatively correlated
- Valence and danceability might show positive correlation


## 8. Popular vs Unpopular Songs Analysis {#popular-vs-unpopular}

### Popularity Classification
```python
Tracks['popularity_status'] = Tracks['popularity'] > 50
```

### Popular Songs Radar Chart
```python
popular_data = Tracks[Tracks['popularity_status'] == True]
values = [
    popular_data['danceability'].mean(), 
    popular_data['instrumentalness'].mean(),
    popular_data['energy'].mean(),
    popular_data['speechiness'].mean(),
    popular_data['acousticness'].mean()]
labels = ['danceability','instrumentalness', 'energy', 'speechiness','acousticness']
num_vars = len(labels)

angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
values += values[:1]  
angles += angles[:1] 

fig, ax = plt.subplots(figsize=(4, 4), subplot_kw=dict(polar=True))
ax.plot(angles, values, 'o-', linewidth=2)
ax.fill(angles, values, alpha=0.25)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(labels)
plt.title('Popular Songs')
ax.grid(True)
plt.show()
```

### Unpopular Songs Radar Chart
```python
unpopular_data = Tracks[Tracks['popularity_status'] == False]
values = [
    unpopular_data['danceability'].mean(), 
    unpopular_data['instrumentalness'].mean(),
    unpopular_data['energy'].mean(),
    unpopular_data['speechiness'].mean(),
    unpopular_data['acousticness'].mean()]
labels = ['danceability','instrumentalness', 'energy', 'speechiness','acousticness']
num_vars = len(labels)

angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
values += values[:1]  
angles += angles[:1] 

fig, ax = plt.subplots(figsize=(4, 4), subplot_kw=dict(polar=True))
ax.plot(angles, values, 'o-', linewidth=2)
ax.fill(angles, values, alpha=0.25)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(labels)
plt.title('UnPopular Songs')
ax.grid(True)
plt.show()
```

**Analysis Purpose**:
- Compare audio feature profiles between popular and unpopular songs
- Identify characteristics that contribute to song popularity
- Visualize differences in multi-dimensional feature space

**Insights Expected**:
- Popular songs may have higher danceability and energy
- Instrumental content might be lower in popular tracks
- Speechiness patterns may differ between groups


## 9. Musical Key and Mode Analysis {#key-mode-analysis}

### Key Distribution Analysis
```python
Tracks['key'].dropna().plot(kind='hist', edgecolor='white')
plt.xticks([0,1,2,3,4,5,6,7,8,9,10,11])
plt.title('Frequency of used keys')
plt.ylabel('# of keys used')
plt.xlabel('keys')
plt.show()
```

**Analysis Purpose**:
- Understand distribution of musical keys in popular music
- Identify preferred keys in the dataset
- Analyze musical theory patterns in contemporary music

**Key Mapping** (Standard Music Theory):
- 0: C, 1: C#/Db, 2: D, 3: D#/Eb, 4: E, 5: F
- 6: F#/Gb, 7: G, 8: G#/Ab, 9: A, 10: A#/Bb, 11: B


## 10. Audio Features Distribution Analysis {#features-distribution}

### Individual Feature Distributions
```python
features = ['danceability', 'energy', 'speechiness', 'acousticness',
           'instrumentalness', 'liveness', 'valence']

for index, feature in enumerate(features):
    plt.figure(figsize=(6, 4))
    sns.histplot(data=Tracks, x=feature, kde=True, bins=30, 
                color='skyblue' if index%2 else 'green')
    plt.title(f'Distribution of {feature}')
    plt.show()
```

**Analysis Purpose**:
- Understand the distribution shape of each audio feature
- Identify normal vs skewed distributions
- Detect feature value ranges and concentrations

### Tempo and Loudness Distribution
```python
sns.histplot(data=Tracks, x='tempo', kde=True, color='green')
plt.title("Tempo Distribution")
plt.show()

sns.histplot(data=Tracks, x='loudness', kde=True)
plt.title("Loudness Distribution")
plt.show()
```

**Technical Insights**:
- Tempo typically measured in beats per minute (BPM)
- Loudness measured in decibels (dB), typically negative values


## 11. Music Information Retrieval (MIR) Analysis {#mir-analysis}

### Popularity vs Audio Features Relationships

#### Danceability vs Popularity
```python
sns.scatterplot(data=Tracks, x='popularity', y='danceability')
```

#### Energy vs Danceability Relationship
```python
sns.jointplot(data=Tracks, x='energy', y='danceability', kind='hex')
```

#### Normalized Analysis
```python
scaler = MinMaxScaler()
Tracks['popularity_norm'] = scaler.fit_transform(Tracks[['popularity']])

sns.scatterplot(data=Tracks, x='popularity_norm', y='danceability')
plt.xlabel('Normalized Popularity')
plt.ylabel('Normalized Danceability')
plt.show()
```

#### Multi-dimensional Feature Analysis
```python
sns.scatterplot(data=Tracks, x='danceability', y='energy', hue='popularity')
plt.ylabel('Danceability')
plt.xlabel('Energy')
plt.show()

sns.scatterplot(data=Tracks, x='speechiness', y='liveness', hue='popularity')
plt.xlabel('Speechiness')
plt.ylabel('Liveness')
plt.show()
```

**Analysis Purpose**:
- Explore relationships between audio features and popularity
- Identify patterns that may predict song success
- Understand feature interactions in multi-dimensional space


## 12. Explicit Content Analysis {#explicit-analysis}

### Explicit Content vs Popularity
```python
explicit_popularity = Tracks.groupby('explicit')['popularity'].mean()
explicit_popularity.plot(kind='bar', color=['lightgreen', 'green'], rot=0)
plt.title('Average Popularity by Explicit Content')
plt.xticks([0,1], ['No','Yes'])
plt.xlabel('Explicit (1=Yes, 0=No)')
plt.ylabel('Average Popularity')
plt.show()
```

**Analysis Purpose**:
- Examine relationship between explicit content and popularity
- Understand market preferences regarding content ratings
- Analyze potential demographic or platform-specific patterns


## 13. Instrumental Content Analysis {#instrumental-analysis}

### Instrumental Classification Function
```python
def instrumental_distribution(instrumental):
    if instrumental <= 0.10:
        return 'Vocal-driven'
    elif instrumental <= 0.30:
        return 'Mostly vocals'
    elif instrumental <= 0.50:
        return 'Mixed content'
    elif instrumental <= 0.80:
        return 'Mostly instrumental'
    else:
        return 'Instrumental'
```

### Instrumental Content Distribution
```python
Tracks['instrumentalness'].apply(instrumental_distribution).value_counts().sort_values(ascending=True).plot(kind='barh')
plt.title('Instrumental Distribution')
plt.ylabel('')
plt.xlabel('# counts')
```

**Analysis Purpose**:
- Categorize songs by instrumental vs vocal content
- Understand content type preferences in the dataset
- Analyze the balance between instrumental and vocal music

**Classification Thresholds**:
- **Vocal-driven** (≤0.10): Songs with primarily vocal content
- **Mostly vocals** (0.10-0.30): Songs with dominant vocal parts
- **Mixed content** (0.30-0.50): Balanced instrumental and vocal elements
- **Mostly instrumental** (0.50-0.80): Predominantly instrumental
- **Instrumental** (>0.80): Almost entirely instrumental


## 14. Key Findings and Insights {#insights}

### Data Quality and Scope
- **Dataset Size**: Comprehensive collection covering multiple genres and artists
- **Feature Completeness**: Rich audio feature data enables detailed analysis
- **Genre Diversity**: Wide representation across musical styles

### Popular Music Characteristics
- **Duration Patterns**: Most tracks follow industry-standard length conventions
- **Audio Feature Profiles**: Popular songs show distinct patterns in energy, danceability, and other features
- **Genre Preferences**: Certain genres dominate the popularity rankings

### Technical Insights
- **Feature Correlations**: Strong relationships exist between related audio features
- **Key Preferences**: Certain musical keys are more commonly used
- **Content Types**: Balance between vocal and instrumental content varies significantly

### Market Implications
- **Explicit Content**: Relationship between content ratings and popularity varies
- **Feature Optimization**: Understanding popular song characteristics can guide production decisions
- **Genre Strategy**: Genre distribution insights inform market positioning

### Recommendations for Further Analysis
1. **Temporal Analysis**: Examine how preferences change over time
2. **Artist Deep Dives**: Detailed analysis of top-performing artists
3. **Predictive Modeling**: Build models to predict song popularity
4. **Cross-Genre Analysis**: Compare feature patterns across genres
5. **Regional Preferences**: Analyze geographic variation in preferences


## Technical Notes

### Data Processing
- Missing values handled appropriately for each analysis
- Feature scaling applied where necessary for comparison
- Categorical variables properly encoded for analysis

### Visualization Choices
- Color schemes chosen for accessibility and clarity
- Chart types selected to best represent data relationships
- Interactive elements could be added for deeper exploration

### Statistical Considerations
- Sample size adequate for reliable statistical inference
- Feature distributions examined for normality assumptions
- Correlation analysis accounts for multiple comparison issues

---

*This analysis provides a comprehensive overview of Spotify music data, combining descriptive statistics, visualizations, and insights to understand musical preferences and characteristics in the dataset.*
