# Movie Recommendation Engine

**Author:** Binziya Siddik  
**Course:** Data Mining - Winter 2025  
**Professor:** Sreejata  
**Assignment:** Problem 2 - Recommendation Engine

---

## Overview

A content-based movie recommendation engine built using the [MovieLens 100k](https://grouplens.org/datasets/movielens/100k/) dataset (`u.item` file). Given a set of up to **5 movies** as input, the engine suggests up to **10 similar movies** and explains **why** each movie is being recommended.

---

## What It Does

- Accepts up to **5 movie titles** as input from the user
- Suggests up to **10 movies** ranked by genre similarity score
- **Explains why** each movie is recommended by listing shared genres (Bonus feature)
- Supports **fuzzy/partial title matching** (e.g., typing "toy story" matches "Toy Story (1995)")
- **Auto-downloads** the MovieLens 100k dataset on first run if not already present
- Provides an interactive command-line interface with 2 options: get recommendations or exit

## What It Does NOT Do

- Does not use collaborative filtering (no user rating data is used for recommendations)
- Does not use deep learning, neural networks, or matrix factorization
- Does not consider temporal patterns (e.g., when movies were released or rated)
- Does not personalize recommendations for a specific user's rating history
- Does not account for movie popularity or trending status

---

## Algorithm

The engine uses **Content-Based Filtering** with **Cosine Similarity** on genre features.

### Step-by-Step:

1. **Data Loading**: Load the `u.item` file from MovieLens 100k into a pandas DataFrame. Each movie has 19 binary genre columns (Action, Comedy, Drama, etc.).

2. **Data Preprocessing**: Convert genres into dummy/indicator variables using `pandas` `str.get_dummies(sep='|')`, creating a bag-of-words representation where each movie is a 19-dimensional binary vector.

3. **Similarity Computation**: Compute pairwise cosine similarity between all movies using `sklearn.metrics.pairwise.cosine_similarity`. The cosine similarity formula is:
   ```
   sim(A, B) = (A · B) / (||A|| × ||B||)
   ```
   Movies with identical genre profiles get a score of 1.0; completely different genres get 0.0.

4. **Recommendation**: For each candidate movie (excluding input movies), compute the average cosine similarity across all input movies. Return the top 10 highest-scoring movies.

5. **Explainability (Bonus)**: For each recommendation, identify and display the genres shared with the input movies, explaining why the recommendation was made.

### Assumptions

- Genre similarity is a reliable indicator of movie preference
- The MovieLens 100k dataset is representative of general movie preferences
- The `u.item` file uses `|` as a delimiter with `ISO-8859-1` encoding
- An internet connection is available for the initial dataset download
- Input movies are excluded from recommendations (you wouldn't want to be recommended a movie you already know)

---

## Setup & Installation

### Prerequisites

- **Python 3.7** or higher
- **pip** (Python package manager)

### Install Dependencies

```bash
pip install pandas numpy scikit-learn
```

| Library | Purpose |
|---------|---------|
| `pandas` | Data loading and preprocessing |
| `numpy` | Numerical operations |
| `scikit-learn` | Cosine similarity computation |

No additional setup or API keys are required. The dataset is downloaded automatically on first run.

---

## How to Run

```bash
python3 Binziya_Siddik_Recommendation_Engine.py
```

On launch, the engine will:
1. Download the MovieLens 100k dataset (first run only)
2. Load 1,682 movies from `u.item`
3. Preprocess genres and compute the similarity matrix
4. Present an interactive menu

### Menu Options

```
OPTIONS:
  1. Enter movie titles for recommendations
  2. Exit
```

- **Option 1**: Enter up to 5 movie titles (one per line). Press Enter on an empty line when done. The engine will display the top 10 recommendations with similarity scores and explanations.
- **Option 2**: Exit the program.

---

## Sample Test Cases & Output

### Test Case 1: Single Movie — "Titanic"

**Input:**
```
Movie 1: Titanic
Movie 2: (press Enter)
```

**Output:**
```
FINDING MATCHES FOR YOUR INPUT MOVIES
  [MATCH] 'Titanic' -> Titanic (1997)

  TOP 10 MOVIE RECOMMENDATIONS

   1. Legends of the Fall (1994)
      Similarity Score: 1.0000
      Why?  Shares genres (Drama, Romance, War) with Titanic (1997)

   2. Doctor Zhivago (1965)
      Similarity Score: 1.0000
      Why?  Shares genres (Drama, Romance, War) with Titanic (1997)
   ...
```

### Test Case 2: Multiple Movies — Action/Sci-Fi Fan

**Input:**
```
Movie 1: Star Wars
Movie 2: Toy Story
Movie 3: Godfather
Movie 4: (press Enter)
```

**Output:**
```
FINDING MATCHES FOR YOUR INPUT MOVIES
  [MATCH] 'Star Wars' -> Star Wars (1977)
  [MATCH] 'Toy Story' -> Toy Story (1995)
  [MATCH] 'Godfather' -> Godfather, The (1972) (best of 2 matches)

  TOP 10 MOVIE RECOMMENDATIONS

   1. Empire Strikes Back, The (1980)
      Similarity Score: 0.4614
      Why?  Shares genres (Action, Adventure, Drama, Romance, Sci-Fi, War) with your selected movies

   2. Best Men (1997)
      Similarity Score: 0.4594
      Why?  Shares genres (Action, Comedy, Crime, Drama) with your selected movies

   3. Batman Forever (1995)
      Similarity Score: 0.4377
      Why?  Shares genres (Action, Adventure, Comedy, Crime) with your selected movies

   4. Batman Returns (1992)
      Similarity Score: 0.4377
      Why?  Shares genres (Action, Adventure, Comedy, Crime) with your selected movies

   5. Batman (1989)
      Similarity Score: 0.4377
      Why?  Shares genres (Action, Adventure, Crime, Drama) with your selected movies

   6. Get Shorty (1995)
      Similarity Score: 0.4194
      Why?  Shares genres (Action, Comedy, Drama) with your selected movies

   7. Faster Pussycat! Kill! Kill! (1965)
      Similarity Score: 0.4194
      Why?  Shares genres (Action, Comedy, Drama) with your selected movies

   8. Godfather: Part II, The (1974)
      Similarity Score: 0.4194
      Why?  Shares genres (Action, Crime, Drama) with your selected movies

   9. Menace II Society (1993)
      Similarity Score: 0.4194
      Why?  Shares genres (Action, Crime, Drama) with your selected movies

  10. Dead Presidents (1995)
      Similarity Score: 0.4194
      Why?  Shares genres (Action, Crime, Drama) with your selected movies
```

### Test Case 3: Partial Title / Fuzzy Match

**Input:**
```
Movie 1: star war
```

**Output:**
```
  [MATCH] 'star war' -> Star Wars (1977) (best of 4 matches)
```
The engine handles partial matches and picks the closest (shortest) title.

### Test Case 4: Invalid Movie Title

**Input:**
```
Movie 1: xyznonexistent
```

**Output:**
```
  [WARNING] No match found for 'xyznonexistent'. Skipping.
  No recommendations could be generated.
```

---

## Project Structure

```
ElasticSearchP2B/
├── Binziya_Siddik_Recommendation_Engine.py   # Main recommendation engine
├── README.md                                  # This documentation file
└── ml-100k/                                   # Auto-downloaded dataset
    ├── u.item                                 # Movie metadata (1,682 movies)
    ├── u.data                                 # User ratings (100k ratings)
    └── ...                                    # Other dataset files
```
