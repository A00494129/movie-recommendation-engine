"""
==============================================================================
Movie Recommendation Engine
==============================================================================
Author: Binziya Siddik
Course: Data Mining - Winter 2025
Professor: Sreejata
Assignment: Problem 2 - Recommendation Engine

Description:
    A content-based movie recommendation engine that uses genre similarity
    to suggest movies. Uses the MovieLens 100k dataset
    (https://grouplens.org/datasets/movielens/100k/), specifically u.item.

Algorithm:
    Content-Based Filtering using Cosine Similarity on genre features.
    1. Load movie data from the u.item file
    2. Convert genres into dummy/indicator variables using get_dummies()
    3. Compute cosine similarity between all movies based on genre vectors
    4. For a given set of input movies (up to 5), find the top 10 most
       similar movies across all inputs

What this engine DOES:
    - Accepts up to 5 movie titles as input
    - Suggests up to 10 movies based on genre cosine similarity
    - Explains WHY each movie is recommended (shared genres)
    - Handles partial/fuzzy title matching

What this engine DOES NOT do:
    - Does not use collaborative filtering or user rating data
    - Does not use deep learning or neural networks
    - Does not personalize for a specific user profile

Assumptions:
    - Genre similarity is a strong indicator of movie preference
    - The u.item file uses '|' as delimiter with ISO-8859-1 encoding
    - Internet connection is available for initial dataset download

Usage:
    python Binziya_Siddik_Recommendation_Engine.py
==============================================================================
"""

# ==============================================================================
# Step 1: Setup — Import necessary libraries
# ==============================================================================
import os
import sys
import urllib.request
import zipfile
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


# ==============================================================================
# CONFIGURATION
# ==============================================================================

# URL for the MovieLens 100k dataset
MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

# Directory to store the dataset
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml-100k")

# Maximum number of input movies and output recommendations
MAX_INPUT_MOVIES = 5
MAX_RECOMMENDATIONS = 10

# Genre column names from the MovieLens 100k u.item file
GENRE_COLUMNS = [
    "unknown", "Action", "Adventure", "Animation", "Children's",
    "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
    "Film-Noir", "Horror", "Musical", "Mystery", "Romance",
    "Sci-Fi", "Thriller", "War", "Western"
]


# ==============================================================================
# Step 2: Data Loading
# ==============================================================================

def download_dataset():
    """
    Downloads and extracts the MovieLens 100k dataset if not already present.

    Returns:
        str: Path to the extracted dataset directory.
    """
    zip_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml-100k.zip")

    if os.path.exists(DATA_DIR) and os.path.isdir(DATA_DIR):
        print("[INFO] MovieLens 100k dataset already exists. Skipping download.")
        return DATA_DIR

    print("[INFO] Downloading MovieLens 100k dataset...")
    try:
        urllib.request.urlretrieve(MOVIELENS_URL, zip_path)
        print("[INFO] Download complete. Extracting...")

        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(os.path.dirname(os.path.abspath(__file__)))

        os.remove(zip_path)
        print("[INFO] Dataset extracted successfully.")
    except Exception as e:
        print(f"[ERROR] Failed to download dataset: {e}")
        sys.exit(1)

    return DATA_DIR


def load_movies(data_dir):
    """
    Loads movie data from the u.item file into a pandas DataFrame.

    The u.item file contains movie information including:
    - Movie ID, Title, Release Date, Video Release Date, IMDb URL
    - 19 binary genre columns

    Args:
        data_dir (str): Path to the MovieLens dataset directory.

    Returns:
        pd.DataFrame: DataFrame with movie_id, title, and a combined Genres column.
    """
    item_file = os.path.join(data_dir, "u.item")

    # Column names for the u.item file
    columns = ["movie_id", "title", "release_date", "video_release_date",
                "imdb_url"] + GENRE_COLUMNS

    # Load CSV with '|' separator and ISO-8859-1 encoding
    movies = pd.read_csv(
        item_file,
        sep='|',
        names=columns,
        encoding='ISO-8859-1',
        header=None
    )

    # Build a combined 'Genres' string column from the binary genre columns
    # e.g. "Action|Adventure|Sci-Fi" for a movie in those genres
    def get_genres_string(row):
        return '|'.join([g for g in GENRE_COLUMNS if row[g] == 1])

    movies['Genres'] = movies.apply(get_genres_string, axis=1)

    print(f"[INFO] Loaded {len(movies)} movies from u.item.")
    return movies


# ==============================================================================
# Step 3: Data Preprocessing — Convert genres to dummy variables
# ==============================================================================

def preprocess_genres(movies):
    """
    Converts the 'Genres' column into dummy/indicator variables using
    pandas str.get_dummies(sep='|') method, creating a bag-of-words
    representation for genres.

    Args:
        movies (pd.DataFrame): Movie data with 'Genres' column.

    Returns:
        pd.DataFrame: Dummy-encoded genre matrix.
    """
    # Use str.get_dummies to convert genres into binary indicator variables
    genre_dummies = movies['Genres'].str.get_dummies(sep='|')

    print(f"[INFO] Created genre dummy matrix: {genre_dummies.shape}")
    return genre_dummies


# ==============================================================================
# Step 4: Similarity Computation — Cosine similarity on genre features
# ==============================================================================

def compute_similarity(genre_dummies):
    """
    Computes pairwise cosine similarity between all movies based on
    their genre dummy variables.

    Cosine Similarity: sim(A, B) = (A · B) / (||A|| * ||B||)

    Args:
        genre_dummies (pd.DataFrame): Dummy-encoded genre features.

    Returns:
        np.ndarray: Similarity matrix of shape (num_movies, num_movies).
    """
    similarity_matrix = cosine_similarity(genre_dummies.values)
    print(f"[INFO] Computed cosine similarity matrix: {similarity_matrix.shape}")
    return similarity_matrix


# ==============================================================================
# Step 5: Recommendation Function
# ==============================================================================

def find_movie_indices(movies, input_titles):
    """
    Finds movie indices matching the input titles using fuzzy matching.
    Case-insensitive substring matching for convenience.

    Args:
        movies (pd.DataFrame): Movie data.
        input_titles (list): List of movie title strings.

    Returns:
        list: List of tuples (movie_index, matched_title).
    """
    matched = []
    titles_lower = movies['title'].str.lower()

    for query in input_titles:
        query_clean = query.strip().lower()
        if not query_clean:
            continue

        # Substring match
        mask = titles_lower.str.contains(query_clean, na=False)
        matches = movies[mask]

        if len(matches) == 0:
            print(f"  [WARNING] No match found for '{query}'. Skipping.")
        elif len(matches) == 1:
            idx = matches.index[0]
            print(f"  [MATCH] '{query}' -> {movies.loc[idx, 'title']}")
            matched.append((idx, movies.loc[idx, 'title']))
        else:
            # Multiple matches — pick the shortest title (closest match)
            best = matches.loc[matches['title'].str.len().idxmin()]
            idx = best.name
            print(f"  [MATCH] '{query}' -> {movies.loc[idx, 'title']} "
                  f"(best of {len(matches)} matches)")
            matched.append((idx, movies.loc[idx, 'title']))

    return matched


def get_movie_genres(movies, movie_idx):
    """
    Returns the list of genres for a given movie.

    Args:
        movies (pd.DataFrame): Movie data.
        movie_idx (int): Index of the movie.

    Returns:
        list: Genre names.
    """
    genres_str = movies.loc[movie_idx, 'Genres']
    return genres_str.split('|') if genres_str else []


def generate_explanation(movies, input_indices, rec_idx):
    """
    Generates a human-readable explanation for why a movie was recommended.
    Lists the shared genres between the recommended movie and input movies.

    Args:
        movies (pd.DataFrame): Movie data.
        input_indices (list): List of (index, title) tuples for input movies.
        rec_idx (int): Index of the recommended movie.

    Returns:
        str: Explanation string.
    """
    rec_genres = set(get_movie_genres(movies, rec_idx))
    all_shared = set()
    related_movies = []

    for inp_idx, inp_title in input_indices:
        inp_genres = set(get_movie_genres(movies, inp_idx))
        shared = rec_genres & inp_genres
        if shared:
            all_shared |= shared
            related_movies.append(inp_title)

    if all_shared:
        genre_str = ", ".join(sorted(all_shared))
        if len(related_movies) == 1:
            return f"Shares genres ({genre_str}) with {related_movies[0]}"
        else:
            return f"Shares genres ({genre_str}) with your selected movies"

    return "Similar overall genre profile to your selected movies"


def recommend_movies(movies, similarity_matrix, input_titles,
                     max_recommendations=MAX_RECOMMENDATIONS):
    """
    Takes a set of movie titles as input and returns the top similar movies
    (excluding the input movies themselves).

    For each candidate movie, computes the average cosine similarity across
    all input movies, then returns the top N results.

    Args:
        movies (pd.DataFrame): Movie data.
        similarity_matrix (np.ndarray): Cosine similarity matrix.
        input_titles (list): List of movie title strings.
        max_recommendations (int): Max number of recommendations.

    Returns:
        list: List of dicts with 'title', 'score', and 'explanation'.
    """
    print("\n" + "=" * 60)
    print("FINDING MATCHES FOR YOUR INPUT MOVIES")
    print("=" * 60)

    # Find matching movie indices
    matched = find_movie_indices(movies, input_titles)

    if not matched:
        print("\n[ERROR] No valid movies found. Please check your input.")
        return []

    input_idx_set = set(idx for idx, _ in matched)

    # Compute average similarity score for each candidate
    print("\n[INFO] Computing recommendations...")
    num_movies = len(movies)
    scores = []

    for candidate_idx in range(num_movies):
        if candidate_idx in input_idx_set:
            continue  # Skip input movies

        # Average cosine similarity across all input movies
        sim_scores = [similarity_matrix[candidate_idx][idx]
                      for idx, _ in matched]
        avg_score = np.mean(sim_scores)

        scores.append((candidate_idx, avg_score))

    # Sort by score descending, take top N
    scores.sort(key=lambda x: x[1], reverse=True)
    top_recommendations = scores[:max_recommendations]

    # Build results with explanations
    results = []
    for candidate_idx, score in top_recommendations:
        explanation = generate_explanation(movies, matched, candidate_idx)
        results.append({
            "title": movies.loc[candidate_idx, "title"],
            "score": round(score, 4),
            "explanation": explanation
        })

    return results


# ==============================================================================
# Display & User Interface
# ==============================================================================

def display_recommendations(recommendations):
    """
    Displays recommendations in a formatted list with explanations.

    Args:
        recommendations (list): List of recommendation dicts.
    """
    if not recommendations:
        print("\nNo recommendations could be generated.")
        return

    print("\n" + "=" * 70)
    print(f"  TOP {len(recommendations)} MOVIE RECOMMENDATIONS")
    print("=" * 70)

    for i, rec in enumerate(recommendations, 1):
        print(f"\n  {i:>2}. {rec['title']}")
        print(f"      Similarity Score: {rec['score']:.4f}")
        print(f"      Why?  {rec['explanation']}")

    print("\n" + "=" * 70)


def get_user_input():
    """
    Prompts the user to enter up to 5 movie titles interactively.

    Returns:
        list: List of movie title strings.
    """
    print(f"\nEnter up to {MAX_INPUT_MOVIES} movie titles (one per line).")
    print("Press Enter on an empty line when done.\n")

    titles = []
    for i in range(MAX_INPUT_MOVIES):
        title = input(f"  Movie {i + 1}: ").strip()
        if not title:
            break
        titles.append(title)

    if not titles:
        print("\n[WARNING] No movies entered.")

    return titles


# ==============================================================================
# Step 6: Testing & Main Execution
# ==============================================================================

def main():
    """
    Main entry point for the Movie Recommendation Engine.

    Workflow:
        1. Download/load the MovieLens 100k dataset (u.item)
        2. Preprocess genres using str.get_dummies(sep='|')
        3. Compute cosine similarity matrix on genre features
        4. Interactive loop: accept movie titles, return recommendations
    """
    print("=" * 60)
    print("  MOVIE RECOMMENDATION ENGINE")
    print("  by Binziya Siddik")
    print("=" * 60)

    # Step 1: Download and load data
    data_dir = download_dataset()
    movies = load_movies(data_dir)

    # Step 2: Preprocess genres into dummy variables
    print("\n[INFO] Preprocessing genre data...")
    genre_dummies = preprocess_genres(movies)

    # Step 3: Compute cosine similarity matrix
    print("\n[INFO] Computing cosine similarity matrix...")
    similarity_matrix = compute_similarity(genre_dummies)

    print("\n[INFO] Engine ready!")

    # Step 4: Interactive recommendation loop
    while True:
        print("\n" + "-" * 60)
        print("OPTIONS:")
        print("  1. Enter movie titles for recommendations")
        print("  2. Exit")
        print("-" * 60)

        choice = input("\nYour choice (1-2): ").strip()

        if choice == "1":
            titles = get_user_input()
            if titles:
                results = recommend_movies(
                    movies, similarity_matrix, titles
                )
                display_recommendations(results)

        elif choice == "2":
            print("\nThank you for using the Movie Recommendation Engine!")
            print("Goodbye!")
            break

        else:
            print("\n[WARNING] Invalid choice. Please enter 1 or 2.")


if __name__ == "__main__":
    main()
