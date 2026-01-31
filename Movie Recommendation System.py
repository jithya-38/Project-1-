# Movie Recommendation System
# Using Collaborative Filtering (User-based)

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from sklearn.metrics import mean_squared_error
from math import sqrt

# Step 1: Load the Dataset
# Download dataset from https://grouplens.org/datasets/movielens/100k/
# Files: ml-100k ,  u.data, u.item, u.user

ratings_cols = ['user_id', 'movie_id', 'rating', 'timestamp']
ratings = pd.read_csv('ml-100k/u.data', sep='\t', names=ratings_cols, encoding='latin-1')


movie_cols = ['movie_id', 'title', 'release_date', 'video_release_date', 'IMDb_URL', 'unknown', 'Action', 'Adventure', 'Animation', "Children's", 'Comedy', 'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror', 'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western']
movies = pd.read_csv('ml-100k/u.item', sep='|', header=None, names=movie_cols, usecols=[0, 1], encoding='latin-1')

# Merge ratings and movie titles
data = pd.merge(ratings, movies, on='movie_id')

print("Dataset Loaded Successfully ✅")
print("Sample Data:\n", data.head())

# Step 2: Create User-Item Matrix
user_movie_matrix = data.pivot_table(index='user_id', columns='title', values='rating')

# Step 3: Fill missing values with 0 (or NaN for other methods)
user_movie_matrix_filled = user_movie_matrix.fillna(0)

# Step 4: Compute Similarity between Users
user_similarity = cosine_similarity(user_movie_matrix_filled)
user_similarity_df = pd.DataFrame(user_similarity, index=user_movie_matrix.index, columns=user_movie_matrix.index)

print("\nUser Similarity Matrix (sample):")
print(user_similarity_df.head())

# Step 5: Make Recommendations
def recommend_movies(user_id, num_recommendations=5):
    # Get the user's ratings
    user_ratings = user_movie_matrix.loc[user_id]
    unseen_movies = user_ratings[user_ratings.isna()].index
    
    # Compute weighted average score for unseen movies
    sim_scores = user_similarity_df[user_id]
    weighted_scores = user_movie_matrix_filled.T.dot(sim_scores) / sim_scores.sum()
    
    # Sort by predicted rating
    recommendations = weighted_scores.loc[unseen_movies].sort_values(ascending=False).head(num_recommendations)
    
    print(f"\n🎥 Recommended Movies for User {user_id}:\n")
    for i, movie in enumerate(recommendations.index, 1):
        print(f"{i}. {movie}")

# Step 6: Example Recommendation
recommend_movies(user_id=1, num_recommendations=5)

# Step 7 (Optional): Evaluate Model (Simple RMSE for demonstration)
def calculate_rmse():
    actual = user_movie_matrix.fillna(0).values.flatten()
    predicted = user_movie_matrix_filled.values.flatten()
    rmse = sqrt(mean_squared_error(actual, predicted))
    print(f"\nModel RMSE: {rmse:.3f}")

calculate_rmse()