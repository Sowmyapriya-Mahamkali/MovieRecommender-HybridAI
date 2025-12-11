import streamlit as st
import pickle
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

st.header('Personalized Movie Recommendations')

# =======================
# Load Data
# =======================
df_content = pd.read_csv('clean_content.csv')
df_user = pd.read_csv('ratings_title.csv')
df_user.rename(columns={'userId': 'user_id', 'movieId': 'movie_id'}, inplace=True)

# Load similarity matrix
content_similarity = pickle.load(open('movie_similarity_matrix.pkl', 'rb'))
df_content_sim = pd.DataFrame(
    content_similarity,
    index=df_content['title'],
    columns=df_content['title']
)

# =======================
# USER INPUT
# =======================
options = df_content['title'].tolist()
new_user_data = []

num_movies = st.number_input(
    "How many movies would you like to rate?",
    min_value=3,
    value=3,
    step=1
)

for i in range(int(num_movies)):
    movie = st.selectbox(
        f"Select Movie #{i+1}",
        options,
        key=f"movie_{i}"
    )

    rating = st.select_slider(
        f"Rate the movie #{i+1}",
        options=[0.5,1,1.5,2,2.5,3,3.5,4,4.5,5],
        key=f"rating_{i}"
    )

    new_user_data.append((movie, rating))


# =======================
# MAIN RECOMMENDER
# =======================
if st.button("Get Recommendations"):

    # Create new user id
    new_user_id = df_user['user_id'].max() + 1

    # Create new user's records
    new_rows = []
    for movie, rating in new_user_data:
        new_rows.append({
            "user_id": new_user_id,
            "movie_id": df_content.loc[df_content['title'] == movie, 'movie_id'].iloc[0],
            "rating": rating,
            "title": movie,
            "genres": df_content.loc[df_content['title'] == movie, 'genres'].iloc[0],
            "year": df_content.loc[df_content['title'] == movie, 'year'].iloc[0]
        })

    df_new_user = pd.DataFrame(new_rows)
    df_user_extended = pd.concat([df_user, df_new_user], ignore_index=True)

    # USER-ITEM MATRIX
    user_item = df_user_extended.pivot_table(
        values='rating',
        index='user_id',
        columns='title'
    )

    # NORMALIZE
    norm_user_item = user_item.subtract(user_item.mean(axis=1), axis=0)

    # USER SIMILARITY
    user_similarity = cosine_similarity(sparse.csr_matrix(norm_user_item.fillna(0)))
    df_user_sim = pd.DataFrame(user_similarity, index=user_item.index, columns=user_item.index)

    # =====================================================
    # FINAL FIXED CONTENT-BASED RECOMMENDER
    # =====================================================
    def get_content_similar_movies(user):
        df_cur = df_user_extended[df_user_extended['user_id'] == user]
        watched = df_cur['title'].values
        mean_rating = df_cur['rating'].mean()

        liked_movies = df_cur[df_cur['rating'] >= mean_rating]['title'].values

        if len(liked_movies) == 0:
            return pd.DataFrame()

        sim_df = pd.DataFrame()

        # Collect similarity rows for all liked movies
        for movie in liked_movies:
            sim_df = pd.concat([sim_df, df_content_sim[movie].drop(watched)])

        # Sum similarities per movie
        summed = sim_df.groupby(sim_df.index).sum()

        # Convert ALL columns → one final score
        summed_scores = summed.sum(axis=1).reset_index()
        summed_scores.columns = ['title', 'content_similarity']

        # Merge with metadata
        return pd.merge(
            df_content[['title', 'genres']],
            summed_scores,
            on='title',
            how='inner'
        )

    # =====================================================
    # USER-BASED CF
    # =====================================================
    def get_user_similar_movies(user, threshold):
        similar_users = df_user_sim[df_user_sim[user] > threshold][user].drop(user, errors='ignore')

        if similar_users.empty:
            return pd.DataFrame()

        sim_user_ratings = norm_user_item.loc[similar_users.index]
        seen_movies = norm_user_item.loc[user].dropna().index
        sim_user_ratings = sim_user_ratings.drop(columns=seen_movies, errors='ignore')

        movie_scores = {}

        for movie in sim_user_ratings.columns:
            numerator = 0
            denominator = 0

            for su in similar_users.index:
                val = sim_user_ratings.loc[su, movie]
                if not np.isnan(val):
                    numerator += similar_users[su] * val
                    denominator += similar_users[su]

            if denominator != 0:
                movie_scores[movie] = numerator / denominator

        if not movie_scores:
            return pd.DataFrame()

        df_scores = pd.DataFrame(list(movie_scores.items()), columns=['title', 'user_similarity'])

        return pd.merge(
            df_content[['title', 'genres', 'year']],
            df_scores,
            on='title'
        )

    # =====================================================
    # HYBRID
    # =====================================================
    def hybrid_recommender(user):
        content_df = get_content_similar_movies(user)
        user_df = get_user_similar_movies(user, 0.1)

        if content_df.empty or user_df.empty:
            return pd.DataFrame()

        merged = pd.merge(content_df, user_df, on=['title', 'genres'], how='inner')

        if merged.empty:
            return pd.DataFrame()

        merged['similarity_score'] = (
            merged['content_similarity'] + merged['user_similarity']
        ) / 2

        final = merged.sort_values(by='similarity_score', ascending=False).head(10)

        return pd.merge(
            df_content[['title', 'genres', 'imdb_rating', 'tmdb_rating']],
            final[['title', 'similarity_score']],
            on='title'
        ).rename(columns={
            'title': 'Movie Title',
            'imdb_rating': 'IMDb Rating',
            'tmdb_rating': 'TMDB Rating',
            'similarity_score': 'Similarity Score'
        })

    # =======================
    # GET RESULTS
    # =======================
    hybrid = hybrid_recommender(new_user_id)

    if hybrid.empty:
        st.warning("Hybrid recommender found no matches. Showing content-based recommendations.")

        content_only = get_content_similar_movies(new_user_id)

        if content_only.empty:
            st.error("Not enough data to generate recommendations.")
        else:
            content_only = content_only.sort_values(by='content_similarity', ascending=False).head(10)
            st.table(content_only)

    else:
        st.table(hybrid)
