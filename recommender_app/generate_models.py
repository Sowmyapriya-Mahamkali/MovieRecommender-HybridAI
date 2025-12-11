import pandas as pd
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load raw content.csv
df = pd.read_csv("../data/content.csv")

# Fill missing text fields
for col in ["overview", "tagline", "keywords", "genres", "cast", "director"]:
    df[col] = df[col].fillna("")

# Create TAGS column used for similarity
df["tags"] = (
    df["overview"] + " " +
    df["tagline"] + " " +
    df["keywords"] + " " +
    df["genres"] + " " +
    df["cast"] + " " +
    df["director"]
)

# Save clean_content.csv inside app folder
df.to_csv("clean_content.csv", index=False)

print("clean_content.csv created successfully!")

# TF-IDF Vectorization
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(df["tags"])

print("TF-IDF matrix created.")

# Calculate similarity
similarity = cosine_similarity(tfidf_matrix)

print("Similarity matrix calculated.")

# Save similarity matrix
with open("movie_similarity_matrix.pkl", "wb") as f:
    pickle.dump(similarity, f)

print("movie_similarity_matrix.pkl saved successfully!")
