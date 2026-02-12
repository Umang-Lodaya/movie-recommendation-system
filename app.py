import streamlit as st
import pandas as pd
import numpy as np
import re
import string
import os
import pickle

import nltk
from nltk.corpus import stopwords

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ─── Download NLTK stopwords if not already present ───
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

stop_words = set(stopwords.words('english'))

# ─── File paths ───
DATA_FILE = "tmdb_5000_movies.csv"
SIMILARITY_FILE = "cosine_similarity.pkl"

# ─── Text cleaning function ───
def clean_text(text):
    if pd.isna(text) or not text:
        return ""
    # Lowercase
    text = str(text).lower()
    # Remove numbers
    text = re.sub(r'\d+', '', text)
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Remove stopwords
    text = ' '.join([word for word in text.split() if word not in stop_words])
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ─── Load and prepare data (cached) ───
@st.cache_data(show_spinner="Loading dataset and preparing model...")
def load_data_and_model():
    if not os.path.exists(DATA_FILE):
        st.error(f"Dataset file not found: {DATA_FILE}\nPlease place 'tmdb_5000_movies.csv' in the same folder as this script.")
        st.stop()

    # Load dataset
    df = pd.read_csv(DATA_FILE)

    # Combine relevant text columns
    df['combined_text'] = (
        df['overview'].fillna('') + " " +
        df['genres'].fillna('') + " " +
        df['keywords'].fillna('')
    )

    # Clean text
    df['clean_text'] = df['combined_text'].apply(clean_text)

    # Remove rows with no useful text
    df = df[df['clean_text'].str.strip() != ''].reset_index(drop=True)

    # ─── TF-IDF Vectorization ───
    tfidf = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.85
    )

    tfidf_matrix = tfidf.fit_transform(df['clean_text'])

    # ─── Compute cosine similarity ───
    if os.path.exists(SIMILARITY_FILE):
        with open(SIMILARITY_FILE, 'rb') as f:
            cosine_sim = pickle.load(f)
    else:
        cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
        # Save for faster future runs
        with open(SIMILARITY_FILE, 'wb') as f:
            pickle.dump(cosine_sim, f)

    return df, cosine_sim


# ─── Recommendation function ───
def get_recommendations(movie_title, df, cosine_sim, top_n=5):
    # Find the movie (case insensitive)
    movie_title = movie_title.strip()
    matches = df[df['title'].str.lower() == movie_title.lower()]

    if matches.empty:
        return None, f"Movie **{movie_title}** not found in the dataset."

    # Take the first match
    idx = matches.index[0]

    # Get similarity scores for all movies
    sim_scores = list(enumerate(cosine_sim[idx]))

    # Sort by similarity score (descending) and skip the movie itself
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_n+1]

    # Get indices of recommended movies
    movie_indices = [i[0] for i in sim_scores]

    # Create result dataframe
    recommendations = df.iloc[movie_indices][['title']].copy()
    recommendations['similarity_score'] = [round(score, 4) for _, score in sim_scores]

    return recommendations, None


# ─── Streamlit App ───
def main():
    st.set_page_config(
        page_title="Movie Recommender",
        page_icon="🎬",
        layout="wide"
    )

    st.title("🎬 Movie Recommendation System")
    st.markdown("Content-based recommendations using **TF-IDF** + **cosine similarity**")
    st.caption("Dataset: TMDB 5000 Movie Dataset")

    # Load data
    df, cosine_sim = load_data_and_model()

    # ─── UI ───
    movie_list = sorted(df['title'].dropna().unique().tolist())

    col1, col2 = st.columns([4, 1])

    with col1:
        selected_movie = st.selectbox(
            "Select or type a movie title",
            options=movie_list,
            index=None,
            placeholder="Choose a movie...",
            help="Start typing to search for a movie"
        )

    with col2:
        top_n = st.slider("Number of recommendations", 3, 10, 5)

    if selected_movie:
        if st.button("Get Recommendations", type="primary", use_container_width=True):
            with st.spinner("Finding similar movies..."):
                recommendations, error = get_recommendations(selected_movie, df, cosine_sim, top_n)

                if error:
                    st.error(error)
                else:
                    st.success(f"Movies similar to **{selected_movie}**:")
                    st.dataframe(
                        recommendations.style.format(precision=3),
                        use_container_width=True,
                        hide_index=True
                    )
                    st.caption("Higher similarity score = more similar content")
    else:
        st.info("Please select a movie to see recommendations.", icon="ℹ️")


if __name__ == "__main__":
    main()