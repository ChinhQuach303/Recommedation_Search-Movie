import pandas as pd
import numpy as np
import faiss
import joblib
import os
import sys
from sentence_transformers import SentenceTransformer
from transformers import BertModel, BertTokenizer
from sklearn.decomposition import TruncatedSVD

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def load_and_merge_data():
    print("Đang tải dữ liệu thô...")
    try:
        ratings = pd.read_csv(config.PATH_RATINGS)
        links = pd.read_csv(config.PATH_LINKS)
        tmdb_movies = pd.read_csv(config.PATH_MOVIES_META)
    except FileNotFoundError:
        print("Lỗi: Thiếu file dữ liệu trong data/raw/")
        sys.exit(1)
    links = links.dropna(subset=['tmdbId'])
    links['tmdbId'] = links['tmdbId'].astype(int)

    tmdb_movies.rename(columns={'id': 'tmdbId'}, inplace=True)
    
    print("Đang hợp nhất ID (MovieLens <-> TMDB)...")
    ratings_merged = ratings.merge(links, on='movieId', how='inner')
    final_df = tmdb_movies.merge(ratings_merged, on='tmdbId', how='inner')
    final_df = final_df[['userId', 'movieId', 'tmdbId', 'title', 'overview', 'rating', 'release_date', 'vote_average', 'vote_count']]
    print(f"Hợp nhất xong. Tổng số dòng: {len(final_df)}")
    return final_df

def build_content_engine(unique_movies):
    print("Đang tạo Content Embeddings (SBERT)...")
    model = SentenceTransformer(config.EMBEDDING_MODEL)
    overviews = unique_movies['overview'].fillna("").tolist()
    embeddings = model.encode(overviews, show_progress_bar=True, convert_to_numpy=True)
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(config.EMBEDDING_DIM)
    index.add(embeddings)
    faiss.write_index(index, config.PATH_FAISS_INDEX)
    print(f"Đã lưu FAISS Index tại {config.PATH_FAISS_INDEX}")

def build_collab_engine_sklearn(master_df):
    print("Đang phân tích hành vi người dùng (Sklearn SVD)...")
    
    # Tạo Ma trận User-Item (Pivot Table)
    user_movie_matrix = master_df.pivot_table(index='userId', columns='movieId', values='rating').fillna(0)
    
    # Áp dụng Matrix Factorization (SVD)
    # n_components=50 nghĩa là mỗi phim sẽ được biểu diễn bởi vector 50 chiều
    svd = TruncatedSVD(n_components=config.SVD_COMPONENTS, random_state=42)
    user_features = svd.fit_transform(user_movie_matrix) # Shape: (n_users, 50)
    item_features = svd.components_.T # Shape: (n_movies, 50) - Chuyển vị để dòng là phim
    
    # Tạo Dictionary map movieId -> Vector hành vi
    movie_ids = user_movie_matrix.columns
    item_vector_dict = {movie_id: vec for movie_id, vec in zip(movie_ids, item_features)}
    
    # Lưu dictionary
    joblib.dump(item_vector_dict, config.PATH_COLLAB_ITEM_VECTORS)
    print(f"Đã lưu vector hành vi của {len(item_vector_dict)} phim tại {config.PATH_COLLAB_ITEM_VECTORS}")

def main():
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    
    master_df = load_and_merge_data()
    unique_movies = master_df.drop_duplicates(subset=['tmdbId']).reset_index(drop=True)
    
    build_content_engine(unique_movies)
    build_collab_engine_sklearn(master_df) 
    
    unique_movies.to_pickle(config.PATH_PROCESSED_DATA)
    print("Pipeline hoàn tất!")

if __name__ == "__main__":
    main()