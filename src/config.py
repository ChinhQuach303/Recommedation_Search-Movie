import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_DIR = os.path.join(BASE_DIR, 'data', 'raw')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Input Files
PATH_RATINGS = os.path.join(DATA_RAW_DIR, 'ratings.csv')
PATH_MOVIES_META = os.path.join(DATA_RAW_DIR, 'tmdb_5000_movies.csv')
PATH_LINKS = os.path.join(DATA_RAW_DIR, 'links.csv')

# Output Artifacts
PATH_PROCESSED_DATA = os.path.join(MODELS_DIR, 'processed_data.pkl')
PATH_FAISS_INDEX = os.path.join(MODELS_DIR, 'movie_vectors.index')

# Thay vì lưu model object, ta lưu Ma trận đặc trưng phim (Item Matrix)
PATH_COLLAB_ITEM_VECTORS = os.path.join(MODELS_DIR, 'collab_item_vectors.pkl') 

# Params
EMBEDDING_MODEL = 'all-MiniLM-L6-v2'
EMBEDDING_DIM = 384
SVD_COMPONENTS = 50   # Số chiều vector hành vi (thay cho n_factors)
TOP_K_CONTENT = 50