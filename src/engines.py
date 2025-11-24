import faiss
import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import config

class HybridRecommender:
    def __init__(self):
        print("⚙️ Loading Engines...")
        self.data = pd.read_pickle(config.PATH_PROCESSED_DATA)
        self.content_model = SentenceTransformer(config.EMBEDDING_MODEL)
        self.index = faiss.read_index(config.PATH_FAISS_INDEX)
        
        # Load Vector hành vi (thay vì model Surprise)
        # Dict format: {movieId: np.array([0.1, -0.5, ...])}
        self.collab_vectors = joblib.load(config.PATH_COLLAB_ITEM_VECTORS)
        
        # Tạo mapping để tra cứu nhanh từ DataFrame index sang movieId
        self.idx_to_movieid = self.data['movieId'].to_dict()
        print("✅ Engine Ready (No Surprise Dependency)")

    def _get_user_taste_vector(self, user_id):
        """
        Tạo 'Hồ sơ người dùng' dựa trên các phim họ đã rate cao trong quá khứ.
        (Mô phỏng: Lấy lịch sử rating của user từ dataset gốc)
        """
        # Logic giả lập đơn giản hóa như đã thảo luận
        return None 

    def calculate_hybrid_score(self, content_score, movie_id, user_id, alpha):
        """
        Tính điểm lai.
        Thay vì predict rating, ta tính tương đồng vector hành vi.
        """
        # 1. Lấy vector hành vi của phim ứng viên
        item_vec = self.collab_vectors.get(movie_id)
        
        collab_score = 0.5 # Mặc định trung bình
        
        if item_vec is not None:
            # Logic thay thế: Sử dụng Vote Average đã chuẩn hóa làm "Cộng đồng đánh giá"
            row = self.data[self.data['movieId'] == movie_id]
            if not row.empty:
                vote_avg = row.iloc[0]['vote_average'] # 0-10
                collab_score = vote_avg / 10.0 # 0-1
        
        # Công thức Hybrid
        final_score = (alpha * content_score) + ((1 - alpha) * collab_score)
        return final_score, collab_score

    def search_and_recommend(self, user_id, query, alpha=0.5):
        # 1. Content Search (FAISS)
        query_vec = self.content_model.encode([query])
        faiss.normalize_L2(query_vec)
        distances, indices = self.index.search(query_vec, config.TOP_K_CONTENT)
        
        results = []
        
        for idx, c_score in zip(indices[0], distances[0]):
            if idx == -1: continue
            
            movie_row = self.data.iloc[idx]
            movie_id = movie_row['movieId']
            
            # 2. Tính Hybrid Score (Không dùng Surprise)
            hybrid_score, collab_score = self.calculate_hybrid_score(c_score, movie_id, user_id, alpha)
            
            results.append({
                'title': movie_row['title'],
                'overview': movie_row['overview'],
                # Đã xóa dòng: 'poster_path': movie_row['poster_path'], (vì key này không còn trong data)
                'release_date': movie_row['release_date'],
                'hybrid_score': hybrid_score,
                'explanation': {
                    'content': f"{c_score:.2f} (Nội dung)",
                    'collab': f"{collab_score*10:.1f}/10 (Cộng đồng)"
                }
            })
            
        results.sort(key=lambda x: x['hybrid_score'], reverse=True)
        return results[:10]

    def get_popular_fallback(self):
        # Logic Cold Start giữ nguyên (rất tốt)
        df = self.data[pd.to_datetime(self.data['release_date']).dt.year >= 2015].copy()
        C = df['vote_average'].mean()
        m = df['vote_count'].quantile(0.9)
        
        qualified = df[df['vote_count'] >= m].copy()
        qualified['score'] = qualified.apply(lambda x: (x['vote_count']/(x['vote_count']+m) * x['vote_average']) + (m/(x['vote_count']+m) * C), axis=1)
        
        results = qualified.sort_values('score', ascending=False).head(10).to_dict('records')
        
        # Thêm một key 'poster_path' rỗng vào Cold Start results để UI không bị lỗi
        for r in results:
            r['poster_path'] = ''

        return results