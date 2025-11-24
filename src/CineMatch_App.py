import streamlit as st
import pandas as pd
from engines import HybridRecommender

# --- CONFIG UI ---
st.set_page_config(
    page_title="CineMatch AI",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS 
st.markdown("""
<style>
    .movie-card {
        background-color: #1E1E1E;
        padding: 15px;
        border-radius: 10px;
        margin-bottom: 20px;
        border: 1px solid #333;
    }
    .movie-title {
        font-size: 18px;
        font-weight: bold;
        color: #FFF;
        margin-bottom: 5px;
    }
    .score-badge {
        background-color: #FF4B4B;
        color: white;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 12px;
        font-weight: bold;
    }
    .explanation {
        font-size: 12px;
        color: #AAA;
        margin-top: 5px;
        font-style: italic;
    }
</style>
""", unsafe_allow_html=True)

# --- LOAD ENGINE (Cached) ---
@st.cache_resource
def load_engine():
    
    return HybridRecommender()

try:
    engine = load_engine()
except Exception as e:
    st.error(f"Lỗi khởi động Engine: {e}")
    st.info("Bạn đã chạy 'python src/pipeline.py' để tạo data chưa?")
    st.stop()

# --- SIDEBAR: USER SIMULATOR & ALPHA CONTROL ---
st.sidebar.title("Điều khiển Hệ thống")
st.sidebar.markdown("---")

# 1. SLIDER ĐIỀU CHỈNH ALPHA (Đã sửa lỗi)
alpha = st.sidebar.slider(
    "Trọng số Hybrid (α) - Trọng lượng Nội dung",
    min_value=0.0, max_value=1.0, value=0.5, step=0.05,
    help="α = 1.0: Chỉ dùng Semantic Search (Content). α = 0.0: Chỉ dùng Wisdom Cộng đồng (Collab/Popularity)."
)

# 2. XÁC ĐỊNH LOẠI HỆ THỐNG DỰA TRÊN ALPHA
if alpha >= 0.7:
    system_mode = "Ưu tiên Nội dung (Content Focus)"
    user_type = "Phù hợp cho User mới (Cold Start)"
elif alpha <= 0.3:
    system_mode = "Ưu tiên Cộng đồng (Collab Focus)"
    user_type = "Phù hợp cho User hoạt động (Active User)"
else:
    system_mode = "Hybrid Cân bằng"
    user_type = "Cân bằng Nội dung và Cộng đồng"
    
st.sidebar.info(f"**Chế độ:** {system_mode}")

# 3. USER ID
user_id = st.sidebar.number_input("User ID (Dữ liệu lịch sử)", min_value=1, max_value=6000, value=1)
st.sidebar.caption(f"Trọng số cá nhân hóa được điều khiển bởi α, không phải User ID.")
st.sidebar.markdown("---")


if st.sidebar.button("Reset Cache (Dev Only)"):
    st.cache_resource.clear()
    st.rerun()

# --- MAIN INTERFACE ---
st.title("🎬 CineMatch: Hybrid AI Recommender")
st.markdown("Hệ thống đề xuất phim sử dụng **Semantic Search** kết hợp **Collaborative Filtering** (CPU-Optimized).")

query = st.text_input("🔍 Bạn đang muốn xem phim gì?", placeholder="Ví dụ: Phim hành động không gian có kết thúc buồn...")

st.markdown("---")

results = []

if query:
    with st.spinner(f"Đang phân tích ngữ nghĩa và cá nhân hóa cho User {user_id} (α={alpha:.2f})..."):
        results = engine.search_and_recommend(user_id, query, alpha)
    st.subheader(f"Kết quả cho: '{query}'")
else:
    st.subheader("🔥 Phim Thịnh Hành & Được Đánh Giá Cao (Cold Start)")
    results = engine.get_popular_fallback()

# --- HIỂN THỊ KẾT QUẢ (GRID) ---
if not results:
    st.warning("Không tìm thấy phim nào phù hợp.")
else:
    cols = st.columns(len(results) if len(results) < 5 else 5)
    
    # Chỉ hiển thị top 5-10
    for i, movie in enumerate(results[:5]):
        with cols[i]:
            # Poster (sử dụng Placeholder)
            poster_url = f"https://image.tmdb.org/t/p/w500{movie.get('poster_path', '')}" if movie.get('poster_path') else "https://via.placeholder.com/500x750?text=No+Poster"
            st.image(poster_url, use_container_width=True)
            
            # Title & Score
            hybrid_score_display = int(movie.get('hybrid_score', 0) * 100) if 'hybrid_score' in movie else int(movie.get('score', 0) * 10)
            
            st.markdown(f"""
            <div class="movie-card">
                <div class="movie-title">{movie['title']}</div>
                <div>{movie['release_date'][:4] if pd.notnull(movie['release_date']) else 'N/A'}</div>
                <br>
                <span class="score-badge">Match: {hybrid_score_display}%</span>
            </div>
            """, unsafe_allow_html=True)
            
            # XAI (Explainability)
            if 'explanation' in movie:
                with st.expander("Tại sao gợi ý?"):
                    # Sử dụng key 'content' và 'collab'
                    st.write(f"🎯 **Nội dung:** {movie['explanation']['content']}")
                    st.write(f"⭐ **Sở thích:** {movie['explanation']['collab']}")
            
            # Overview text
            with st.popover("Nội dung chi tiết"):
                st.write(movie['overview'])