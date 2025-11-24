# 🎬 CineMatch: Hybrid AI Recommender

CineMatch là một hệ thống gợi ý phim **Hybrid Recommender System** được xây dựng theo kiến trúc mô-đun, kết hợp sức mạnh của **Tìm kiếm Ngữ nghĩa (Content-Based)** và **Phân tích Hành vi Cộng đồng (Collaborative Filtering)**.

Hệ thống tối ưu để chạy trên **CPU** (FAISS-CPU + Sklearn SVD) và cung cấp giao diện người dùng trực quan với **Streamlit**.

---

## 🌟 Tính năng nổi bật

### **🔹 Hybrid Scoring**

Sử dụng trọng số **Alpha (α)** để điều chỉnh mức độ kết hợp giữa:

* Phù hợp nội dung (Content Similarity) → *α = 1.0*
* Phù hợp hành vi cộng đồng (Collaborative Similarity) → *α = 0.0*

### **🔹 Content Engine**

* Sử dụng **SBERT (Sentence Transformer)** để mã hóa mô tả phim.
* Dùng **FAISS** để tìm kiếm vector ngữ nghĩa với tốc độ cao.

### **🔹 Collaborative Engine**

* Sử dụng **Truncated SVD** (Scikit-learn) để trích xuất Item Features từ ma trận User-Item.
* Giải quyết vấn đề phụ thuộc vào thư viện `scikit-surprise`.

### **🔹 Cold Start Handling**

* Sử dụng công thức **IMDb Weighted Rating** để gợi ý phim cho user mới.

### **🔹 XAI (Explainable AI)**

* Hiển thị mức đóng góp của mỗi thành phần vào điểm Hybrid cuối cùng.

---

## 🏗️ Cấu trúc Dự án

```
CineMatch/
├── data/
│   ├── raw/                     # File dữ liệu gốc
│   │   ├── ratings.csv
│   │   ├── tmdb_5000_movies.csv
│   │   └── links.csv
├── models/
│   ├── processed_data.pkl       # DataFrame phim sau tiền xử lý
│   ├── movie_vectors.index      # FAISS index (Content Engine)
│   └── collab_item_vectors.pkl  # Item vectors từ SVD (Collaborative Engine)
├── src/
│   ├── engines.py               # HybridRecommender (Logic chính)
│   ├── pipeline.py              # Quy trình tạo models (chạy 1 lần)
│   └── config.py                # Cấu hình & đường dẫn
├── CineMatch_App.py             # App Streamlit (UI)
├── Dockerfile                   # Cấu hình build deployment
└── requirements.txt             # Danh sách thư viện
```

---

## ⚙️ Hướng dẫn Cài đặt & Vận hành

### **1. Chuẩn bị môi trường**

Yêu cầu **Python 3.8+**.

```bash
git clone [YOUR_REPO_LINK]
cd CineMatch
pip install -r requirements.txt
```

---

### **2. Chuẩn bị dữ liệu thô**

Đặt các file sau vào `data/raw/`:

| File                     | Nguồn       | Mục đích             |
| ------------------------ | ----------- | -------------------- |
| **ratings.csv**          | MovieLens   | Ma trận User-Item    |
| **links.csv**            | MovieLens   | Map movieId → tmdbId |
| **tmdb_5000_movies.csv** | Kaggle/TMDB | Metadata phim        |

---

### **3. Xây dựng Model (Pipeline)**

Chạy pipeline để tạo FAISS index, vector phim, và vector cộng tác:

```bash
python src/pipeline.py
```

Pipeline sẽ tải SBERT và huấn luyện SVD, quá trình mất vài phút.

---

### **4. Chạy ứng dụng**

```bash
streamlit run CineMatch_App.py
```

Ứng dụng UI sẽ được khởi chạy tại địa chỉ localhost.

---

