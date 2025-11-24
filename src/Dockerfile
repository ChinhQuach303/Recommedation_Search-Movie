# Sử dụng Python 3.10 slim để nhẹ nhất có thể
FROM python:3.10-slim

# Thiết lập thư mục làm việc
WORKDIR /app

# Copy requirements và cài đặt trước để tận dụng Docker cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy toàn bộ mã nguồn vào container
COPY . .

# Mở port Streamlit mặc định
EXPOSE 8501

# Lệnh chạy ứng dụng
CMD ["streamlit", "run", "CineMatch_App.py", "--server.address=0.0.0.0"]