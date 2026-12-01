# BTAP Lab — Deep Learning

Repo gồm 3 bài lab, mỗi bài một thư mục riêng. Mỗi thư mục có README hướng dẫn cài đặt và chạy.

| Thư mục | Nội dung | Dataset |
|---|---|---|
| [`Lab1/`](Lab1) | Practice 1 — Phân loại ảnh Fashion-MNIST bằng CNN (PyTorch) | [Fashion-MNIST (Kaggle)](https://www.kaggle.com/datasets/zalando-research/fashionmnist), code tự tải khi chạy lần đầu |
| [`Lab2/`](Lab2) | Practice 2 — Phân loại 4 loài mèo lớn bằng Transfer Learning (ResNet50, VGG16, DenseNet121) | Có sẵn trong repo: [`Lab2/train`](Lab2/train), [`Lab2/test`](Lab2/test) |
| [`Lab3A/`](Lab3A) | Practice 3 — Exercise 1: Sentiment Analysis với Hugging Face | Có sẵn trong repo: [`sentiment_research_dataset.csv`](Lab3A/sentiment_analysis_project/data/sentiment_research_dataset.csv) |

## Kết quả và báo cáo

- **Lab1:** biểu đồ trong `Lab1/outputs/figures/`, bảng kết quả trong `Lab1/outputs/tables/`
- **Lab2:** biểu đồ, confusion matrix và lịch sử train trong `Lab2/outputs/`
- **Lab3A:** chạy `CHAY_LAB3.bat` (hoặc `python run_lab3.py`). File report tạo tự động nằm ở [`Lab3A/sentiment_analysis_project/outputs/results_summary.md`](Lab3A/sentiment_analysis_project/outputs/results_summary.md)

## Những file không đưa lên GitHub

Các file dưới đây quá nặng (GitHub giới hạn 100 MB/file) hoặc được sinh lại khi chạy code. Bản đầy đủ có trong link dự phòng Google Drive.

- `Lab1/data/`: file CSV Fashion-MNIST (file train 127 MB)
- `Lab2/models/`: 3 file model `.pth` (537 MB, 271 MB, 94 MB)
- `Lab3A/sentiment_analysis_project/outputs/predictions/`, `eval_data.csv`: dự đoán từng câu, khoảng 70 MB

**Link dự phòng (Google Drive):** https://drive.google.com/drive/folders/1T67KI2U-JTnqpHdGZZxiHMXaaVvFGF9f
