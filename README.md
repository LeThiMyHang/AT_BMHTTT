# KHẢO SÁT CÁC PHƯƠNG PHÁP PHÂN TÍCH LỖ HỔNG MÃ NGUỒN DỰA TRÊN HỌC SÂU

## 1. Thông tin đồ án

- **Môn học:** An toàn và bảo mật hệ thống thông tin
- **Sinh viên:** Lê Thị Mỹ Hằng
- **MSSV:** 1150070011
- **Lớp:** 11_ĐH_TMDT
- **Khóa:** 2022–2026
- **Giảng viên hướng dẫn:** ThS. Phạm Trọng Huynh

## 2. Giới thiệu đề tài

Đề tài tìm hiểu các phương pháp phát hiện lỗ hổng mã nguồn dựa trên học sâu, tập trung vào mã nguồn Java.

Dựa trên các nghiên cứu đã khảo sát, mô hình Context-Aware BiLSTM được xây dựng bằng cách kết hợp chuỗi token với 15 đặc trưng thống kê trong mã nguồn. Mô hình được huấn luyện trên OWASP Benchmark và kiểm thử trên ba nguồn dữ liệu khác để đánh giá khả năng phát hiện lỗ hổng khi thay đổi nguồn mã.

Các mô hình và cấu hình được thực nghiệm:

- TF-IDF kết hợp Logistic Regression.
- BiLSTM.
- CNN.
- Context-Aware BiLSTM.
- Sequence-only.
- Context-only.

## 3. Nguồn dữ liệu

| Bộ dữ liệu | Mục đích sử dụng |
|---|---|
| OWASP Benchmark Java | Huấn luyện, xác thực và kiểm thử |
| Guo & Khan | Kiểm thử ngoài miền |
| Juliet Java 1.3 | Kiểm thử ngoài miền |
| CrossVul | Kiểm thử ngoài miền |

Đường dẫn tải dữ liệu:

- OWASP Benchmark: https://github.com/OWASP-Benchmark/BenchmarkJava
- Guo & Khan: https://zenodo.org/records/13870382
- Juliet Java 1.3: https://samate.nist.gov/SARD/test-suites/111
- CrossVul: https://zenodo.org/records/4734050

Các tệp dữ liệu gốc có dung lượng lớn được tải từ nguồn công bố tương ứng.

## 4. Cấu trúc project

| Tệp / Thư mục | Nội dung |
|---|---|
| Các script Python 01–50 | Tiền xử lý, xây dựng mô hình, huấn luyện, kiểm thử và phân tích |
| `external_datasets/` | Dữ liệu ngoài miền đã xử lý và kết quả kiểm thử |
| `ket_qua_tong_hop/` | Bảng kết quả, biểu đồ và phân tích bổ sung |
| `*.pt` | Checkpoint của các mô hình học sâu |
| `*.joblib` | Mô hình học máy đã huấn luyện |
| `*.json` | Từ điển và cấu hình mô hình |
| `*.npz` | Dữ liệu đã mã hóa |
| `*.csv` | Dữ liệu, lịch sử huấn luyện và kết quả dự đoán |
| `*.png` | Biểu đồ, sơ đồ và hình minh họa |
| `requirements.txt` | Danh sách thư viện sử dụng |

## 5. Cài đặt môi trường

Môi trường thực nghiệm:

- Windows.
- Python 3.12.
- Visual Studio Code.
- PyTorch, scikit-learn, pandas, NumPy, SciPy và Matplotlib.
- Huấn luyện bằng CPU.

Tạo môi trường ảo:

```powershell
py -3.12 -m venv .venv
```

Kích hoạt môi trường:

```powershell
.\.venv\Scripts\Activate.ps1
```

Cài đặt thư viện:

```powershell
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

## 6. Hướng dẫn chạy chương trình

Các lệnh được thực hiện tại thư mục gốc của project.

### Kiểm thử trên OWASP Benchmark

```powershell
python 32_danh_gia_owasp_test.py
```

### Kiểm thử trên các nguồn dữ liệu ngoài miền

```powershell
python 37_danh_gia_guo.py
python 41_danh_gia_juliet.py
python 45_danh_gia_crossvul.py
```

Các chương trình sử dụng checkpoint và dữ liệu đã chuẩn hóa, không huấn luyện lại mô hình trên các tập kiểm thử.

### Tổng hợp và trực quan hóa kết quả

```powershell
python 46_tong_hop_ket_qua.py
python 47_phan_tich_tong_quat.py
python 48_ve_bieu_do_tong_quat.py
```

### Phân tích bổ sung và kiểm toán dữ liệu

```powershell
python 49_phan_tich_bo_sung.py
python 50_kiem_toan_du_lieu.py
```

Kết quả được lưu trong thư mục `ket_qua_tong_hop/`.

## 7. Kết quả thực nghiệm

Kết quả F1 trên OWASP Test và các tập ngoài miền cùng phạm vi CWE, sử dụng mẫu duy nhất:

| Mô hình | OWASP | Guo & Khan | Juliet | CrossVul |
|---|---:|---:|---:|---:|
| TF-IDF + LR | 90,87% | 66,72% | 71,43% | 54,29% |
| BiLSTM | 80,51% | 22,55% | 18,75% | 30,77% |
| CNN | 99,77% | 70,36% | 70,45% | 59,52% |
| Context-Aware BiLSTM | 93,08% | 33,98% | 46,38% | 35,90% |
| Sequence-only | 87,41% | 1,33% | 0,00% | 0,00% |
| Context-only | 77,09% | 63,27% | 58,94% | 40,82% |

Mô hình đề xuất cải thiện kết quả so với BiLSTM độc lập trên OWASP. Tỷ lệ cảnh báo nhầm giảm từ 32,63% xuống 3,68%.

Tuy nhiên, kết quả trên ba tập dữ liệu ngoài miền giảm đáng kể. Điều này cho thấy khả năng phát hiện lỗ hổng còn phụ thuộc vào nguồn dữ liệu huấn luyện và cách biểu diễn mã nguồn, không chỉ riêng kiến trúc mô hình.

## 8. Tài liệu và kết quả nghiên cứu

Các biểu đồ, sơ đồ kiến trúc, bảng kết quả thực nghiệm và tài liệu minh họa được lưu cùng mã nguồn để phục vụ việc kiểm tra và đối chiếu.

Thông tin chi tiết về các nghiên cứu liên quan, phương pháp thực hiện, kết quả phân tích và tài liệu tham khảo được trình bày trong báo cáo cuối kỳ.
