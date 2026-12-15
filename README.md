# Ảnh hưởng của dấu tiếng Việt đến khả năng sinh truy vấn SQL của mô hình ngôn ngữ lớn

## Bài toán giải quyết

Người dùng Việt Nam thường gõ không dấu. Khi mất dấu, một chuỗi có thể ứng với nhiều từ (ví dụ "ban" có thể là "bán", "bàn", "bạn", "bản"). Với text-to-SQL, sự mơ hồ này có thể làm mô hình chọn sai bảng, sai cột hoặc sai điều kiện lọc.

Dự án đo mức ảnh hưởng đó bằng một thực nghiệm có kiểm soát: cùng một câu hỏi được đưa vào mô hình ngôn ngữ lớn (LLM) ở hai dạng, **có dấu** và **không dấu**. Lược đồ CSDL, truy vấn SQL chuẩn, prompt và ví dụ few-shot giữ nguyên ở cả hai dạng. Mỗi dạng được chạy ở hai chế độ prompt: **zero-shot** và **few-shot** (3 ví dụ).

Câu SQL sinh ra được so với SQL chuẩn bằng ba chỉ số:

- **EM** (Exact Match): khớp toàn bộ token sau khi chuẩn hoá (chữ thường, bỏ nháy quanh tên bảng và cột).
- **EM-NV** (Exact Match – No Values): như EM nhưng thay mọi giá trị chuỗi và số bằng một ký hiệu chung.
- **Component**: khớp từng mệnh đề (`SELECT`, `FROM`, `WHERE`, `GROUP BY`, `ORDER BY`, …), không phụ thuộc thứ tự điều kiện và tên alias, không so giá trị (như Exact Match của Spider).

Mức chênh lệch giữa hai dạng câu hỏi được kiểm định bằng McNemar (ghép cặp theo câu hỏi, hiệu chỉnh Holm), kèm khoảng tin cậy 95% bằng bootstrap.

## Bộ dataset sử dụng

Dự án dùng [ViText2SQL](https://github.com/VinAIResearch/ViText2SQL) của VinAI Research, bản tiếng Việt của Spider, ở mức âm tiết (`data/syllable-level`). Mỗi mẫu gồm câu hỏi tiếng Việt, truy vấn SQL chuẩn và lược đồ CSDL (`tables.json`). Hãy đọc điều khoản sử dụng của ViText2SQL trước khi tải dữ liệu. Repo này không kèm dataset, dữ liệu trích xuất và kết quả dự đoán.

| CSDL | Tập | Số câu hỏi | Vai trò |
|---|---|---|---|
| `perpetrator` | test | 21 | Đánh giá |
| `college_2` | train | 170 | Đánh giá |
| `restaurants` | train | 125 | Đánh giá |
| `flight_company` | dev | 3 | Ví dụ few-shot cố định |

Tổng cộng 316 câu hỏi × 2 dạng (có dấu, không dấu) × 2 chế độ prompt = 1.264 lượt sinh SQL. Dạng không dấu được tạo tự động: chuẩn hoá Unicode NFD, xoá dấu kết hợp và đổi "đ/Đ" thành "d/D". Lược đồ và ví dụ few-shot luôn giữ dấu.

## Kết quả thực nghiệm

Mô hình: `meta/muse-ember-1.1:free`, nhiệt độ sinh 0, 316 câu hỏi mỗi điều kiện. Trong ngoặc là khoảng tin cậy 95% (bootstrap).

| Chế độ | Câu hỏi | EM | EM-NV | Component |
|---|---|---|---|---|
| zero-shot | Có dấu | 15.5% (11.7–19.3) | 20.6% (16.1–25.0) | 32.6% (27.8–37.7) |
| zero-shot | Không dấu | 15.5% (11.7–19.3) | 19.3% (14.9–23.7) | 29.7% (24.7–34.8) |
| few-shot | Có dấu | 19.3% (15.2–23.7) | 23.1% (18.7–27.5) | 34.2% (29.1–39.2) |
| few-shot | Không dấu | 18.7% (14.6–23.1) | 22.8% (18.4–27.8) | 34.2% (28.8–39.2) |

| Biểu đồ | Nội dung |
|---|---|
| ![Độ chính xác theo dạng câu hỏi](image/accent_overall.png) | EM, EM-NV và Component theo dạng câu hỏi, kèm khoảng tin cậy 95% |
| ![EM-NV theo CSDL](image/accent_by_db.png) | EM-NV của từng CSDL, có dấu so với không dấu |
| ![Kết quả ghép cặp](image/accent_paired.png) | Tỷ lệ câu cả hai đúng, chỉ có dấu đúng, chỉ không dấu đúng, cả hai sai |
| ![Tỷ lệ đúng theo mệnh đề](image/accent_clauses.png) | Tỷ lệ đúng từng mệnh đề SQL |

## Cách cài đặt

Cần Python 3.11 trở lên và [Poetry](https://python-poetry.org/).

1. Cài thư viện:

   ```powershell
   poetry install --no-root
   ```

2. Tải ViText2SQL vào thư mục gốc của dự án:

   ```powershell
   git clone https://github.com/VinAIResearch/ViText2SQL.git
   ```

3. Tạo file `.env` từ file mẫu, rồi điền `OPENAI_KEY`, `OPENAI_URL` và `OPENAI_MODEL` (API tương thích OpenAI):

   ```powershell
   Copy-Item .env.example .env
   ```

   Câu hỏi, lược đồ và ví dụ few-shot sẽ được gửi đến nhà cung cấp API đã cấu hình. Hãy chọn nhà cung cấp phù hợp với điều khoản sử dụng dataset.

4. Sinh lược đồ `CREATE TABLE` (`data/schemas.json`) và tập câu hỏi cho từng CSDL (`data/sample/<db_id>.json`):

   ```powershell
   poetry run python -m src.extract.extract_schemas
   poetry run python -m src.extract.extract_sql
   ```

## Cách chạy

Chạy toàn bộ thực nghiệm (sinh SQL rồi chấm điểm, vẽ biểu đồ):

```powershell
poetry run python -m src.main
```

- Chương trình chạy 2 process song song, một cho zero-shot và một cho few-shot. Mỗi process dùng 5 worker bất đồng bộ để gọi API.
- Mỗi câu hỏi in một dòng log, ví dụ `[few-shot] [Không dấu] db_id=college_2 index=17 | OK 0.9s | 215/632`.
- Dự đoán được lưu vào `data/output/<model>/<điều kiện>/<db_id>.json`. Lần chạy sau bỏ qua file đã có, nên khi bị ngắt chỉ cần chạy lại để làm tiếp. Muốn sinh lại một file thì xoá file đó trước khi chạy.
- Lỗi 429 và lỗi mạng được thử lại tối đa 3 lần. Câu vẫn lỗi được lưu với `predicted` là `null`.

Chỉ chấm lại và vẽ lại biểu đồ từ dự đoán đã lưu, không gọi API:

```powershell
poetry run python -m src.evaluate
```

Kết quả gồm bảng in ra màn hình, file `data/output/<model>/summary.json` và 4 biểu đồ PNG trong thư mục `image/`.
