from pydantic_settings import BaseSettings, SettingsConfigDict


DB_IDS = [
    "perpetrator",
    "college_2",
    "restaurants",
]


META_PROMPT = """
Viết một truy vấn SELECT trả lời câu hỏi của người dùng.
Chỉ dùng bảng và cột trong schema. Giữ nguyên tên bảng, tên cột và đặt
các tên này trong dấu nháy kép.

Quy tắc đặt bí danh (alias):
- Khi truy vấn nhiều bảng, dùng AS t1 cho bảng đầu tiên trong FROM,
  AS t2 cho bảng JOIN đầu tiên, AS t3 cho bảng JOIN tiếp theo và cứ thế
  theo thứ tự xuất hiện. Dùng chữ thường và không đặt alias trong dấu nháy.
- Khi một bảng xuất hiện nhiều lần (SELF JOIN), mỗi lần dùng một alias riêng.
- Khi đã đặt alias, dùng alias đó cho mọi tham chiếu cột của bảng trong
  tất cả các mệnh đề, ví dụ t1."id". Giữ nguyên COUNT(*).
- Với một bảng, bỏ qua alias nếu không cần phân biệt phạm vi. Trong truy vấn
  con tương quan, tránh dùng lại alias của bảng ngoài cần tham chiếu.

Chỉ trả về một đối tượng JSON có trường "sql" chứa câu SQL, không dùng Markdown.
"""

# Lấy từ db_id: flight_company
SAMPLE_FOR_FEWSHOT = [
  {
    "id": 0,
    "question": "Có bao nhiêu chuyến bay có vận tốc bay lớn hơn 200 ?",
    "query": 'select count ( * ) from "chuyến bay" where "vận tốc" > 200'
  },
  {
    "id": 1,
    "question": "Liệt kê số chuyến bay , ngày bay và phi công của tất cả các chuyến bay . Sắp xếp kết quả theo độ cao của từng chuyến bay .",
    "query": 'select "số hiệu" , "ngày" , "phi công" from "chuyến bay" order by "độ cao" asc'
  },
  {
    "id": 2,
    "question": "Liệt kê id , quốc gia , thành phố cũng như là tên của các sân bay và sắp xếp kết quả theo thứ tự bảng chữ cái của tên sân bay .",
    "query": 'select "id" , "quốc gia" , "thành phố" , "tên" from "sân bay" order by "tên"'
  }
]

class Settings(BaseSettings):
    OPENAI_KEY: str
    OPENAI_URL: str
    OPENAI_MODEL: str = "gemini-2.5-flash"
    DB_IDS: list[str] = DB_IDS
    META_PROMPT: str = META_PROMPT.strip()
    SAMPLE_FOR_FEWSHOT: list = SAMPLE_FOR_FEWSHOT

    model_config = SettingsConfigDict(
        env_file= ".env",
        extra= "ignore"
    )

Config = Settings()
