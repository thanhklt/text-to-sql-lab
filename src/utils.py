import unicodedata

_D_MAP = str.maketrans("đĐ", "dD")


def normalize_text(text: str) -> str:
    """Chuẩn hoá văn bản tiếng Việt: bỏ dấu (đ/Đ thành d/D) và xoá khoảng trắng hai đầu.

    Giữ nguyên chữ hoa, khoảng trắng giữa câu và dấu câu.
    """
    decomposed = unicodedata.normalize("NFD", text.translate(_D_MAP))
    no_accent = "".join(c for c in decomposed if not unicodedata.combining(c))
    return unicodedata.normalize("NFC", no_accent).strip()

if __name__ == "__main__":
    tests = [
        "Test nè mấy bro",
        "Không biết code sao cho sạch",
        "Vibe code là số 1 "
    ]

    for test in tests:
        print(normalize_text(test))
