import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
import csv
import time

BASE_URL = "https://vinmec.com"
LIST_BASE = "https://vinmec.com/vie/chuyen-gia-y-te/"  # trang đầu không có page_1
TOTAL_PAGES = 111

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0 Safari/537.36"
    )
}


def get_soup(url: str) -> BeautifulSoup:
    print(f"▶ Đang crawl trang: {url}")
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    return BeautifulSoup(resp.text, "html.parser")


def extract_doctors_on_page(soup: BeautifulSoup):
    """Lấy (name, url) cho tất cả bác sĩ trên 1 trang list."""
    doctors = []
    for a in soup.select("#doctor-list a.list_name_doctor"):
        href = a.get("href")
        if not href:
            continue
        full_url = urljoin(BASE_URL, href)
        name = a.get_text(strip=True)
        doctors.append((name, full_url))
    return doctors


def crawl_all_doctor_urls():
    doctor_map = {}  # url -> name (tránh trùng)

    for page in range(1, TOTAL_PAGES + 1):
        if page == 1:
            url = LIST_BASE                     # trang đầu KHÔNG có page_1
        else:
            url = f"{LIST_BASE}page_{page}"     # các trang sau: /page_2, /page_3, ...

        try:
            soup = get_soup(url)
        except Exception as e:
            print(f"  ❌ Lỗi lấy trang {page}: {e}")
            continue

        page_doctors = extract_doctors_on_page(soup)
        print(f"  ➕ Trang {page}: {len(page_doctors)} bác sĩ")

        # nếu vì lý do gì đó trang rỗng thì log cho biết (nhưng vẫn tiếp tục)
        if not page_doctors:
            print(f"  ⚠ Trang {page} không tìm thấy bác sĩ nào.")

        for name, doc_url in page_doctors:
            doctor_map.setdefault(doc_url, name)

        time.sleep(1)  # nghỉ 1s cho nhẹ server

    print(f"\n✅ Tổng cộng thu được {len(doctor_map)} bác sĩ.")
    return doctor_map


def save_to_csv(doctor_map, path="vinmec_doctor_urls.csv"):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "url"])
        for url, name in sorted(doctor_map.items(), key=lambda x: x[1]):
            writer.writerow([name, url])
    print(f"💾 Đã lưu vào {path}")


if __name__ == "__main__":
    doctor_map = crawl_all_doctor_urls()
    save_to_csv(doctor_map)
