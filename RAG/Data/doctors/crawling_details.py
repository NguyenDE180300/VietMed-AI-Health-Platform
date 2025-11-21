import csv
import time
from typing import Dict, List, Optional

import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
import re

BASE_URL = "https://vinmec.com"
INPUT_URLS_CSV = "vinmec_doctor_urls.csv"
OUTPUT_PROFILE_CSV = "vinmec_doctors_profile.csv"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0 Safari/537.36"
    )
}

TIMEOUT_SECONDS = 15
RETRY_LIMIT = 3
DELAY_PROFILE_SECONDS = 1.0


# ========= HTTP UTILS =========

def safe_request(url: str) -> Optional[str]:
    """GET với retry; nếu lỗi nhiều lần thì trả None."""
    for attempt in range(1, RETRY_LIMIT + 1):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT_SECONDS)
            resp.raise_for_status()
            return resp.text
        except Exception as e:
            print(f"  ⚠ Lỗi khi tải {url} (thử {attempt}/{RETRY_LIMIT}): {e}")
            time.sleep(2)
    print(f"  ❌ Bỏ qua {url} vì lỗi quá nhiều lần.")
    return None


# ========= LOAD URL LIST =========

def load_doctor_urls_from_csv(path: str) -> List[Dict[str, str]]:
    """Đọc danh sách URL bác sĩ từ CSV (cột: name, url)."""
    rows: List[Dict[str, str]] = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            url = (row.get("url") or "").strip()
            name = (row.get("name") or "").strip()
            if url:
                rows.append({"name_list": name, "url": url})
    return rows


# ========= HELPERS =========

def extract_paragraph_block(container) -> Optional[str]:
    if not container:
        return None

    ps = container.find_all("p")
    paras = [
        p.get_text("\n", strip=True)
        for p in ps
        if p.get_text(strip=True)
    ]
    if not paras:
        return None
    return "\n".join(paras)


def direct_mt1_texts(container) -> List[str]:
    """
    Lấy text từ các <div class="mt1"> CON TRỰC TIẾP trong container.
    Dùng cho: positions, specialties, services, hospitals...
    """
    if not container:
        return []
    results = []
    for div in container.find_all("div", class_="mt1", recursive=False):
        txt = div.get_text(" ", strip=True)
        if txt:
            results.append(txt)
    return results


# ========= PARSE PROFILE =========

def parse_doctor_profile_full(html: str, url: str, name_list: str) -> Dict[str, str]:
    """
    Parse 1 trang profile bác sĩ theo layout Vinmec, trả về đúng các field yêu cầu.
    """
    soup = BeautifulSoup(html, "html.parser")
    data: Dict[str, str] = {
        "url": url,
        "name_list": name_list or "",
    }

    # ----- ẢNH -----
    avatar = soup.select_one("section.profile_doctor .avar_doctor img")
    if avatar and avatar.get("src"):
        src_raw = avatar.get("src", "").strip()
        data["avatar_url"] = urljoin(BASE_URL, src_raw)

    # ----- HỌC VỊ -----
    degree_div = soup.select_one(
        "section.profile_doctor .avar_doctor .flex-one > div.bold.cl-blue"
    )
    if not degree_div:
        degree_div = soup.select_one("section.profile_doctor .avar_doctor .bold.cl-blue")
    if degree_div:
        degree_text = degree_div.get_text(" ", strip=True)
        degree_text = " ".join(degree_text.split())  # normalize space
        data["hoc_vi"] = degree_text

    # ----- TÊN HIỂN THỊ TRONG PROFILE -----
    name_div = soup.select_one(
        "section.profile_doctor .avar_doctor .f22.bold.cl-blue"
    )
    if name_div:
        data["name_profile"] = name_div.get_text(strip=True)

    # ----- LINK ĐĂNG KÝ KHÁM -----
    book_a = soup.select_one("section.profile_doctor .btn_book_detail_doctor")
    if book_a and book_a.get("href"):
        data["booking_url"] = urljoin(BASE_URL, book_a["href"])

    # ----- GIỚI THIỆU (desc_detail hoặc .cms, đầy đủ <p>) -----
    desc_section = (
        soup.select_one("section.profile_doctor .desc_detail")
        or soup.select_one("section.profile_doctor .cms")
        or soup.select_one(".cms")
    )
    intro_text = extract_paragraph_block(desc_section)
    if intro_text:
        data["gioi_thieu"] = intro_text

    # ----- CHỨC VỤ (#positions) -----
    pos_container = soup.select_one("#positions")
    pos_lines = direct_mt1_texts(pos_container)
    if pos_lines:
        data["chuc_vu"] = "\n".join(pos_lines)

    # ----- CHUYÊN KHOA (#specialties) -----
    spec_container = soup.select_one("#specialties")
    specs = direct_mt1_texts(spec_container)
    if specs:
        data["chuyen_khoa"] = ", ".join(specs)

    # ----- NƠI LÀM VIỆC (#hospitals) -----
    hosp_container = soup.select_one("#hospitals")
    if hosp_container:
        hosp_names = []
        for d in hosp_container.find_all("div", class_="mt1", recursive=False):
            a = d.find("a")
            if a:
                txt = a.get_text(" ", strip=True)
            else:
                txt = d.get_text(" ", strip=True)
            if txt:
                hosp_names.append(txt)
        if hosp_names:
            data["noi_lam_viec"] = "; ".join(hosp_names)

    # ----- DỊCH VỤ (#services) -----
    services_container = soup.select_one("#services")
    services = direct_mt1_texts(services_container)
    if services:
        data["dich_vu"] = "; ".join(services)

    # ----- QUÁ TRÌNH ĐÀO TẠO (#educations, có nhiều <p>) -----
    edu_container = soup.select_one("#educations .content")
    edu_text = extract_paragraph_block(edu_container)
    if edu_text:
        data["qua_trinh_dao_tao"] = edu_text

    # ----- KINH NGHIỆM LÀM VIỆC (#experience, nhiều <p>) -----
    exp_container = soup.select_one("#experience .content")
    exp_text = extract_paragraph_block(exp_container)
    if exp_text:
        data["kinh_nghiem_lam_viec"] = exp_text

    # ----- THÀNH VIÊN CÁC TỔ CHỨC (#member_of, thường là <p>) -----
    member_container = soup.select_one("#member_of .content")
    member_text = extract_paragraph_block(member_container)
    if member_text:
        data["to_chuc_thanh_vien"] = member_text

    # ----- GIẢI THƯỞNG (#awards, có thể là <p> hoặc <li>) -----
    awards_container = soup.select_one("#awards .content")
    awards_text = extract_paragraph_block(awards_container)
    if not awards_text and awards_container:
        items = [
            li.get_text(" ", strip=True)
            for li in awards_container.find_all("li")
            if li.get_text(strip=True)
        ]
        if items:
            awards_text = "\n".join(items)
    if awards_text:
        data["giai_thuong"] = awards_text

    # ----- CÔNG TRÌNH NGHIÊN CỨU / SÁCH BÁO (#books, có thể p hoặc li) -----
    books_container = soup.select_one("#books .content")
    books_text = extract_paragraph_block(books_container)
    if not books_text and books_container:
        items = [
            li.get_text(" ", strip=True)
            for li in books_container.find_all("li")
            if li.get_text(strip=True)
        ]
        if items:
            books_text = "\n".join(items)
    if books_text:
        data["cong_trinh_nghien_cuu"] = books_text

    return data


# ========= MAIN =========

def crawl_profiles_full():
    doctor_list = load_doctor_urls_from_csv(INPUT_URLS_CSV)
    print(f"📄 Có {len(doctor_list)} URL bác sĩ cần crawl profile.\n")

    all_rows: List[Dict[str, str]] = []

    for idx, doc in enumerate(doctor_list, start=1):
        name_list = doc["name_list"]
        url = doc["url"]
        print(f"[{idx}/{len(doctor_list)}] PROFILE: {url} ({name_list})")

        html = safe_request(url)
        if not html:
            print("  ⚠ Không lấy được HTML profile, bỏ qua.")
            continue

        try:
            prof = parse_doctor_profile_full(html, url, name_list)
        except Exception as e:
            print(f"  ❌ Lỗi parse profile: {e}")
            continue

        all_rows.append(prof)
        time.sleep(DELAY_PROFILE_SECONDS)

    if not all_rows:
        print("❌ Không có dữ liệu profile để lưu.")
        return

    # Ghi đúng các field bạn yêu cầu, nếu thiếu thì để rỗng
    fieldnames = [
        "url",
        "name_list",
        "name_profile",
        "hoc_vi",
        "avatar_url",
        "booking_url",
        "gioi_thieu",
        "chuc_vu",
        "chuyen_khoa",
        "noi_lam_viec",
        "dich_vu",
        "qua_trinh_dao_tao",
        "kinh_nghiem_lam_viec",
        "to_chuc_thanh_vien",
        "giai_thuong",
        "cong_trinh_nghien_cuu",
    ]

    with open(OUTPUT_PROFILE_CSV, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})

    print(f"\n✅ Đã lưu {len(all_rows)} hồ sơ bác sĩ vào: {OUTPUT_PROFILE_CSV}")


if __name__ == "__main__":
    crawl_profiles_full()
