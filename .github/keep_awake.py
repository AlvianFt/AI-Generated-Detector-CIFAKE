"""Buka aplikasi Streamlit seperti pengunjung biasa dan bangunkan jika tidur."""

import re
import sys
import time

from playwright.sync_api import sync_playwright

URL = "https://cifake-jpeg-robustness.streamlit.app/"
READY_TEXT = "Kualitas JPEG"
TIMEOUT = 600  # detik; pemasangan ulang torch bisa lama


def app_ready(page):
    for frame in page.frames:
        try:
            if frame.get_by_text(READY_TEXT).count():
                return True
        except Exception:
            pass  # frame sedang dimuat ulang
    return False


with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.goto(URL, wait_until="domcontentloaded", timeout=90_000)
    wake = page.get_by_role("button", name=re.compile("get this app back up", re.I))
    deadline = time.time() + TIMEOUT
    clicked = False
    while time.time() < deadline:
        if app_ready(page):
            page.wait_for_timeout(15_000)  # biarkan sesi tercatat sebagai kunjungan
            print("Aplikasi aktif" + (" setelah dibangunkan." if clicked else "."))
            browser.close()
            sys.exit(0)
        if not clicked and wake.count():
            print("Aplikasi tidur, menekan tombol bangun.")
            wake.first.click()
            clicked = True
        page.wait_for_timeout(5_000)
    print("Aplikasi tidak tampil. Isi halaman:", page.inner_text("body")[:500])
    browser.close()
    sys.exit(1)
