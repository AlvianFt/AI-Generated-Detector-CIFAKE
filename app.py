"""Aplikasi Streamlit: deteksi citra REAL vs FAKE (CIFAKE) sebelum dan sesudah kompresi JPEG."""

import base64
import hashlib
import io
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps
from torch import nn

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
SAMPLE_DIR = ROOT / "contoh"

SEEDS = [42, 123, 2026]
MODELS = {
    "M1": "Tanpa augmentasi JPEG",
    "M2": "Augmentasi JPEG ringan (Q 95, 85, 75)",
    "M3": "Augmentasi JPEG lebih luas (Q 95, 85, 75, 50, 30)",
}
MODEL_SHORT = {"M1": "Tanpa augmentasi", "M2": "Aug. Q95–75", "M3": "Aug. Q95–30"}
# Pengaturan encoder sama dengan notebook eksperimen.
JPEG_OPTIONS = {"subsampling": 2, "optimize": False, "progressive": False}
CONDITION_ORDER = ["as_is", "Q95", "Q85", "Q75", "Q50", "Q30", "Q10"]
CONDITION_LABEL = {"as_is": "Asli", **{c: c for c in CONDITION_ORDER[1:]}}
MODEL_COLORS = ["#98a2b3", "#3f78e0", "#f2a900"]


class SmallCNN(nn.Module):
    """Arsitektur yang sama dengan notebook dan aplikasi.py."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, images):
        return self.layers(images).squeeze(1)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@st.cache_resource(show_spinner="Memuat model…")
def load_checkpoint(name, seed):
    folder = MODEL_DIR / f"{name}_seed{seed}"
    info = json.loads((folder / "selesai.json").read_text(encoding="utf-8"))
    weights = folder / "best.pt"
    if (
        (info["model"], info["seed"]) != (name, seed)
        or file_hash(weights) != info["checkpoint_sha256"]
        or file_hash(MODEL_DIR / "protokol_minggu9.json") != info["run_metadata"]["protocol_sha256"]
    ):
        raise RuntimeError(f"Checkpoint {name} seed {seed} tidak cocok dengan protokol.")
    model = SmallCNN()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval(), float(info["threshold"])


def read_image(source):
    with Image.open(source) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        size = rgb.size
        if size != (32, 32):
            rgb = rgb.resize((32, 32), Image.Resampling.LANCZOS)
        return np.array(rgb, dtype=np.uint8), size


def jpeg_image(pixels, quality):
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="JPEG", quality=int(quality), **JPEG_OPTIONS)
    byte_count = buffer.tell()
    buffer.seek(0)
    with Image.open(buffer) as image:
        return np.array(image.convert("RGB"), dtype=np.uint8), byte_count


@torch.inference_mode()
def fake_scores(model, *images):
    batch = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float().div(255)
    return torch.sigmoid(model(batch)).numpy().astype(float)


# ---------------------------------------------------------------- tampilan
# Tema detektif: adegan malam, panel berkepala warna, tombol tebal, maskot dan hasil beranimasi.

INK, MUTED, LINE, YELLOW = "#1f2a44", "#5c667a", "#dfe3ea", "#ffc52e"
REAL_C, FAKE_C = "#16854a", "#d5352f"
STRIP_QUALITIES = [None, 50, 30, 20, 10, 5, 1]


def data_uri(image, fmt="PNG"):
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buffer.getvalue()).decode()


@st.cache_data
def evidence_strip():
    """Satu citra uji yang sama pada kualitas JPEG yang makin rendah."""
    pixels, _ = read_image(SAMPLE_DIR / "FAKE_Mobil.jpg")
    cells = []
    for quality in STRIP_QUALITIES:
        shown = pixels if quality is None else jpeg_image(pixels, quality)[0]
        image = Image.fromarray(shown).resize((128, 128), Image.Resampling.NEAREST)
        cells.append(f'<figure><img src="{data_uri(image)}" alt=""><figcaption>'
                     f'{"Asli" if quality is None else f"Q{quality}"}</figcaption></figure>')
    return "".join(cells)


@st.cache_data
def night_scene():
    """Latar kota malam: gedung dan jendela yang berkedip."""
    rng = np.random.default_rng(7)
    shapes, x = [], 0
    while x < 1200:
        width, height = int(rng.integers(60, 120)), int(rng.integers(50, 150))
        shapes.append(f'<rect x="{x}" y="{300 - height}" width="{width}" height="{height}" fill="#1b3a72"/>')
        for wx in range(x + 12, x + width - 14, 20):
            for wy in range(300 - height + 14, 290, 26):
                if rng.random() < 0.32:
                    shapes.append(f'<rect class="w" style="animation-delay:-{rng.random() * 9:.1f}s" x="{wx}" '
                                  f'y="{wy}" width="8" height="12" rx="1.5" fill="#ffd95e"/>')
        x += width + int(rng.integers(0, 14))
    stars = "".join(
        f'<circle class="s" style="animation-delay:-{rng.random() * 4:.1f}s" cx="{rng.integers(0, 1200)}" '
        f'cy="{rng.integers(6, 120)}" r="{rng.choice([1.5, 2, 2.6])}" fill="#fff"/>' for _ in range(34))
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 300" preserveAspectRatio="xMidYMax slice"
 width="1200" height="300"><style>.w{{animation:w 9s steps(1) infinite}}.s{{animation:s 4s ease-in-out infinite}}
@keyframes w{{0%{{opacity:.85}}60%{{opacity:.12}}80%{{opacity:.85}}}}@keyframes s{{50%{{opacity:.2}}}}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}}}</style>
<circle cx="820" cy="42" r="21" fill="#ffe9a8"/><circle cx="812" cy="36" r="4.5" fill="#f1d27c"/><circle cx="827" cy="49" r="6" fill="#f1d27c"/>{stars}{"".join(shapes)}</svg>"""
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def svg_uri(body, width, height):
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width * 2}" height="{height * 2}">{body}</svg>'
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


# Barang bukti yang melayang di adegan pembuka.
PROPS = {
    "kamera": ('<rect x="4" y="16" width="62" height="42" rx="9" fill="#f0705f"/><path d="M22 16l5-9h16l5 9z" fill="#c94a3b"/>'
               '<circle cx="35" cy="37" r="15" fill="#fff"/><circle cx="35" cy="37" r="9" fill="#1f2a44"/>'
               '<circle cx="31" cy="33" r="3" fill="#fff"/><circle cx="57" cy="25" r="3" fill="#ffd95e"/>', 70, 62),
    "sidik": ('<rect x="4" y="3" width="50" height="62" rx="8" fill="#fff"/><g fill="none" stroke="#8450d0" stroke-width="3.4" '
              'stroke-linecap="round"><path d="M16 38V28a13 13 0 0 1 26 0v12"/><path d="M22 44V29a7 7 0 0 1 14 0v17"/>'
              '<path d="M29 29v20"/></g><path d="M14 57h30" stroke="#c9ced8" stroke-width="4" stroke-linecap="round"/>', 58, 68),
    "jejak": ('<g fill="#ffd95e"><ellipse cx="17" cy="20" rx="10" ry="15"/><rect x="9" y="38" width="15" height="13" rx="6"/>'
              '<ellipse cx="45" cy="36" rx="10" ry="15"/><rect x="38" y="54" width="15" height="13" rx="6"/></g>', 60, 70),
    "label": ('<path d="M6 22L24 5h42a6 6 0 0 1 6 6v24a6 6 0 0 1-6 6H24z" fill="#6fe3a1"/><circle cx="23" cy="23" r="4.5" fill="#1b3a72"/>'
              '<path d="M42 17a7 7 0 1 1 9 7q-3 1-3 4" fill="none" stroke="#14532f" stroke-width="4.5" stroke-linecap="round"/>'
              '<circle cx="48" cy="34" r="2.8" fill="#14532f"/>', 76, 46),
}


def wave(color, flip=False):
    turn = ' transform="matrix(1 0 0 -1 0 80)"' if flip else ""
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1440 80" preserveAspectRatio="none" width="1440" height="80">'
           f'<path{turn} d="M0 34C190-8 380 4 620 34s470 52 820 2v44H0z" fill="{color}"/></svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def lens_icon():
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48" width="96" height="96">'
           '<path d="M31 31l12 12" stroke="#8b5a2b" stroke-width="8" stroke-linecap="round"/>'
           '<circle cx="20" cy="20" r="15" fill="#d9effb" stroke="#1f2a44" stroke-width="5"/>'
           '<path d="M12 20a8 8 0 0 1 7-8" stroke="#fff" stroke-width="4" fill="none" stroke-linecap="round"/></svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


@st.cache_data
def sample_card_css():
    """Foto mini pada tiap tombol contoh; urutannya sama dengan daftar tombol."""
    rules = []
    for index, path in enumerate(sorted(SAMPLE_DIR.glob("*.jpg")), 1):
        image = Image.open(path).convert("RGB").resize((96, 96), Image.Resampling.NEAREST)
        rules.append(f'[aria-label="Pilih contoh"][role="radiogroup"] button:nth-of-type({index})::before'
                     f'{{ background-image: url({data_uri(image)}); }}')
    return "\n".join(rules)


@st.cache_data
def experiment_table():
    table = pd.read_csv(MODEL_DIR / "ringkasan_metrik.csv")
    return table[table["threshold_type"] == "validation"].copy()


def metric_value(condition, model, column="macro_f1_mean"):
    table = experiment_table()
    row = table[(table["condition"] == condition) & (table["model"] == model)]
    return float(row[column].iloc[0])


def detective_svg(mood="happy"):
    """Maskot buatan sendiri: detektif berkepala kaca pembesar. Mood: happy, shock, think, search."""
    ink, coat, coat_dark, hat = "#1f2a44", "#d99a3d", "#b87b26", "#8b5a2b"
    look = {"happy": (3, 2), "shock": (0, 0), "think": (6, -5), "search": (6, 3)}[mood]
    radius, pupil = (16, 5) if mood == "shock" else (14, 7)
    eyes = "".join(
        f'<g class="eye"><circle cx="{x}" cy="104" r="{radius}" fill="#fff" stroke="{ink}" stroke-width="4"/>'
        f'<g class="pupil"><circle cx="{x + look[0]}" cy="{104 + look[1]}" r="{pupil}" fill="{ink}"/>'
        f'<circle cx="{x + look[0] + 2}" cy="{102 + look[1]}" r="2" fill="#fff"/></g></g>' for x in (79, 121))
    mouth = {
        "happy": f'<path d="M84 126q16 17 32 0z" fill="{ink}" stroke="{ink}" stroke-width="4" stroke-linejoin="round"/>'
                 '<path d="M93 133q7 4 14 0" stroke="#ff8f85" stroke-width="4" fill="none" stroke-linecap="round"/>',
        "search": f'<path d="M88 130q14 9 26-2" stroke="{ink}" stroke-width="5" fill="none" stroke-linecap="round"/>',
        "shock": f'<ellipse cx="100" cy="133" rx="7" ry="9" fill="{ink}"/>',
        "think": f'<path d="M90 132q8-5 19 1" stroke="{ink}" stroke-width="5" fill="none" stroke-linecap="round"/>',
    }[mood]
    hat_shift = -9 if mood == "shock" else 0
    arm = {
        "happy": '<path d="M150 192q24-6 24-34" stroke="{c}" stroke-width="18" fill="none" stroke-linecap="round"/>'
                 '<circle cx="174" cy="152" r="10" fill="#ffd9b0" stroke="{i}" stroke-width="4"/>'
                 '<path d="M174 143v-14" stroke="{i}" stroke-width="13" stroke-linecap="round"/>'
                 '<path d="M174 143v-14" stroke="#ffd9b0" stroke-width="6" stroke-linecap="round"/>',
        "shock": '<path d="M148 190q26 0 26-26" stroke="{c}" stroke-width="18" fill="none" stroke-linecap="round"/>'
                 '<circle cx="174" cy="156" r="11" fill="#ffd9b0" stroke="{i}" stroke-width="4"/>'
                 '<path d="M52 190q-26 0-26-26" stroke="{c}" stroke-width="18" fill="none" stroke-linecap="round"/>'
                 '<circle cx="26" cy="156" r="11" fill="#ffd9b0" stroke="{i}" stroke-width="4"/>',
        "think": '<path d="M148 200q14-14-14-36" stroke="{c}" stroke-width="18" fill="none" stroke-linecap="round"/>'
                 '<circle cx="130" cy="160" r="11" fill="#ffd9b0" stroke="{i}" stroke-width="4"/>',
        "search": '<path d="M148 200q20 0 26-20" stroke="{c}" stroke-width="18" fill="none" stroke-linecap="round"/>'
                  '<path d="M160 178l34-12 8 20-34 12z" fill="#5b6780" stroke="{i}" stroke-width="4" stroke-linejoin="round"/>'
                  '<path d="M192 160l12-4 12 32-12 4z" fill="#ffd95e" stroke="{i}" stroke-width="4" stroke-linejoin="round"/>'
                  '<circle cx="174" cy="184" r="11" fill="#ffd9b0" stroke="{i}" stroke-width="4"/>',
    }[mood].format(c=coat_dark, i=ink)
    arm = f'<g class="arm">{arm}</g>'
    move = {
        "happy": ".m-MOOD .all{animation:hop .55s ease-out 2,m-bob 2.6s ease-in-out 1.1s infinite}"
                 ".m-MOOD .arm{animation:wave .5s ease-in-out 4;transform-origin:150px 200px}"
                 ".m-MOOD .hat{animation:tip .7s ease-out .1s}",
        "shock": ".m-MOOD .all{animation:shake .09s linear 7,m-bob 2.2s ease-in-out .7s infinite}"
                 ".m-MOOD .hat{animation:m-fly 1s cubic-bezier(.3,1.5,.6,1)}"
                 ".m-MOOD .arm{animation:panic .22s ease-in-out infinite alternate}",
        "think": ".m-MOOD .all{animation:m-sway 3s ease-in-out infinite;transform-origin:100px 230px}",
        "search": ".m-MOOD .all{animation:m-bob 2.6s ease-in-out infinite}"
                  ".m-MOOD .arm{animation:m-beam 5s ease-in-out infinite;transform-origin:150px 200px}",
    }[mood].replace("MOOD", mood)
    style = f"""<style>
.maskot .eye,.m-{mood} .eye{{transform-box:fill-box;transform-origin:center;animation:m-blink 3.4s infinite}}
{move}
@keyframes m-blink{{0%,92%,100%{{transform:scaleY(1)}}95%{{transform:scaleY(.08)}}}}
@keyframes m-bob{{50%{{transform:translateY(5px)}}}}
@keyframes m-hop{{40%{{transform:translateY(-16px)}}}}
@keyframes m-wave{{50%{{transform:rotate(-14deg)}}}}
@keyframes m-tip{{45%{{transform:translateY(-16px) rotate(-10deg)}}}}
@keyframes m-shake{{25%{{transform:translateX(-6px)}}75%{{transform:translateX(6px)}}}}
@keyframes m-fly{{35%{{transform:translateY(-30px) rotate(12deg)}}}}
@keyframes m-panic{{to{{transform:translateY(-7px)}}}}
@keyframes m-sway{{0%,100%{{transform:rotate(-2.5deg)}}50%{{transform:rotate(3deg)}}}}
@keyframes m-beam{{0%,100%{{transform:rotate(-9deg)}}50%{{transform:rotate(9deg)}}}}
@media (prefers-reduced-motion:reduce){{.m-{mood} *{{animation:none!important}}}}
</style>"""
    behind, front = ("", arm) if mood == "think" else (arm, "")
    return f"""<svg xmlns="http://www.w3.org/2000/svg" class="m-{mood}" viewBox="0 -34 222 264" width="444" height="528">
{style}<g class="all">{behind}
<path d="M42 230q0-56 40-64h36q40 8 40 64z" fill="{coat}"/>
<path d="M82 166l18 34 18-34z" fill="#fff"/>
<path d="M100 176l-8 9 5 27h6l5-27z" fill="#e0413a"/>
<path d="M82 160l-18 14 22 30 14-6zM118 160l18 14-22 30-14-6z" fill="{coat_dark}"/>
<circle cx="100" cy="220" r="4" fill="{ink}"/>
<rect x="90" y="150" width="20" height="20" rx="4" fill="{ink}"/>
<circle cx="100" cy="104" r="53" fill="#d9effb" stroke="{ink}" stroke-width="10"/>
<path d="M62 126a42 42 0 0 0 12 15" stroke="#fff" stroke-width="7" fill="none" stroke-linecap="round"/>
{eyes}{mouth}
<g class="hat"><g transform="translate(0 {hat_shift}) rotate(-5 100 60)">
<path d="M58 62q0-48 24-50 18 9 36 0 24 2 24 50z" fill="{hat}"/>
<path d="M57 60q1-10 2-16 41-10 82 0 1 6 2 16z" fill="{ink}"/>
<path d="M26 66q-4-12 14-12 60-8 120 0 18 0 14 12-3 10-20 7-54-10-108 0-17 3-20-7z" fill="{hat}"/>
</g></g>{front}</g>
</svg>"""


def detective(mood):
    """Maskot sebagai <img> data-URI (st.html membuang elemen <svg> langsung)."""
    uri = "data:image/svg+xml;base64," + base64.b64encode(detective_svg(mood).encode()).decode()
    return f'<img class="maskot" src="{uri}" alt="Detektif kaca pembesar">'


def css():
    st.html(f"""
<style>
  /* bar bawaan Streamlit (Share, bintang, pensil, GitHub, menu) disembunyikan */
  [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"] {{ display: none !important; }}
  [data-testid="stMain"] {{ overflow-x: hidden; }}
  [data-testid="stAppViewContainer"] {{ background: #e6f2fd; }}
  .block-container {{ padding-top: 0 !important; padding-bottom: 0 !important; max-width: 1140px; }}

  /* navigasi */
  .stTabs [role="tablist"] {{ gap: 12px; justify-content: center; border: 0 !important; box-shadow: none !important;
    padding: 4px 0 10px; }}
  .stTabs [role="tablist"]::before, .stTabs [role="tablist"]::after {{ display: none !important; }}
  .stTabs [role="tab"] {{ height: 50px; padding: 0 24px; background: #fff; border: 0; border-radius: 14px;
    box-shadow: 0 4px 0 #c3dbf1; transition: transform .1s, box-shadow .1s, background .15s; }}
  .stTabs [role="tab"] p {{ font-weight: 900; font-size: 17px; color: {INK}; }}
  .stTabs [role="tab"]:hover {{ background: #f3f9ff; transform: translateY(-2px); box-shadow: 0 6px 0 #c3dbf1; }}
  .stTabs [role="tab"]:active {{ transform: translateY(4px); box-shadow: 0 0 0 #c3dbf1; }}
  .stTabs [role="tab"][aria-selected="true"] {{ background: {YELLOW}; box-shadow: 0 4px 0 #d79a00;
    animation: pop .4s cubic-bezier(.3,1.6,.5,1); }}
  .stTabs [role="tab"] > :not([data-testid="stMarkdownContainer"]) {{ display: none; }}
  [role="tabpanel"] {{ animation: rise .4s ease-out; }}
  .stTabs [role="tab"] p {{ font-weight: 800; font-size: 17px; color: {MUTED}; }}
  .stTabs [role="tab"][aria-selected="true"] {{ border-bottom-color: {YELLOW}; }}
  .stTabs [role="tab"][aria-selected="true"] p {{ color: {INK}; }}

  /* tombol pilihan: tebal, turun saat ditekan */
  [data-testid="stButtonGroup"] button {{ background: #fff !important; color: {INK} !important;
    border: 2px solid {LINE} !important; border-bottom-width: 4px !important; border-radius: 12px !important;
    min-height: 42px; margin: 0 !important; }}
  [data-testid="stButtonGroup"] button p {{ font-weight: 700; color: {INK}; }}
  [data-testid="stButtonGroup"] button:hover {{ background: #f5f7fa !important; }}
  [data-testid="stButtonGroup"] button[aria-checked="true"] {{ background: #fff0c4 !important;
    border-color: #e5a100 !important; }}
  [data-testid="stButtonGroup"] button {{ transition: transform .12s, border-color .15s, background .15s; }}
  [data-testid="stButtonGroup"] button:hover {{ transform: translateY(-3px); }}
  [data-testid="stButtonGroup"] button:active {{ transform: translateY(3px) scale(.96); transition-duration: .04s; }}
  [data-testid="stButtonGroup"] button[aria-checked="true"] {{ animation: pop .42s cubic-bezier(.3,1.6,.5,1); }}
  [data-testid="stButtonGroup"] [role="radiogroup"] {{ gap: 8px; flex-wrap: wrap; }}

  /* contoh sebagai kartu foto */
  [aria-label="Pilih contoh"][role="radiogroup"] {{ display: grid !important; gap: 10px !important;
    grid-template-columns: repeat(auto-fill, minmax(108px, 1fr)); width: 100%; }}
  .st-key-step1 [data-testid="stElementContainer"], .st-key-step1 [data-testid="stButtonGroup"],
  .st-key-step1 [data-testid="stButtonGroup"] > div {{ width: 100% !important; max-width: none; }}
  [aria-label="Pilih contoh"][role="radiogroup"] button {{ flex-direction: column; height: auto; width: 100%;
    max-width: none; padding: 10px 6px 8px; gap: 6px; }}
  [aria-label="Pilih contoh"][role="radiogroup"] button::before {{ content: ""; width: 66px; height: 66px;
    border-radius: 10px; background-size: cover; image-rendering: pixelated; transition: transform .2s; }}
  [aria-label="Pilih contoh"][role="radiogroup"] button:hover::before {{ transform: rotate(-4deg) scale(1.08); }}
  [aria-label="Pilih contoh"][role="radiogroup"] button[aria-checked="true"]::before {{ animation: wiggle .5s ease-out; }}
  {sample_card_css()}

  /* radio dan slider */
  [data-testid="stRadio"] [role="radiogroup"] label {{ transition: transform .12s; }}
  [data-testid="stRadio"] [role="radiogroup"] label:hover {{ transform: translateY(-2px); }}
  [data-testid="stRadio"] [role="radiogroup"] label:active {{ transform: scale(.94); }}
  [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {{ animation: pop .4s cubic-bezier(.3,1.6,.5,1); }}
  [data-testid="stSlider"] {{ padding-top: 14px; }}
  [data-testid="stSlider"] div:has(> [data-testid="stSliderThumbValue"]) {{ width: 46px; height: 46px; border-radius: 0;
    background: url({lens_icon()}) center / contain no-repeat !important; box-shadow: none !important; cursor: grab;
    transition: scale .15s, rotate .15s; }}
  [data-testid="stSlider"] div:has(> [data-testid="stSliderThumbValue"]):hover {{ scale: 1.15; }}
  [data-testid="stSlider"] div:has(> [data-testid="stSliderThumbValue"]):active {{ scale: 1.3; rotate: -14deg; cursor: grabbing; }}
  [data-testid="stSliderThumbValue"] {{ top: -22px !important; }}
  [data-testid="stSliderThumbValue"], [data-testid="stSliderThumbValue"] * {{ color: {INK} !important; font-weight: 900;
    font-size: 17px; }}
  [data-testid="stExpander"] details {{ background: #fff; transition: transform .15s; }}
  [data-testid="stExpander"] summary:hover {{ transform: translateX(4px); }}
  [data-testid="stExpander"] summary {{ transition: transform .15s; }}

  /* panel langkah */
  .st-key-step1, .st-key-step2, .st-key-step3, .st-key-compare, .st-key-chartpanel {{
    background: #fff; border-radius: 18px; padding: 0 20px 20px; gap: 12px; border: 0;
    box-shadow: 0 5px 0 #c3dbf1; animation: rise .5s ease-out both; }}
  .st-key-step2 {{ animation-delay: .08s; }} .st-key-step3 {{ animation-delay: .16s; }}
  .st-key-compare {{ animation-delay: .24s; }}
  .stephead {{ --c: #2470cf; --d: #1a559f; display: flex; align-items: center; gap: 14px; margin: 0 -20px 6px;
    padding: 12px 20px; background: var(--c); border-bottom: 5px solid var(--d); border-radius: 18px 18px 0 0; }}
  .st-key-step2 .stephead {{ --c: #8450d0; --d: #633aa1; }} .st-key-step3 .stephead {{ --c: #0d857f; --d: #09635f; }}
  .st-key-compare .stephead {{ --c: #c8462f; --d: #983320; }}
  .stephead .no {{ flex: none; background: #fff; color: var(--d); font-weight: 900; font-size: 18px; width: 36px;
    height: 36px; border-radius: 50%; display: grid; place-items: center; }}
  [class*="st-key-"]:hover > * .stephead .no, .stephead:hover .no {{ animation: wiggle .5s; }}
  .stephead .t {{ font-weight: 900; font-size: 19px; line-height: 1.25; color: #fff; }}
  .stephead .t span {{ display: block; color: #fff; font-weight: 600; font-size: 14px; }}

  /* pembuka: adegan malam, senter menyapu deretan barang bukti */
  .bleed {{ position: relative; width: 100vw; margin-left: calc(50% - 50vw); }}
  .hero {{ position: relative; overflow: hidden; background: #264c8e; margin-bottom: 8px; padding: 30px 24px 0; }}
  .hero .in {{ position: relative; max-width: 1092px; margin: 0 auto; display: grid;
    grid-template-columns: 360px minmax(0, 1fr); gap: 24px; align-items: end;
    min-height: clamp(520px, calc(100vh - 150px), 860px); }}
  .hero .who {{ position: relative; z-index: 2; margin-bottom: 40px; }}
  .hero .wave {{ position: absolute; z-index: 3; left: 0; bottom: -1px; width: 100%; height: 74px; display: block; }}
  .hero .bubble {{ width: max-content; max-width: 300px; margin: 0 auto 14px; border: 0; font-weight: 800; font-size: 16px;
    transform-origin: 50% 110%; text-align: center; }}
  .hero .bubble::after {{ left: calc(50% - 7px); bottom: -7px; border: 0; }}
  .prop {{ position: absolute; z-index: 1; animation: float 4.4s ease-in-out infinite; }}
  .hero > .city {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; object-position: bottom; }}
  .maskot {{ height: auto; cursor: pointer; overflow: visible; }}
  .hero .maskot {{ width: 340px; display: block; margin: 0 auto -8px; transition: scale .15s; transform-origin: bottom; }}
  .hero .maskot:hover {{ scale: 1.05; }} .hero .maskot:active {{ scale: 1.1 .88; }}
  .hero .copy {{ position: relative; z-index: 2; align-self: center; padding: 20px 0 70px; }}
  .hero h1 {{ font-size: 60px !important; font-weight: 900 !important; line-height: 1.05; margin: 0; padding: 0;
    letter-spacing: -.01em; color: #fff; }}
  .hero h1 span {{ display: inline-block; animation: drop .6s cubic-bezier(.3,1.5,.5,1) both .25s; }}
  .hero h1 .r {{ color: #6fe3a1; }} .hero h1 .f {{ color: #ff9a92; animation-delay: .45s; }}
  .hero p {{ font-size: 19px; line-height: 1.5; margin: 8px 0 26px; color: #fff; max-width: 56ch; }}
  .strip {{ position: relative; display: grid; grid-template-columns: repeat(7, minmax(0, 90px)); gap: 12px; }}
  .strip::before {{ content: ""; position: absolute; left: -12px; right: 0; top: -9px; height: 3px; background: #ff6b5e;
    border-radius: 2px; }}
  .strip figure {{ position: relative; margin: 0; background: #fff; border-radius: 6px; padding: 5px 5px 2px;
    transform-origin: 50% -9px; animation: swing 3.6s ease-in-out infinite alternate; }}
  .strip figure:nth-child(even) {{ animation-duration: 4.3s; animation-direction: alternate-reverse; }}
  .strip figure:hover {{ animation-play-state: paused; scale: 1.18; z-index: 3; }}
  .strip figure {{ transition: scale .18s; }}
  .strip figure::before {{ content: ""; position: absolute; left: calc(50% - 5px); top: -13px; width: 10px; height: 14px;
    border-radius: 3px; background: #ffc52e; }}
  .strip img {{ width: 100%; aspect-ratio: 1; display: block; border-radius: 3px; image-rendering: pixelated; }}
  .strip figcaption {{ font-size: 13px; font-weight: 800; color: {INK}; text-align: center; line-height: 1.5; }}
  .beam {{ position: absolute; z-index: 1; left: 336px; bottom: 116px; width: 1100px; height: 300px; margin-bottom: -150px;
    background: linear-gradient(90deg, rgba(255,226,122,.55), rgba(255,226,122,0) 90%); pointer-events: none;
    clip-path: polygon(0 45%, 100% 0, 100% 100%, 0 55%); transform-origin: 0 50%;
    animation: beam 5s ease-in-out infinite; }}

  /* ringkasan prediksi (kolom kanan) */
  [data-testid="stColumn"]:has(.st-key-ringkasan) {{ position: sticky; top: 20px; align-self: flex-start; }}
  .summary, .scorecard {{ position: relative; background: #fff; border-radius: 18px; padding: 16px;
    box-shadow: 0 5px 0 #c3dbf1; }}
  .talk {{ display: grid; grid-template-columns: 112px minmax(0, 1fr); gap: 14px; align-items: end; padding: 0 6px; }}
  .talk .maskot {{ width: 112px; display: block; margin-bottom: -4px; transform-origin: bottom; transition: scale .15s; }}
  .talk .maskot:hover {{ scale: 1.06; }} .talk .maskot:active {{ scale: 1.12 .86; }}
  .bubble {{ transform-origin: 0 80%; animation: bubble .45s cubic-bezier(.3,1.5,.5,1) both .1s; position: relative; border: 2px solid #c3dbf1; border-radius: 16px; padding: 11px 14px; margin-bottom: 20px;
    background: #fff; font-size: 15px; line-height: 1.4; color: {INK}; align-self: center; }}
  .bubble b {{ display: block; font-weight: 900; font-size: 17px; }}
  .bubble::after {{ content: ""; position: absolute; left: -9px; bottom: 18px; width: 14px; height: 14px; background: #fff;
    border: 2px solid #c3dbf1; border-width: 0 0 2px 2px; transform: rotate(45deg); }}
  .summary .head {{ font-weight: 900; font-size: 17px; color: {INK}; margin-bottom: 10px; }}
  .pair {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }}
  .shot img {{ width: 100%; aspect-ratio: 1; border-radius: 12px; image-rendering: pixelated; display: block; }}
  .shot .pic {{ position: relative; overflow: hidden; border-radius: 12px; animation: flip .45s ease-out both; }}
  .shot + .shot .pic {{ animation-delay: .12s; }}
  .shot .pic::after {{ content: ""; position: absolute; left: 0; right: 0; top: 0; height: 34%; opacity: 0;
    background: linear-gradient(rgba(255,214,79,0), rgba(255,214,79,.75)); border-bottom: 4px solid #ffc52e;
    animation: scan .7s ease-in-out .25s; }}
  .shot .cap {{ font-size: 13px; font-weight: 600; color: {MUTED}; margin-top: 8px; }}
  .shot .v {{ transform-origin: 0 50%; animation: stamp .35s cubic-bezier(.2,1.4,.5,1) both .7s; font-weight: 900; font-size: 26px; line-height: 1.15; }}
  .v.REAL {{ color: {REAL_C}; }} .v.FAKE {{ color: {FAKE_C}; }}
  .meter {{ position: relative; height: 10px; background: #e9ecf1; border-radius: 5px; margin: 8px 0 6px; }}
  .meter i {{ transform-origin: 0 50%; animation: fill .6s ease-out both .6s; position: absolute; inset: 0 auto 0 0; border-radius: 5px; }}
  .meter i.REAL {{ background: {REAL_C}; }} .meter i.FAKE {{ background: {FAKE_C}; }}
  .meter u {{ position: absolute; top: -3px; bottom: -3px; width: 3px; border-radius: 2px; background: {INK}; }}
  .shot .s {{ font-size: 13px; color: {INK}; display: flex; flex-wrap: wrap; column-gap: 10px;
    justify-content: space-between; }}
  .truth {{ font-size: 14px; color: {MUTED}; margin-top: 12px; display: flex; flex-wrap: wrap; column-gap: 12px;
    justify-content: space-between; }}
  .truth b {{ color: {INK}; }} .tk-ok {{ color: {REAL_C}; font-weight: 800; }} .tk-no {{ color: {FAKE_C}; font-weight: 800; }}
  .cta.same {{ animation: bubble .45s cubic-bezier(.3,1.5,.5,1) both .85s; }}
  .cta.flip {{ animation: bubble .4s both .85s, shake .1s linear 5 1.2s; }}
  .confetti {{ position: absolute; inset: 0; pointer-events: none; z-index: 5; }}
  .confetti i {{ position: absolute; left: 50%; top: 46%; width: 10px; height: 14px; border-radius: 2px; opacity: 0;
    animation: burst 1.1s cubic-bezier(.15,.7,.4,1) .9s; }}
  .cta {{ margin-top: 12px; border-radius: 14px; padding: 12px 14px; font-weight: 800; font-size: 16px; text-align: center; }}
  .cta.same {{ background: {YELLOW}; color: {INK}; }} .cta.flip {{ background: {FAKE_C}; color: #fff; }}
  .modelnote {{ font-size: 14px; color: {MUTED}; text-align: center; margin-top: 10px; }} .modelnote b {{ color: {INK}; }}

  /* baris perbandingan model */
  .grid3 {{ display: grid; gap: 10px; }}
  .nom {{ animation: slide .4s ease-out both; transition: scale .15s; border: 2px solid {LINE}; border-radius: 14px; padding: 10px 14px; display: flex; flex-wrap: wrap;
    align-items: center; gap: 4px 14px; }}
  .nom:nth-child(2) {{ animation-delay: .1s; }} .nom:nth-child(3) {{ animation-delay: .2s; }}
  .nom:hover {{ scale: 1.02; }}
  .nom.on {{ border-color: #e5a100; background: #fffaf0; }}
  .nom .name {{ flex: 1 1 170px; font-size: 15px; font-weight: 800; color: {INK}; line-height: 1.35; }}
  .nom .name span {{ display: block; font-size: 13px; font-weight: 600; color: {MUTED}; }}
  .nom .price {{ display: flex; gap: 8px; align-items: baseline; font-weight: 800; font-size: 17px; white-space: nowrap; }}
  .nom .price .arr {{ color: {MUTED}; }}
  .nom .tag {{ border-radius: 8px; padding: 3px 0; width: 86px; text-align: center; font-weight: 800; font-size: 13px;
    background: #e9ecf1; color: {INK}; }}
  .nom .tag {{ animation: stamp .35s cubic-bezier(.2,1.4,.5,1) both .55s; }}
  .nom .tag.flip {{ animation: stamp .35s cubic-bezier(.2,1.4,.5,1) both .55s, shake .1s linear 4 .95s; }}
  .nom .tag.flip {{ background: {FAKE_C}; color: #fff; }}

  /* hasil eksperimen */
  .sect {{ display: flex; gap: 16px; align-items: center; margin: 6px 0 16px; }}
  .sect .maskot {{ width: 104px; margin-bottom: -4px; }}
  .sect h2 {{ font-size: 26px !important; font-weight: 900 !important; margin: 0; padding: 0; color: {INK}; }}
  .sect p {{ font-size: 15px; color: {MUTED}; margin: 2px 0 0; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px; margin-bottom: 16px; }}
  .kpis .scorecard {{ animation: rise .45s ease-out both; transition: translate .15s; }}
  .kpis .scorecard:nth-child(2) {{ animation-delay: .12s; }} .kpis .scorecard:nth-child(3) {{ animation-delay: .24s; }}
  .kpis .scorecard:hover {{ translate: 0 -4px; }}
  .kpis .num {{ animation: pop .5s cubic-bezier(.3,1.6,.5,1) both .45s; }}
  [data-testid="stVegaLiteChart"] {{ animation: draw 1.2s ease-in-out both .25s; }}
  .scorecard .lbl {{ font-size: 15px; font-weight: 800; color: {INK}; }}
  .scorecard .row {{ display: flex; align-items: center; gap: 14px; margin-top: 4px; }}
  .scorecard .num {{ font-size: 42px; font-weight: 900; line-height: 1.1; color: {INK}; }}
  .scorecard .sub {{ font-size: 14px; color: {MUTED}; line-height: 1.4; }} .scorecard .sub b {{ color: {INK}; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 6px 22px; font-size: 14px; font-weight: 700; color: {INK}; }}
  .legend i {{ display: inline-block; width: 22px; height: 5px; border-radius: 3px; margin-right: 8px; vertical-align: middle; }}
  .footer {{ margin-top: 40px; padding: 14px 24px 34px; background: {INK}; color: #fff; text-align: center; }}
  .footer .wave {{ z-index: 2; pointer-events: none; position: absolute; left: 0; bottom: calc(100% - 1px); width: 100%; height: 74px; }}
  .footer .maskot {{ position: relative; z-index: 2; width: 150px; display: block; margin: 0 auto; }}
  .footer .peek {{ position: absolute; left: calc(50% - 75px); width: 150px; bottom: 100%; z-index: 1; clip-path: inset(-80px -40px 0 -40px); }}
  .footer b {{ display: block; font-size: 20px; font-weight: 900; }}
  .footer p {{ font-size: 15px; margin: 6px 0 0; color: #fff; }}
  .stElementContainer:has(.footer), [data-testid="stElementContainer"]:has(.footer) {{ padding-top: 170px; }}
  .catatan {{ background: #fff0c4; border-radius: 12px; padding: 12px 16px; font-size: 15px; line-height: 1.5; color: {INK};
    animation: bubble .4s cubic-bezier(.3,1.5,.5,1) both; }}
  .catatan b {{ font-weight: 800; }}
  .terbang {{ position: fixed; z-index: 99999; pointer-events: none; transform-origin: 50% 100%; will-change: transform; }}
  .terbang .maskot .all {{ animation: m-bob .36s ease-in-out infinite !important; }}
  .kena {{ position: fixed; z-index: 999999; pointer-events: none; width: 12px; height: 12px; margin: -6px; border-radius: 3px; }}

  @keyframes rise {{ from {{ opacity: 0; transform: translateY(18px); }} }}
  @keyframes pop {{ 0% {{ transform: scale(.88); }} 60% {{ transform: scale(1.06); }} }}
  @keyframes wiggle {{ 20% {{ transform: rotate(-9deg); }} 50% {{ transform: rotate(8deg); }} 80% {{ transform: rotate(-4deg); }} }}
  @keyframes drop {{ from {{ opacity: 0; transform: translateY(-34px) rotate(-6deg); }} }}
  @keyframes float {{ 50% {{ transform: translateY(-14px) rotate(7deg); }} }}
  @keyframes swing {{ from {{ transform: rotate(-3.5deg); }} to {{ transform: rotate(3.5deg); }} }}
  @keyframes beam {{ 0%, 100% {{ transform: rotate(-19deg); }} 50% {{ transform: rotate(-7deg); }} }}
  @keyframes bubble {{ from {{ opacity: 0; transform: scale(.6); }} }}
  @keyframes flip {{ from {{ opacity: 0; transform: perspective(500px) rotateY(80deg); }} }}
  @keyframes scan {{ 0% {{ transform: translateY(-100%); opacity: 1; }} 100% {{ transform: translateY(300%); opacity: 1; }} }}
  @keyframes stamp {{ from {{ opacity: 0; transform: scale(2) rotate(-10deg); }} }}
  @keyframes fill {{ from {{ transform: scaleX(0); }} }}
  @keyframes shake {{ 25% {{ transform: translateX(-5px); }} 75% {{ transform: translateX(5px); }} }}
  @keyframes slide {{ from {{ opacity: 0; transform: translateX(-24px); }} }}
  @keyframes draw {{ from {{ clip-path: inset(0 100% 0 0); }} to {{ clip-path: inset(0); }} }}
  @keyframes burst {{ 0% {{ opacity: 1; transform: none; }} 70% {{ opacity: 1; }}
    100% {{ opacity: 0; transform: translate(var(--x), var(--y)) rotate(var(--r)); }} }}
  @media (prefers-reduced-motion: reduce) {{
    [data-testid="stApp"] *, [data-testid="stApp"] *::before, [data-testid="stApp"] *::after {{
      animation: none !important; transition: none !important; }} }}

  @media (max-width: 1000px) {{
    .hero .in {{ grid-template-columns: 210px minmax(0, 1fr); gap: 18px; }} .hero .maskot {{ width: 200px; }}
    .hero .bubble {{ max-width: 200px; font-size: 14px; }} .hero h1 {{ font-size: 42px !important; }} .hero p {{ font-size: 16px; }}
    .strip {{ gap: 7px; }} .strip figure {{ padding: 3px 3px 0; }} .beam {{ left: 206px; bottom: 82px; }} .prop {{ display: none; }}
    .talk {{ grid-template-columns: 78px minmax(0, 1fr); gap: 10px; padding: 0; }} .talk .maskot {{ width: 78px; }}
    .bubble b {{ font-size: 16px; }} }}
  @media (max-width: 640px) {{
    .hero .in {{ grid-template-columns: minmax(0, 1fr); min-height: 0; }} .hero .copy {{ order: -1; padding: 0; }} .beam {{ display: none; }}
    .hero > .city {{ opacity: .35; }} .strip figcaption {{ font-size: 11.5px; }}
    .talk {{ grid-template-columns: 112px minmax(0, 1fr); }} .talk .maskot {{ width: 112px; }} }}
</style>""")


def header():
    props = "".join(
        f'<img class="prop" data-depth="{depth}" src="{svg_uri(*PROPS[name])}" alt="" '
        f'style="left:{x};top:{y};width:{size}px;animation-delay:-{delay}s">'
        for name, x, y, size, delay, depth in [
            ("kamera", "3%", "22%", 74, 0, 26), ("jejak", "38%", "11%", 52, 1.4, 16),
            ("label", "90%", "16%", 84, 2.2, 30), ("sidik", "93%", "46%", 62, 3.1, 20)])
    st.html(f"""
<div class="hero bleed">
  <img class="city" src="{night_scene()}" alt="">{props}
  <div class="in"><div class="beam"></div>
    <div class="who"><div class="bubble" id="sapa">Halo! Gambar mana yang mau diselidiki?</div>{detective('search')}</div>
    <div class="copy">
      <h1><span class="r">REAL</span> atau <span class="f">FAKE</span>?</h1>
      <p>Selidiki apakah sebuah gambar asli atau buatan AI, lalu lihat apakah detektornya masih benar
      setelah gambar dikompresi JPEG.</p>
      <div class="strip">{evidence_strip()}</div>
    </div>
  </div>
  <img class="wave" src="{wave('#e6f2fd')}" alt="">
</div>""")


# Gerak yang butuh posisi kursor: mata maskot, lompatan, percikan klik, kemunculan saat digulir, angka berhitung.
MOTION_JS = """
<script>
(() => {
  window.__gerak?.abort();
  const stop = window.__gerak = new AbortController(), on = {signal: stop.signal, passive: true};
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  const spring = 'cubic-bezier(.3,1.5,.5,1)';
  const lines = ['Coba Mobil FAKE, lalu turunkan JPEG ke 30!', 'M1 mudah terkecoh kompresi. M3 lebih tahan.',
    'Makin kecil Q, makin banyak jejak yang hilang.', 'Kamu juga bisa unggah gambar sendiri.'];
  let turn = 0;

  const seen = new WeakSet();
  const watcher = new IntersectionObserver(entries => entries.forEach(entry => {
    if (!entry.isIntersecting) return;
    watcher.unobserve(entry.target);
    entry.target.animate([{opacity: 0, transform: 'translateY(46px) scale(.96)'}, {opacity: 1, transform: 'none'}],
      {duration: 650, easing: spring});
    entry.target.querySelectorAll('.num').forEach(count);
  }), {threshold: .08});

  function count(el) {
    const text = el.textContent, goal = parseFloat(text), digits = (text.split('.')[1] || '').replace('%', '').length;
    const tail = text.endsWith('%') ? '%' : '', start = performance.now();
    if (isNaN(goal)) return;
    (function step(now) {
      const t = Math.min(1, Math.max(0, (now - start) / 900));
      el.textContent = t < 1 ? (goal * (1 - (1 - t) ** 3)).toFixed(digits) + tail : text;
      if (t < 1 && el.isConnected) requestAnimationFrame(step);
    })(start);
  }

  // Pindah tab: detektif yang sama melompat dari posisi lama ke posisi barunya.
  // Streamlit menyimpan panel yang tidak aktif, jadi hanya maskot yang terlihat yang dihitung.
  const spot = () => [...document.querySelectorAll('.talk svg.maskot, .sect svg.maskot')].find(el => el.getClientRects().length);
  let cancel = null;
  function depart(event) {
    const tab = event.target.closest?.('[role="tab"]');
    if (!tab || (event.type === 'keydown' && !/^(Arrow|Enter| )/.test(event.key))) return;
    if (event.type !== 'keydown' && tab.getAttribute('aria-selected') === 'true') return;
    const from = spot();
    if (!from) return;
    const box = (document.querySelector('.terbang') || from).getBoundingClientRect();
    cancel?.();
    const flyer = document.createElement('div'), look = from.cloneNode(true);
    flyer.className = 'terbang';
    let live = true, target = null, next = null, spent = 0, last = 0;
    const asked = performance.now();
    const fill = svg => { svg.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;visibility:visible'; flyer.append(svg); };
    cancel = () => { live = false; flyer.remove(); if (target) target.style.visibility = ''; cancel = null; };
    fill(look);
    flyer.style.cssText = `left:${box.left}px;top:${box.top}px;width:${box.width}px;height:${box.height}px`;
    (function step(now) {
      if (!live) return;
      const seen = spot();
      if (!next) {
        if (seen === from) return now - asked > 1500 ? cancel() : requestAnimationFrame(step);
        if (!flyer.isConnected) document.body.append(flyer);
        if (!seen) return now - asked > 4000 ? cancel() : requestAnimationFrame(step);
        next = seen.cloneNode(true);
        fill(next);
        last = now;
      }
      if (!seen) return cancel();
      if (seen !== target) {
        if (target) target.style.visibility = '';
        target = seen;
        target.style.visibility = 'hidden';
      }
      spent += Math.min(34, Math.max(0, now - last));  // jeda saat grafik dimuat tidak membuat gerakan meloncat
      last = now;
      const t = Math.min(1, spent / 900);
      const p = t < .5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2;
      const goal = target.getBoundingClientRect(), mix = (a, b) => a + (b - a) * p, arc = Math.sin(Math.PI * p);
      const lean = Math.sign(goal.left - box.left) * 13 * arc;
      flyer.style.cssText = `left:${mix(box.left, goal.left)}px;top:${mix(box.top, goal.top) - 70 * arc}px;`
        + `width:${mix(box.width, goal.width)}px;height:${mix(box.height, goal.height)}px;transform:rotate(${lean}deg)`;
      const blend = Math.min(1, Math.max(0, (p - .4) / .2));
      look.style.opacity = blend < 1 ? 1 : 0;
      next.style.opacity = blend;
      if (t < 1) return requestAnimationFrame(step);
      const landed = target;
      cancel();
      landed.animate([{transform: 'scale(1.1,.86)'}, {transform: 'scale(.96,1.05)', offset: .5}, {transform: 'none'}],
        {duration: 320, easing: 'ease-out'});
    })(asked);
  }
  document.addEventListener('pointerdown', depart, {capture: true, signal: stop.signal});
  document.addEventListener('keydown', depart, {capture: true, signal: stop.signal});
  stop.signal.addEventListener('abort', () => cancel?.());

  function hydrate() {
    document.querySelectorAll('img.maskot').forEach(img => {
      const svg = document.importNode(new DOMParser().parseFromString(atob(img.src.split(',')[1]), 'image/svg+xml').documentElement, true);
      svg.classList.add('maskot');
      svg.setAttribute('role', 'img');
      svg.setAttribute('aria-label', img.alt);
      img.replaceWith(svg);
    });
    document.querySelectorAll('.st-key-step1,.st-key-step2,.st-key-step3,.st-key-compare,.st-key-chartpanel,.kpis,.sect,.footer .peek')
      .forEach(el => { if (!seen.has(el)) { seen.add(el); watcher.observe(el); } });
  }
  let queued = false;
  const observer = new MutationObserver(() => {
    if (queued) return;
    queued = true;
    queueMicrotask(() => { queued = false; hydrate(); });
  });
  observer.observe(document.body, {childList: true, subtree: true});
  stop.signal.addEventListener('abort', () => { observer.disconnect(); watcher.disconnect(); });
  hydrate();

  let frame = 0;
  document.addEventListener('pointermove', event => {
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => {
      document.querySelectorAll('svg.maskot').forEach(svg => {
        const box = svg.getBoundingClientRect();
        const dx = event.clientX - box.left - box.width / 2, dy = event.clientY - box.top - box.height * .52;
        const far = Math.hypot(dx, dy) || 1, reach = 6 * Math.min(1, far / 120);
        svg.querySelectorAll('.pupil').forEach(eye => {
          eye.style.transition = 'transform .12s ease-out';
          eye.style.transform = `translate(${dx / far * reach - 3}px, ${dy / far * reach - 2}px)`;
        });
      });
      document.querySelectorAll('.prop').forEach(prop => {
        prop.style.translate = `${(.5 - event.clientX / innerWidth) * prop.dataset.depth}px ${(.5 - event.clientY / innerHeight) * prop.dataset.depth}px`;
      });
    });
  }, on);

  document.addEventListener('pointerdown', event => {
    const colors = ['#ffc52e', '#2470cf', '#16854a', '#8450d0', '#f0705f'];
    for (let i = 0; i < 9; i++) {
      const bit = document.createElement('i'), angle = i / 9 * 6.28 + Math.random() * .4, reach = 34 + Math.random() * 26;
      bit.className = 'kena';
      bit.style.cssText = `left:${event.clientX}px;top:${event.clientY}px;background:${colors[i % 5]}`;
      document.body.append(bit);
      bit.animate([{transform: 'scale(.3)', opacity: 1},
        {transform: `translate(${Math.cos(angle) * reach}px, ${Math.sin(angle) * reach}px) rotate(${angle * 90}deg) scale(1)`, opacity: 0}],
        {duration: 520, easing: 'cubic-bezier(.1,.7,.3,1)'}).onfinish = () => bit.remove();
    }
    const mascot = event.target.closest?.('svg.maskot');
    if (!mascot) return;
    mascot.animate([{transform: 'none'}, {transform: 'scale(1.1,.86)', offset: .2}, {transform: 'translateY(-34px) scale(.95,1.07)', offset: .5},
      {transform: 'scale(1.06,.93)', offset: .8}, {transform: 'none'}], {duration: 620, easing: 'ease-out'});
    const bubble = mascot.closest('.who')?.querySelector('.bubble');
    if (bubble) {
      bubble.textContent = lines[turn++ % lines.length];
      bubble.animate([{transform: 'scale(.7)'}, {transform: 'scale(1.08)', offset: .6}, {transform: 'none'}], {duration: 380});
    }
  }, on);
})();
</script>"""


def verdict_talk(before, after, truth):
    """Ekspresi dan ucapan detektif sesuai hasil prediksi."""
    if truth is None:
        if before == after:
            return "think", "Dugaan saya tetap.", f"Sebelum dan sesudah kompresi: {after}."
        return "shock", "Dugaan saya berubah!", f"Kompresi mengubah tebakan dari {before} ke {after}."
    if before == after == truth:
        return "happy", "Kasus terpecahkan!", f"Kompresi tidak mengecoh saya. Ini tetap {truth}."
    if after == truth:
        return "happy", "Akhirnya ketemu!", f"Setelah dikompresi, tebakan saya jadi benar: {truth}."
    if before == truth:
        return "shock", "Waduh, jejaknya hilang!", f"Ini {truth}, tapi setelah dikompresi saya menebak {after}."
    return "think", "Saya salah tebak.", f"Label aslinya {truth}, bukan {after}."


CONFETTI = "".join(
    f'<i style="--x:{round(np.cos(a) * r)}px;--y:{round(np.sin(a) * r - 40)}px;--r:{int(a * 200)}deg;background:{c}"></i>'
    for a, r, c in zip(np.linspace(0, 6.1, 22), [120, 170, 145] * 8,
                       ["#ffc52e", "#2470cf", "#16854a", "#8450d0", "#f0705f"] * 5))


def step_head(number, title, hint=""):
    hint = f"<span>{hint}</span>" if hint else ""
    return f'<div class="stephead"><div class="no">{number}</div><div class="t">{title}{hint}</div></div>'


def shot(caption, pixels, score, threshold):
    label = "FAKE" if score >= threshold else "REAL"
    image = Image.fromarray(pixels).resize((192, 192), Image.Resampling.NEAREST)
    return f"""
<div class="shot"><div class="pic"><img src="{data_uri(image)}" alt="{caption}"></div>
  <div class="cap">{caption}</div><div class="v {label}">{label}</div>
  <div class="meter"><i class="{label}" style="width:{score * 100:.1f}%"></i><u style="left:{threshold * 100:.1f}%"></u></div>
  <div class="s"><span>skor {score:.4f}</span><span>ambang {threshold:.2f}</span></div>
</div>""", label


st.set_page_config(page_title="Detektor CIFAKE · REAL atau FAKE?", page_icon="🕵️", layout="wide",
                   initial_sidebar_state="collapsed")
torch.set_num_threads(2)
css()
header()
st.html(MOTION_JS, unsafe_allow_javascript=True)

tab_demo, tab_hasil = st.tabs(["Deteksi", "Hasil eksperimen"])

with tab_demo:
    left, right = st.columns([1.65, 1], gap="medium")

    with left:
        with st.container(key="step1"):
            st.html(step_head(1, "Pilih citra", "contoh dari set uji, atau unggah sendiri"))
            source_kind = st.radio("Sumber gambar", ["Contoh set uji", "Unggah gambar"], horizontal=True,
                                   label_visibility="collapsed")
            source, truth = None, None
            if source_kind == "Contoh set uji":
                samples = sorted(path.stem for path in SAMPLE_DIR.glob("*.jpg"))
                chosen = st.pills("Pilih contoh", samples, default="FAKE_Anjing",
                                  format_func=lambda n: f"{n.split('_')[1]} · {n.split('_')[0]}")
                chosen = chosen or "FAKE_Anjing"
                source, truth = SAMPLE_DIR / f"{chosen}.jpg", chosen.split("_")[0]
            else:
                source = st.file_uploader("Unggah gambar", type=["png", "jpg", "jpeg", "webp", "bmp"],
                                          help="Gambar akan diperkecil ke 32 × 32 piksel.")
                st.html('<div class="catatan"><b>Model dilatih dengan gambar 32×32 piksel.</b> Gambar yang lebih besar '
                        'akan diperkecil dulu, jadi banyak detailnya hilang dan tebakannya bisa salah.</div>')

        with st.container(key="step2"):
            st.html(step_head(2, "Pilih model"))
            model_name = st.segmented_control("Model", list(MODELS), default="M3",
                                              format_func=lambda k: f"{k} · {MODEL_SHORT[k]}") or "M3"
            st.caption(MODELS[model_name])
            c1, c2 = st.columns(2)
            seed = c1.segmented_control("Seed", SEEDS, default=42) or 42
            threshold_mode = c2.radio("Ambang keputusan", ["Hasil kalibrasi validasi", "Tetap 0,5"],
                                      horizontal=True)

        with st.container(key="step3"):
            st.html(step_head(3, "Atur kompresi JPEG", "semakin kecil, semakin kuat kompresinya"))
            quality = st.slider("Kualitas JPEG", min_value=1, max_value=100, value=50,
                                label_visibility="collapsed")

    pixels = None
    if source is not None:
        try:
            pixels, original_size = read_image(source)
        except Exception as error:  # berkas rusak atau bukan gambar
            with right:
                st.error(f"Gambar gagal dibuka: {error}")

    with right:
        with st.container(key="ringkasan"):
            model_note = (f'<div class="modelnote">Macro F1 {model_name}: <b>{metric_value("as_is", model_name):.3f}</b> '
                          f'tanpa kompresi, <b>{metric_value("Q10", model_name):.3f}</b> pada Q10</div>')
            if pixels is None:
                st.html(f'<div class="talk">{detective("think")}<div class="bubble"><b>Mana barang buktinya?</b>'
                        f'Unggah gambar dulu di langkah 1.</div></div>{model_note}')
            else:
                model, calibrated = load_checkpoint(model_name, seed)
                threshold = 0.5 if threshold_mode == "Tetap 0,5" else calibrated
                compressed, byte_count = jpeg_image(pixels, quality)
                before, after = fake_scores(model, pixels, compressed)
                html_a, label_a = shot("Sebelum JPEG", pixels, before, threshold)
                html_b, label_b = shot(f"Sesudah Q{quality} · {byte_count} B", compressed, after, threshold)
                truth_row = ""
                if truth:
                    mark = lambda lab: '<span class="tk-ok">benar</span>' if lab == truth else '<span class="tk-no">salah</span>'
                    truth_row = (f'<div class="truth"><span>Label asli <b>{truth}</b></span>'
                                 f'<span>sebelum {mark(label_a)} · sesudah {mark(label_b)}</span></div>')
                elif original_size != (32, 32):
                    truth_row = (f'<div class="truth"><span>Ukuran asli {original_size[0]}×{original_size[1]}'
                                 f'</span><span>diperkecil ke 32×32</span></div>')
                if label_a == label_b:
                    cta = f'<div class="cta same">Label tetap {label_a} · Δ skor {after - before:+.4f}</div>'
                else:
                    cta = f'<div class="cta flip">Label berubah {label_a} → {label_b} · Δ skor {after - before:+.4f}</div>'
                mood, title, message = verdict_talk(label_a, label_b, truth)
                party = f'<div class="confetti">{CONFETTI}</div>' if mood == "happy" else ""
                st.html(f'<div class="talk">{detective(mood)}<div class="bubble"><b>{title}</b>{message}</div></div>'
                        f'<div class="summary">{party}<div class="head">Hasil {model_name}, seed {seed}</div>'
                        f'<div class="pair">{html_a}{html_b}</div>{truth_row}{cta}</div>{model_note}')

    if pixels is not None:
        with left:
            with st.container(key="compare"):
                st.html(step_head("⇄", "Perbandingan ketiga model", f"seed {seed}, JPEG Q{quality}"))
                cards = []
                for name in MODELS:
                    other, other_threshold = load_checkpoint(name, seed)
                    cutoff = 0.5 if threshold_mode == "Tetap 0,5" else other_threshold
                    s0, s1 = fake_scores(other, pixels, compressed)
                    l0, l1 = ("FAKE" if s0 >= cutoff else "REAL"), ("FAKE" if s1 >= cutoff else "REAL")
                    cards.append(f"""
<div class="nom {'on' if name == model_name else ''}">
  <div class="name">{name} · {MODEL_SHORT[name]}<span>ambang {cutoff:.4f}</span></div>
  <div class="price"><span class="v {l0}">{l0} {s0:.3f}</span><span class="arr">→</span><span class="v {l1}">{l1} {s1:.3f}</span></div>
  <span class="tag{'' if l0 == l1 else ' flip'}">{'TETAP' if l0 == l1 else 'BERUBAH'}</span>
</div>""")
                st.html(f'<div class="grid3">{"".join(cards)}</div>')

with tab_hasil:
    m1_q10, m3_q10 = metric_value("Q10", "M1"), metric_value("Q10", "M3")
    best = max(MODELS, key=lambda m: metric_value("as_is", m))
    st.html(f"""
<div class="sect">{detective('happy')}<div><h2>Hasil eksperimen</h2>
<p>Rata-rata 3 seed pada 20.000 citra uji resmi CIFAKE, ambang hasil kalibrasi validasi.</p></div></div>
<div class="kpis">
  <div class="scorecard"><div class="lbl">Macro F1 tanpa kompresi</div>
    <div class="row"><div class="num">{metric_value('as_is', best):.3f}</div>
    <div class="sub">terbaik: <b>{best}</b><br>M1–M3 hampir setara</div></div></div>
  <div class="scorecard"><div class="lbl">Macro F1 pada JPEG Q10</div>
    <div class="row"><div class="num">{m3_q10:.3f}</div>
    <div class="sub"><b>M3</b>, +{(m3_q10 - m1_q10) * 100:.1f} poin<br>dari M1 ({m1_q10:.3f})</div></div></div>
  <div class="scorecard"><div class="lbl">FPR foto asli pada Q50</div>
    <div class="row"><div class="num">{metric_value('Q50', 'M3', 'fpr_real_mean') * 100:.1f}%</div>
    <div class="sub"><b>M3</b><br>M1: {metric_value('Q50', 'M1', 'fpr_real_mean') * 100:.1f}%</div></div></div>
</div>""")

    with st.container(key="chartpanel"):
        st.html(step_head("≈", "Kurva ketahanan terhadap JPEG", "arahkan kursor ke titik untuk melihat nilai"))
        metrics = {
            "Macro F1": ("macro_f1_mean", "macro_f1_std"),
            "ROC-AUC": ("roc_auc_mean", "roc_auc_std"),
            "FPR foto asli": ("fpr_real_mean", "fpr_real_std"),
        }
        metric = st.segmented_control("Metrik", list(metrics), default="Macro F1",
                                      label_visibility="collapsed") or "Macro F1"
        mean_col, std_col = metrics[metric]
        table = experiment_table()
        chart_data = table.assign(
            Kondisi=table["condition"].map(CONDITION_LABEL),
            Model=table["model"],
            Nilai=table[mean_col],
            Bawah=table[mean_col] - table[std_col],
            Atas=table[mean_col] + table[std_col],
        )[["Kondisi", "Model", "Nilai", "Bawah", "Atas"]]
        order = [CONDITION_LABEL[c] for c in CONDITION_ORDER]
        x = alt.X("Kondisi:N", sort=order, title="Kualitas JPEG citra uji", axis=alt.Axis(labelAngle=0))
        scale = alt.Scale(domain=list(MODELS), range=MODEL_COLORS)
        y = alt.Y("Nilai:Q", title=metric, scale=alt.Scale(zero=False))
        base = alt.Chart(chart_data).encode(x=x)
        chart = (
            base.mark_errorband(opacity=0.18).encode(
                y=alt.Y("Bawah:Q", title=metric, scale=alt.Scale(zero=False)), y2="Atas:Q",
                color=alt.Color("Model:N", scale=scale, legend=None))
            + base.mark_line(strokeWidth=3).encode(y=y, color=alt.Color("Model:N", scale=scale, legend=None))
            + base.mark_circle(size=80, opacity=1).encode(
                y=y, color=alt.Color("Model:N", scale=scale, legend=None),
                tooltip=["Model", "Kondisi", alt.Tooltip("Nilai:Q", format=".4f", title=metric)])
        ).properties(height=360, background="transparent").configure_axis(
            labelColor=INK, titleColor=MUTED, gridColor="#e9ecf1", domainColor=LINE, tickColor=LINE,
            labelFont="Nunito", titleFont="Nunito", labelFontSize=13, titleFontSize=13,
        ).configure_view(stroke=None)
        st.html('<div class="legend">' + "".join(
            f'<span><i style="background:{c}"></i>{m} · {MODEL_SHORT[m]}</span>'
            for m, c in zip(MODELS, MODEL_COLORS)) + "</div>")
        st.altair_chart(chart, width="stretch", theme=None, key=f"kurva_{metric}")

    with st.expander("Tabel macro F1 lengkap"):
        pivot = table.pivot(index="condition", columns="model", values="macro_f1_mean")
        pivot = pivot.reindex(CONDITION_ORDER).rename(index=CONDITION_LABEL)
        pivot.index.name, pivot.columns.name = "Kondisi uji", None
        st.dataframe(pivot.style.format("{:.4f}"), width="stretch")
    with st.expander("Kurva asli dari notebook (4 metrik)"):
        st.image(str(MODEL_DIR / "Kurva_Skenario_1_dan_2.png"))

st.html(f'''<div class="footer bleed"><img class="wave" src="{wave(INK)}" alt=""><div class="peek">{detective("happy")}</div>
<b>Tugas Final Pembelajaran Mesin B</b><p>Universitas Muhammadiyah Malang</p>
<p>Dataset CIFAKE (Bird &amp; Lotfi, Kaggle) · CNN kecil PyTorch</p></div>''')
