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
MODEL_COLORS = ["#8f87a3", "#c9c1ff", "#fdfd34"]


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
# Bahasa visual: panel gelap bernomor, aksen kuning, judul Chakra Petch (referensi: Takapedia).

YELLOW, INK, PANEL, CARD, MUTED = "#fdfd34", "#28242d", "#2e2a35", "#514c5c", "#a39cb4"
REAL_C, FAKE_C = "#5be49b", "#ff6b6b"


def data_uri(image, fmt="PNG"):
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buffer.getvalue()).decode()


@st.cache_data
def banner_background():
    """Mosaik contoh set uji; kualitas JPEG makin turun ke kanan."""
    tiles = [Image.open(path).convert("RGB") for path in sorted(SAMPLE_DIR.glob("*.jpg"))]
    cols, rows, size = 30, 5, 40
    canvas = Image.new("RGB", (cols * size, rows * size))
    for r in range(rows):
        for c in range(cols):
            tile = tiles[(c * 3 + r * 5) % len(tiles)]
            t = c / (cols - 1)
            if t > 0.3:
                tile = Image.fromarray(jpeg_image(np.array(tile), max(3, round(95 - (t - 0.3) / 0.7 * 92)))[0])
            canvas.paste(tile.resize((size, size), Image.Resampling.NEAREST), (c * size, r * size))
    return data_uri(canvas, "JPEG")


@st.cache_data
def tile_image():
    image = Image.open(SAMPLE_DIR / "FAKE_Anjing.jpg").convert("RGB").resize((160, 160), Image.Resampling.NEAREST)
    return data_uri(image)


@st.cache_data
def experiment_table():
    table = pd.read_csv(MODEL_DIR / "ringkasan_metrik.csv")
    return table[table["threshold_type"] == "validation"].copy()


def metric_value(condition, model, column="macro_f1_mean"):
    table = experiment_table()
    row = table[(table["condition"] == condition) & (table["model"] == model)]
    return float(row[column].iloc[0])


ICON = {
    "bolt": '<path d="M13 2 4 14h7l-1 8 9-12h-7z"/>',
    "flask": '<path d="M9 3h6M10 3v6L4.5 19a1.5 1.5 0 0 0 1.3 2h12.4a1.5 1.5 0 0 0 1.3-2L14 9V3"/><path d="M7 15h10"/>',
    "lock": '<rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>',
    "layers": '<path d="m12 3 9 5-9 5-9-5z"/><path d="m3 13 9 5 9-5"/>',
    "shuffle": '<path d="M3 6h4l10 12h4M3 18h4l3-3.6M14 9.6 17 6h4"/><path d="m19 4 2 2-2 2M19 16l2 2-2 2"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
    "image": '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="9" cy="10" r="2"/><path d="m21 17-5-5-9 8"/>',
    "chart": '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
}


def icon(name, size=16, color=YELLOW):
    """Ikon garis sebagai <img> data-URI (st.html membuang elemen <svg> langsung)."""
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
           f'fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" '
           f'stroke-linejoin="round">{ICON[name]}</svg>')
    uri = "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
    return f'<img src="{uri}" width="{size}" height="{size}" alt="" style="display:inline-block">'


def css():
    st.html(f"""
<style>
  [data-testid="stAppViewContainer"] {{
    background: linear-gradient(to right bottom, #e7e9bb 0%, #403b4a 50%, #403b4a 100%) fixed; }}
  [data-testid="stHeader"] {{ background: rgba(0,0,0,.8); backdrop-filter: blur(8px); }}
  .block-container {{ padding-top: 4.2rem; padding-bottom: 3rem; max-width: 1160px; }}
  h1, h2, h3, .chakra {{ font-family: "Chakra Petch", sans-serif !important; }}

  /* tab = menu navigasi: hitam transparan, item aktif kuning bergaris bawah */
  .stTabs [data-baseweb="tab-list"] {{ background: rgba(0,0,0,.8); border-radius: 12px; padding: 0 14px;
    gap: 22px; }}
  .stTabs [data-baseweb="tab"] {{ height: 46px; color: #ebeaef; font-weight: 600; }}
  .stTabs [data-baseweb="tab"][aria-selected="true"] {{ color: {YELLOW}; }}
  .stTabs [data-baseweb="tab-highlight"] {{ background: {YELLOW}; height: 2px; }}
  .stTabs [data-baseweb="tab-border"] {{ display: none; }}

  /* pilihan berupa chip: kuning saat aktif, ungu-abu saat tidak */
  [data-testid="stBaseButton-pills"], [data-testid="stBaseButton-segmented_control"] {{
    background: #756c89; color: #ebeaef; border: 0; font-weight: 600; }}
  [data-testid="stBaseButton-pillsActive"], [data-testid="stBaseButton-segmented_controlActive"] {{
    background: {YELLOW} !important; color: {INK} !important; border: 0; font-weight: 700; }}

  /* panel langkah bernomor */
  .st-key-step1, .st-key-step2, .st-key-step3, .st-key-compare, .st-key-chartpanel {{
    background: rgba(40,36,45,.62); border-radius: 12px; padding: 0 18px 18px; gap: 12px;
    box-shadow: 0 25px 50px -12px rgba(0,0,0,.25); }}
  .stephead {{ display: flex; align-items: stretch; margin: 0 -18px 4px; background: {INK};
    border-radius: 12px 12px 0 0; overflow: hidden; }}
  .stephead .no {{ background: {YELLOW}; color: {INK}; font-weight: 700; width: 42px; display: grid;
    place-items: center; font-size: 15px; }}
  .stephead .t {{ padding: 10px 16px; font-weight: 600; font-size: 14px; color: #ebeaef; }}
  .stephead .t span {{ color: {MUTED}; font-weight: 400; margin-left: 8px; }}
  .stephead .ic {{ background: {YELLOW}; color: {INK}; width: 42px; display: grid; place-items: center; }}

  /* banner + strip info */
  .banner {{ position: relative; height: 210px; border-radius: 16px 16px 0 0; overflow: hidden;
    background-size: cover; background-position: center; }}
  .banner::after {{ content: ""; position: absolute; inset: 0;
    background: linear-gradient(90deg, rgba(18,16,22,.25) 0%, rgba(18,16,22,.55) 45%, rgba(18,16,22,.92) 100%); }}
  .banner .copy {{ position: absolute; right: 40px; top: 50%; transform: translateY(-50%); z-index: 1;
    text-align: left; max-width: 430px; }}
  .banner .kicker {{ font-size: 13px; color: #ebeaef; }}
  .banner .big {{ font-family: "Chakra Petch", sans-serif; font-weight: 700; font-size: 40px; line-height: 1;
    color: {YELLOW}; margin: 6px 0 8px; letter-spacing: .01em; }}
  .banner .small {{ font-size: 13px; color: #d9d6e0; }}
  .info {{ position: relative; background: {INK}; border-radius: 0 0 16px 16px; padding: 18px 28px 18px 220px;
    min-height: 120px; margin-bottom: 14px; }}
  .info::before {{ content: ""; position: absolute; inset: 0; border-radius: 0 0 16px 16px; pointer-events: none;
    background: repeating-linear-gradient(-55deg, rgba(255,255,255,.045) 0 14px, transparent 14px 28px);
    -webkit-mask-image: linear-gradient(90deg, transparent 55%, #000 90%); mask-image: linear-gradient(90deg, transparent 55%, #000 90%); }}
  .info > * {{ position: relative; }}
  .info > .tile {{ position: absolute; z-index: 2; left: 28px; top: -78px; width: 168px; height: 178px; border-radius: 12px;
    overflow: hidden; background: #000; box-shadow: 0 18px 30px rgba(0,0,0,.45); }}
  .tile img {{ width: 100%; height: 100%; object-fit: cover; image-rendering: pixelated; }}
  .tile .slash {{ position: absolute; left: 0; right: 0; bottom: 0; height: 62px; background: {YELLOW};
    clip-path: polygon(0 45%, 38% 45%, 52% 0, 60% 30%, 100% 30%, 100% 100%, 0 100%); }}
  .tile .slash b {{ position: absolute; left: 12px; bottom: 9px; color: {INK}; font-family: "Chakra Petch";
    font-size: 15px; letter-spacing: .04em; }}
  .info h1 {{ font-size: 21px !important; margin: 0; padding: 0; letter-spacing: .04em; color: #fff; }}
  .info .by {{ color: {MUTED}; font-size: 13.5px; margin: 2px 0 14px; }}
  .feats {{ display: flex; gap: 28px; flex-wrap: wrap; font-size: 13px; color: #ebeaef; }}
  .feats span {{ display: inline-flex; gap: 8px; align-items: center; }}
  .trust {{ display: flex; justify-content: center; gap: 34px; flex-wrap: wrap; background: rgba(40,36,45,.62);
    border-radius: 10px; padding: 10px 18px; font-size: 12.5px; color: #ebeaef; margin-bottom: 18px; }}
  .trust span {{ display: inline-flex; gap: 7px; align-items: center; }}

  /* ringkasan prediksi (kolom kanan) */
  [data-testid="stColumn"]:has(.st-key-ringkasan) {{ position: sticky; top: 70px; align-self: flex-start; }}
  .scorecard {{ background: rgba(40,36,45,.62); border-radius: 12px; padding: 16px 18px; margin-bottom: 12px;
    box-shadow: 0 25px 50px -12px rgba(0,0,0,.25); }}
  .scorecard .lbl {{ font-size: 13px; font-weight: 600; color: #ebeaef; }}
  .scorecard .row {{ display: flex; align-items: center; gap: 14px; }}
  .scorecard .num {{ font-size: 50px; font-weight: 700; line-height: 1; color: #fff; }}
  .scorecard .sub {{ font-size: 12.5px; color: #d9d6e0; line-height: 1.4; }}
  .scorecard .sub b {{ color: {YELLOW}; }}
  .summary {{ background: #000; border-radius: 12px; padding: 16px; }}
  .summary .head {{ font-family: "Chakra Petch"; font-weight: 600; font-size: 13px; letter-spacing: .08em;
    color: {MUTED}; margin-bottom: 12px; }}
  .pair {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
  .shot {{ background: #17151b; border-radius: 10px; padding: 10px; }}
  .shot img {{ width: 100%; aspect-ratio: 1; border-radius: 6px; image-rendering: pixelated; display: block; }}
  .shot .cap {{ font-size: 11.5px; color: {MUTED}; margin: 8px 0 2px; }}
  .shot .v {{ font-family: "Chakra Petch"; font-weight: 700; font-size: 24px; line-height: 1.1; }}
  .v.REAL {{ color: {REAL_C}; }} .v.FAKE {{ color: {FAKE_C}; }}
  .meter {{ position: relative; height: 6px; background: #2e2a35; border-radius: 3px; margin: 8px 0 5px; }}
  .meter i {{ position: absolute; inset: 0 auto 0 0; border-radius: 3px; }}
  .meter i.REAL {{ background: {REAL_C}; }} .meter i.FAKE {{ background: {FAKE_C}; }}
  .meter u {{ position: absolute; top: -4px; bottom: -4px; width: 2px; background: #fff; }}
  .shot .s {{ font-size: 11.5px; color: #d9d6e0; display: flex; justify-content: space-between; }}
  .truth {{ font-size: 12px; color: {MUTED}; margin-top: 12px; display: flex; justify-content: space-between; }}
  .truth b {{ color: #ebeaef; }} .tk-ok {{ color: {REAL_C}; }} .tk-no {{ color: {FAKE_C}; }}
  .cta {{ margin-top: 12px; border-radius: 8px; padding: 11px 14px; font-weight: 600; font-size: 14px;
    display: flex; gap: 10px; align-items: center; justify-content: center; text-align: center; }}
  .cta.same {{ background: {YELLOW}; color: {INK}; }}
  .cta.flip {{ background: {FAKE_C}; color: #2a0b0b; }}

  /* kartu model gaya kartu nominal */
  .grid3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }}
  .nom {{ background: {CARD}; border-radius: 10px; overflow: hidden; outline: 2px solid transparent; }}
  .nom.on {{ outline-color: {YELLOW}; }}
  .nom .top {{ padding: 11px 13px 10px; }}
  .nom .name {{ font-size: 12.5px; font-weight: 600; color: #ebeaef; }}
  .nom .price {{ display: flex; gap: 6px; align-items: baseline; margin-top: 8px; font-weight: 700; font-size: 13.5px; white-space: nowrap; }}
  .nom .price .y {{ color: {YELLOW}; }} .nom .price .arr {{ color: {MUTED}; font-weight: 400; font-size: 12px; }}
  .nom .foot {{ background: #433e4d; padding: 7px 13px; display: flex; justify-content: space-between;
    font-size: 11.5px; color: {MUTED}; }}
  .nom .tag {{ background: #fff; color: {INK}; border-radius: 4px; padding: 1px 7px; font-weight: 700; font-size: 10.5px; }}

  /* hasil eksperimen */
  .sect {{ display: flex; gap: 10px; align-items: center; margin: 8px 0 2px; }}
  .sect h2 {{ font-size: 19px !important; margin: 0; padding: 0; letter-spacing: .03em; color: #fff; }}
  .sectsub {{ font-size: 13px; color: #d9d6e0; margin: 0 0 14px 28px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 16px; }}
  .legend {{ display: flex; gap: 22px; font-size: 13px; color: #ebeaef; }}
  .legend i {{ display: inline-block; width: 22px; height: 4px; border-radius: 2px; margin-right: 8px;
    vertical-align: middle; }}
  .foot-note {{ text-align: center; font-size: 12px; color: {MUTED}; margin-top: 26px; }}

  @media (max-width: 860px) {{
    .banner {{ height: 190px; }} .banner .copy {{ right: 18px; left: 18px; top: 16px; transform: none; }}
    .banner .big {{ font-size: 30px; }}
    .info {{ padding: 16px 18px; }} .info > .tile {{ position: relative; left: auto; top: auto; width: 104px;
      height: 112px; margin: -64px 0 12px; }} .tile .slash b {{ font-size: 12px; }}
    .feats {{ gap: 8px 18px; }} .trust {{ justify-content: flex-start; gap: 8px 18px; }}
    .grid3, .kpis {{ grid-template-columns: 1fr; }}
  }}
</style>""")


def header():
    st.html(f"""
<div class="banner" style="background-image:url('{banner_background()}')">
  <div class="copy">
    <div class="kicker">Deteksi citra buatan AI</div>
    <div class="big">REAL ATAU FAKE?</div>
    <div class="small">Pilih citra, atur kompresi JPEG, lalu lihat apakah prediksi CNN ikut berubah.</div>
  </div>
</div>
<div class="info">
  <div class="tile"><img src="{tile_image()}" alt="contoh citra"><div class="slash"><b>CIFAKE</b></div></div>
  <h1>DETEKTOR CIFAKE</h1>
  <div class="by">Pembelajaran Mesin B · Universitas Muhammadiyah Malang</div>
  <div class="feats">
    <span>{icon('bolt')}Prediksi instan di CPU</span>
    <span>{icon('flask')}Diuji pada 20.000 citra</span>
    <span>{icon('lock')}Checkpoint terverifikasi SHA-256</span>
  </div>
</div>
<div class="trust">
  <span>{icon('layers', 14)}3 skenario augmentasi</span><span>{icon('shuffle', 14)}3 seed per skenario</span>
  <span>{icon('target', 14)}Ambang dari data validasi</span><span>{icon('image', 14)}JPEG Q1–Q100</span>
</div>""")


def step_head(number, title, hint=""):
    hint = f"<span>{hint}</span>" if hint else ""
    return f'<div class="stephead"><div class="no">{number}</div><div class="t">{title}{hint}</div></div>'


def shot(caption, pixels, score, threshold):
    label = "FAKE" if score >= threshold else "REAL"
    image = Image.fromarray(pixels).resize((192, 192), Image.Resampling.NEAREST)
    return f"""
<div class="shot"><img src="{data_uri(image)}" alt="{caption}">
  <div class="cap">{caption}</div><div class="v {label}">{label}</div>
  <div class="meter"><i class="{label}" style="width:{score * 100:.1f}%"></i><u style="left:{threshold * 100:.1f}%"></u></div>
  <div class="s"><span>skor {score:.4f}</span><span>ambang {threshold:.2f}</span></div>
</div>""", label


st.set_page_config(page_title="Detektor CIFAKE · REAL atau FAKE?", page_icon="🔍", layout="wide",
                   initial_sidebar_state="collapsed")
torch.set_num_threads(2)
css()
header()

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
            st.html(f"""
<div class="scorecard"><div class="lbl">Macro F1 {model_name} · rata-rata 3 seed</div>
  <div class="row"><div class="num">{metric_value('as_is', model_name):.3f}</div>
  <div class="sub">tanpa kompresi<br>pada JPEG Q10: <b>{metric_value('Q10', model_name):.3f}</b></div></div>
</div>""")
            if pixels is None:
                st.html('<div class="summary"><div class="head">RINGKASAN PREDIKSI</div>'
                        '<div class="sub" style="color:#a39cb4;font-size:13px">Belum ada citra yang dipilih.</div></div>')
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
                st.html(f'<div class="summary"><div class="head">RINGKASAN PREDIKSI · {model_name} SEED {seed}</div>'
                        f'<div class="pair">{html_a}{html_b}</div>{truth_row}</div>{cta}')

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
  <div class="top"><div class="name">{name} · {MODEL_SHORT[name]}</div>
    <div class="price"><span class="y">{l0} {s0:.3f}</span><span class="arr">→</span><span class="y">{l1} {s1:.3f}</span></div></div>
  <div class="foot"><span>ambang {cutoff:.4f}</span><span class="tag">{'TETAP' if l0 == l1 else 'BERUBAH'}</span></div>
</div>""")
                st.html(f'<div class="grid3">{"".join(cards)}</div>')

with tab_hasil:
    m1_q10, m3_q10 = metric_value("Q10", "M1"), metric_value("Q10", "M3")
    best = max(MODELS, key=lambda m: metric_value("as_is", m))
    st.html(f"""
<div class="sect">{icon('chart', 18)}<h2>HASIL EKSPERIMEN</h2></div>
<div class="sectsub">Rata-rata 3 seed pada 20.000 citra uji resmi CIFAKE, ambang hasil kalibrasi validasi.</div>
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
            labelColor="#d9d6e0", titleColor="#a39cb4", gridColor="#4a4555", domainColor="#5d5769",
            tickColor="#5d5769", labelFont="IBM Plex Sans", titleFont="IBM Plex Sans",
        ).configure_view(stroke=None)
        st.html('<div class="legend">' + "".join(
            f'<span><i style="background:{c}"></i>{m} · {MODEL_SHORT[m]}</span>'
            for m, c in zip(MODELS, MODEL_COLORS)) + "</div>")
        st.altair_chart(chart, width="stretch", theme=None)

    with st.expander("Tabel macro F1 lengkap"):
        pivot = table.pivot(index="condition", columns="model", values="macro_f1_mean")
        pivot = pivot.reindex(CONDITION_ORDER).rename(index=CONDITION_LABEL)
        pivot.index.name, pivot.columns.name = "Kondisi uji", None
        st.dataframe(pivot.style.format("{:.4f}"), width="stretch")
    with st.expander("Kurva asli dari notebook (4 metrik)"):
        st.image(str(MODEL_DIR / "Kurva_Skenario_1_dan_2.png"))

st.html('<div class="foot-note">Dataset CIFAKE (Bird &amp; Lotfi, Kaggle) · CNN kecil PyTorch · '
        'Tugas Final Pembelajaran Mesin B, Universitas Muhammadiyah Malang</div>')
