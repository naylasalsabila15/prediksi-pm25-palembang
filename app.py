"""Aplikasi Web Streamlit untuk Analisis & Prediksi PM2.5 Kota Palembang.

Menyediakan antarmuka bertema terang (sky-mint atmospheric) yang ringkas dan lengkap:
1. Tab 1 — Simulasi & Prediksi PM2.5 (input inti otomatis menurunkan fitur turunan).
2. Tab 2 — Peta Lokasi & Eksplorasi Data (EDA Palembang 2023–2026).
3. Tab 3 — Perbandingan Metode, Fitur Berpengaruh, Evaluasi Uji & Metodologi.
"""

import base64
from datetime import date
from io import BytesIO
import math
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from PIL import Image, ImageDraw
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent

# Peta nama fitur kode -> label Bahasa Indonesia agar grafik mudah dibaca
FEATURE_LABELS = {
    "pm25_lag1": "PM2.5 Kemarin (t-1)",
    "pm25_lag2": "PM2.5 2 Hari Lalu (t-2)",
    "pm25_roll3": "Rata-rata PM2.5 3 Hari",
    "kelembapan_roll3": "Kelembapan Rata-3Hari (%)",
    "kelembapan_persen": "Kelembapan Relatif (%)",
    "hujan_roll7": "Hujan Rata-7Hari (mm)",
    "hujan_roll3": "Hujan Rata-3Hari (mm)",
    "curah_hujan_mm": "Curah Hujan Harian (mm)",
    "suhu_2m_C": "Suhu Udara (°C)",
    "suhu_roll3": "Suhu Rata-3Hari (°C)",
    "tekanan_hPa": "Tekanan Permukaan (hPa)",
    "tekanan_roll3": "Tekanan Rata-3Hari (hPa)",
    "kecepatan_angin_kmh": "Kecepatan Angin (km/jam)",
    "arah_angin_derajat": "Arah Angin (°)",
    "u_wind": "Vektor Angin Timur–Barat (u)",
    "v_wind": "Vektor Angin Utara–Selatan (v)",
    "sin_doy": "Siklus Tahunan (Sin DOY)",
    "cos_doy": "Siklus Tahunan (Cos DOY)",
    "bulan_num": "Bulan (1–12)",
    "hari_minggu": "Hari dalam Minggu",
}

MONTH_NAMES = {
    1: "Jan",
    2: "Feb",
    3: "Mar",
    4: "Apr",
    5: "Mei",
    6: "Jun",
    7: "Jul",
    8: "Agu",
    9: "Sep",
    10: "Okt",
    11: "Nov",
    12: "Des",
}

st.set_page_config(
    page_title="Prediksi PM2.5 Palembang | Kelompok 4 RB",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# CUSTOM CSS — TEMA TERANG ATMOSFERIK (TANPA WARNA GELAP)
# ==============================================================================
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #f3f9fd 0%, #f8fcff 48%, #f2faf7 100%);
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #eaf4fb 0%, #eef8f9 100%);
        border-right: 1px solid #d5e8f5;
    }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
    }
    .hero-banner {
        background: linear-gradient(125deg, #e0f2fe 0%, #cffafe 48%, #dcfce7 100%);
        border: 1px solid #bae6fd;
        padding: 1.7rem 2rem;
        border-radius: 18px;
        color: #0f172a;
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 24px rgba(14, 116, 144, 0.08);
    }
    .hero-badge {
        display: inline-block;
        background: #ffffff;
        color: #0369a1;
        border: 1px solid #bae6fd;
        padding: 0.28rem 0.85rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 700;
        margin-bottom: 0.65rem;
        box-shadow: 0 2px 6px rgba(2, 132, 199, 0.08);
    }
    .hero-title {
        font-size: 1.82rem;
        font-weight: 800;
        color: #0c4a6e;
        margin: 0 0 0.4rem 0;
        line-height: 1.22;
    }
    .hero-sub {
        font-size: 0.96rem;
        color: #334155;
        margin: 0;
        line-height: 1.5;
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #dbeafe;
        border-radius: 14px;
        padding: 1rem 1.15rem;
        box-shadow: 0 4px 12px rgba(14, 116, 144, 0.05);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.76rem;
        font-weight: 700;
        color: #0284c7;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-value {
        font-size: 1.52rem;
        font-weight: 800;
        color: #0f172a;
        margin-top: 0.22rem;
    }
    .kpi-note {
        font-size: 0.8rem;
        color: #475569;
        margin-top: 0.18rem;
    }
    .pred-card {
        border-radius: 16px;
        padding: 1.35rem 1.5rem;
        border: 1px solid #dbeafe;
        background: #ffffff;
        box-shadow: 0 6px 18px rgba(14, 116, 144, 0.06);
    }
    .info-box {
        background: #ffffff;
        border: 1px solid #e0f2fe;
        border-left: 4px solid #0ea5e9;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        box-shadow: 0 3px 10px rgba(14, 116, 144, 0.04);
    }
    .status-pill {
        display: inline-block;
        padding: 0.34rem 0.88rem;
        border-radius: 999px;
        font-size: 0.84rem;
        font-weight: 700;
        margin-top: 0.45rem;
    }
    .status-safe {
        background: #dcfce7;
        color: #166534;
        border: 1px solid #86efac;
    }
    .status-warn {
        background: #fef3c7;
        color: #92400e;
        border: 1px solid #fcd34d;
    }
    .status-danger {
        background: #fee2e2;
        color: #991b1b;
        border: 1px solid #fca5a5;
    }
    div[data-baseweb="tab-list"] {
        gap: 0.5rem;
        background: #ffffff;
        padding: 0.35rem;
        border-radius: 12px;
        border: 1px solid #dbeafe;
        box-shadow: 0 2px 8px rgba(14, 116, 144, 0.04);
    }
    button[data-baseweb="tab"] {
        border-radius: 9px !important;
        padding: 0.5rem 1rem !important;
        font-weight: 600 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    """Memuat artefak model .joblib, atau melatih otomatis jika versi library berbeda di cloud."""
    try:
        rf_full = joblib.load(BASE_DIR / "rf_pm25_palembang.joblib")
        xgb_full = joblib.load(BASE_DIR / "xgb_pm25_palembang.joblib")
        rf_cuaca = joblib.load(BASE_DIR / "rf_cuaca_murni.joblib")
        xgb_cuaca = joblib.load(BASE_DIR / "xgb_cuaca_murni.joblib")
        metadata = joblib.load(BASE_DIR / "model_metadata.joblib")
        return rf_full, xgb_full, rf_cuaca, xgb_cuaca, metadata
    except Exception:
        from train_export_models import main as train_main

        train_main()
        rf_full = joblib.load(BASE_DIR / "rf_pm25_palembang.joblib")
        xgb_full = joblib.load(BASE_DIR / "xgb_pm25_palembang.joblib")
        rf_cuaca = joblib.load(BASE_DIR / "rf_cuaca_murni.joblib")
        xgb_cuaca = joblib.load(BASE_DIR / "xgb_cuaca_murni.joblib")
        metadata = joblib.load(BASE_DIR / "model_metadata.joblib")
        return rf_full, xgb_full, rf_cuaca, xgb_cuaca, metadata


def add_engineered_features(df_in: pd.DataFrame) -> pd.DataFrame:
    """Membentuk seluruh 20 fitur turunan persis sesuai pipeline pelatihan."""
    df_tmp = df_in.copy()
    rad = np.radians(df_tmp["arah_angin_derajat"])
    df_tmp["u_wind"] = -df_tmp["kecepatan_angin_kmh"] * np.sin(rad)
    df_tmp["v_wind"] = -df_tmp["kecepatan_angin_kmh"] * np.cos(rad)

    doy = df_tmp.index.day_of_year
    df_tmp["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
    df_tmp["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)
    df_tmp["bulan_num"] = df_tmp.index.month
    df_tmp["hari_minggu"] = df_tmp.index.day_of_week

    df_tmp["hujan_roll3"] = df_tmp["curah_hujan_mm"].rolling(3, min_periods=1).mean()
    df_tmp["hujan_roll7"] = df_tmp["curah_hujan_mm"].rolling(7, min_periods=1).mean()
    df_tmp["kelembapan_roll3"] = (
        df_tmp["kelembapan_persen"].rolling(3, min_periods=1).mean()
    )
    df_tmp["suhu_roll3"] = df_tmp["suhu_2m_C"].rolling(3, min_periods=1).mean()
    df_tmp["tekanan_roll3"] = df_tmp["tekanan_hPa"].rolling(3, min_periods=1).mean()

    df_tmp["pm25_lag1"] = df_tmp["pm25"].shift(1)
    df_tmp["pm25_lag2"] = df_tmp["pm25"].shift(2)
    df_tmp["pm25_roll3"] = df_tmp["pm25"].shift(1).rolling(3, min_periods=1).mean()
    return df_tmp


@st.cache_data
def load_clean_dataset():
    """Memuat dataset Palembang bersih (1.096 hari) beserta fitur lengkapnya."""
    df_clean = pd.read_csv(
        BASE_DIR / "data_palembang_clean.csv", parse_dates=["waktu"], index_col="waktu"
    ).sort_index()
    df_feat_all = add_engineered_features(df_clean)
    return df_clean, df_feat_all


@st.cache_data
def compute_evaluation_bundle(_rf_full, _xgb_full, _rf_cuaca, _xgb_cuaca, meta: dict):
    """Menghitung data uji aktual vs prediksi, recall baku mutu, feature importance, dan ablation."""
    _, df_feat_all = load_clean_dataset()
    df_model = df_feat_all.dropna().copy()
    all_features = meta["all_features"]
    meteo_features = meta["meteo_features"]

    X = df_model[all_features]
    y = df_model["pm25"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True
    )

    pred_rf = np.clip(_rf_full.predict(X_test), 0, None)
    pred_xgb = np.clip(_xgb_full.predict(X_test), 0, None)

    df_test_preds = pd.DataFrame(
        {
            "waktu": y_test.index,
            "Aktual": y_test.values,
            "Random Forest": pred_rf,
            "XGBoost": pred_xgb,
            "Residual RF": y_test.values - pred_rf,
            "Residual XGBoost": y_test.values - pred_xgb,
            "Kategori": np.where(
                y_test.values > 100,
                "Tinggi (> 100 µg/m³)",
                np.where(
                    y_test.values > 55,
                    "Sedang (55–100 µg/m³)",
                    "Aman (≤ 55 µg/m³)",
                ),
            ),
        }
    ).sort_values("waktu")

    # Recall deteksi melebihi baku mutu (> 55 µg/m³)
    mask_over55 = y_test.values > 55.0
    recall_rf = float(np.mean(pred_rf[mask_over55] > 55.0) * 100)
    recall_xgb = float(np.mean(pred_xgb[mask_over55] > 55.0) * 100)

    # Feature importance model penuh (20 fitur) & model cuaca murni (13 fitur)
    df_imp_full = pd.DataFrame(
        {
            "Fitur": [FEATURE_LABELS.get(f, f) for f in all_features],
            "Kode": all_features,
            "Random Forest (%)": _rf_full.feature_importances_ * 100,
            "XGBoost (%)": _xgb_full.feature_importances_ * 100,
        }
    )
    df_imp_full["Rata-rata (%)"] = (
        df_imp_full["Random Forest (%)"] + df_imp_full["XGBoost (%)"]
    ) / 2.0
    df_imp_full = df_imp_full.sort_values("Rata-rata (%)", ascending=False)

    df_imp_meteo = pd.DataFrame(
        {
            "Fitur": [FEATURE_LABELS.get(f, f) for f in meteo_features],
            "Kode": meteo_features,
            "Random Forest (%)": _rf_cuaca.feature_importances_ * 100,
            "XGBoost (%)": _xgb_cuaca.feature_importances_ * 100,
        }
    )
    df_imp_meteo["Rata-rata (%)"] = (
        df_imp_meteo["Random Forest (%)"] + df_imp_meteo["XGBoost (%)"]
    ) / 2.0
    df_imp_meteo = df_imp_meteo.sort_values("Rata-rata (%)", ascending=False)

    return {
        "df_test_preds": df_test_preds,
        "recall_rf": recall_rf,
        "recall_xgb": recall_xgb,
        "n_over55": int(mask_over55.sum()),
        "df_imp_full": df_imp_full,
        "df_imp_meteo": df_imp_meteo,
        "train_dates_set": set(X_train.index.strftime("%Y-%m-%d")),
        "test_dates_set": set(X_test.index.strftime("%Y-%m-%d")),
    }


def build_features_from_inputs(
    tgl: date,
    suhu: float,
    kelembapan: float,
    tekanan: float,
    kec_angin: float,
    arah_angin: float,
    hujan: float,
    pm25_lag1: float,
    all_features: list,
) -> pd.DataFrame:
    """Mengubah input inti pengguna menjadi 20 fitur model secara otomatis."""
    ts = pd.Timestamp(tgl)
    rad_wind = np.radians(arah_angin)
    doy = ts.day_of_year

    # Fitur rolling & lag 2-3 hari otomatis diturunkan secara konsisten dari input harian
    row = {
        "suhu_2m_C": suhu,
        "kelembapan_persen": kelembapan,
        "tekanan_hPa": tekanan,
        "kecepatan_angin_kmh": kec_angin,
        "arah_angin_derajat": arah_angin,
        "curah_hujan_mm": hujan,
        "u_wind": -kec_angin * np.sin(rad_wind),
        "v_wind": -kec_angin * np.cos(rad_wind),
        "sin_doy": np.sin(2 * np.pi * doy / 365.25),
        "cos_doy": np.cos(2 * np.pi * doy / 365.25),
        "bulan_num": ts.month,
        "hari_minggu": ts.day_of_week,
        "hujan_roll3": float(min(50.0, hujan * 0.85)),
        "hujan_roll7": float(min(40.0, hujan * 0.70)),
        "kelembapan_roll3": kelembapan,
        "suhu_roll3": suhu,
        "tekanan_roll3": tekanan,
        "pm25_lag1": pm25_lag1,
        "pm25_lag2": pm25_lag1,
        "pm25_roll3": pm25_lag1,
    }
    return pd.DataFrame([row])[all_features]


def compass_label(deg: float) -> str:
    """Mengubah sudut derajat (0-360) menjadi nama arah mata angin."""
    dirs = [
        "Utara",
        "Timur Laut",
        "Timur",
        "Tenggara",
        "Selatan",
        "Barat Daya",
        "Barat",
        "Barat Laut",
    ]
    return dirs[int((deg + 22.5) // 45) % 8]


def classify_pm25(val: float):
    """Mengelompokkan hasil prediksi terhadap Baku Mutu Harian PP No. 22/2021 (55 µg/m³)."""
    if val <= 55.0:
        return (
            "Memenuhi Baku Mutu Harian (≤ 55 µg/m³)",
            "status-safe",
            "Kualitas udara relatif aman menurut ambang batas harian PP No. 22/2021.",
        )
    if val <= 100.0:
        return (
            "Melebihi Baku Mutu – Sedang/Tinggi (> 55 µg/m³)",
            "status-warn",
            "Konsentrasi melebihi baku mutu harian 55 µg/m³; disarankan memantau kelompok sensitif.",
        )
    return (
        "Polusi Tinggi / Waspada Kabut Asap (> 100 µg/m³)",
        "status-danger",
        "Konsentrasi tinggi. Catatan: model pohon cenderung agak underestimate pada lonjakan ekstrem.",
    )


def render_prediction_card(title: str, value: float, rmse_ref: float, accent: str):
    """Menampilkan kartu hasil prediksi model bertema terang."""
    label, badge_cls, desc = classify_pm25(value)
    st.markdown(
        f"""
        <div class="pred-card" style="border-top: 5px solid {accent};">
            <div style="font-size:0.9rem; font-weight:700; color:#334155;">{title}</div>
            <div style="font-size:2.35rem; font-weight:800; color:#0f172a; margin:0.28rem 0;">
                {value:.2f} <span style="font-size:1rem; font-weight:600; color:#64748b;">µg/m³</span>
            </div>
            <div class="status-pill {badge_cls}">{label}</div>
            <p style="font-size:0.84rem; color:#475569; margin:0.75rem 0 0 0;">
                {desc}<br>
                <span style="color:#64748b;">Acuan RMSE uji model: ± {rmse_ref:.2f} µg/m³</span>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def make_google_pin_icon_url() -> str:
    """Membuat ikon pin lokasi merah ala Google Maps sebagai data URI PNG."""
    img = Image.new("RGBA", (96, 120), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Halo putih tipis di belakang pin agar kontras di peta cerah
    draw.ellipse((11, 5, 85, 79), fill=(255, 255, 255, 240))
    draw.polygon([(15, 59), (81, 59), (48, 117)], fill=(255, 255, 255, 240))

    # Bentuk teardrop pin merah Google Maps (#EA4335)
    draw.ellipse((14, 8, 82, 76), fill=(234, 67, 53, 255))
    draw.polygon([(18, 58), (78, 58), (48, 114)], fill=(234, 67, 53, 255))

    # Lingkaran putih di bagian tengah pin
    draw.ellipse((35, 29, 61, 55), fill=(255, 255, 255, 255))

    buf = BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _make_circle_polygon(center_lat: float, center_lon: float, radius_km: float = 28.0, steps: int = 72) -> list:
    """Membuat koordinat poligon lingkaran geografis agar stabil di semua level zoom."""
    d_lat = radius_km / 111.32
    d_lon = radius_km / (111.32 * math.cos(math.radians(center_lat)))
    ring = []
    for i in range(steps + 1):
        ang = 2.0 * math.pi * i / steps
        ring.append([round(center_lon + d_lon * math.cos(ang), 5), round(center_lat + d_lat * math.sin(ang), 5)])
    return ring


def build_palembang_map():
    """Membangun peta pydeck bertema cerah dengan cakupan lingkaran dan pin ala Google Maps."""
    # Koordinat persis dari header NASA POWER data_meteorologi.csv: lat -2.99, lon 104.3481
    center_lat, center_lon = -2.99, 104.3481
    icon_spec = {
        "url": make_google_pin_icon_url(),
        "width": 96,
        "height": 120,
        "anchorX": 48,
        "anchorY": 114,
    }
    circle_data = [
        {
            "nama": "Area Cakupan Wilayah Palembang & Grid MERRA-2 (Radius 28 km)",
            "keterangan": "Pusat titik: -2,99°, 104,35° (elevasi 16,04 m dpl)",
            "polygon": _make_circle_polygon(center_lat, center_lon, radius_km=28.0),
        }
    ]
    pin_data = [
        {
            "nama": "Pin Lokasi Penelitian Palembang (-2,99°, 104,35°)",
            "lat": center_lat,
            "lon": center_lon,
            "keterangan": "Grid NASA POWER MERRA-2 • Wilayah Kota Palembang & SPKU Musi 2",
            "icon_data": icon_spec,
        }
    ]

    coverage_circle = pdk.Layer(
        "PolygonLayer",
        data=circle_data,
        get_polygon="polygon",
        get_fill_color=[56, 189, 248, 55],
        get_line_color=[2, 132, 199, 210],
        stroked=True,
        filled=True,
        line_width_min_pixels=2,
        pickable=True,
    )
    anchor_dot = pdk.Layer(
        "ScatterplotLayer",
        data=[{"lon": center_lon, "lat": center_lat, "nama": "Titik Koordinat (-2,99°, 104,35°)", "keterangan": "Stasiun/Grid Penelitian"}],
        get_position="[lon, lat]",
        get_fill_color=[234, 67, 53, 210],
        get_line_color=[255, 255, 255, 255],
        stroked=True,
        line_width_min_pixels=2,
        radius_min_pixels=5,
        radius_max_pixels=8,
        get_radius=600,
    )
    pin_layer = pdk.Layer(
        "IconLayer",
        data=pin_data,
        get_icon="icon_data",
        get_position="[lon, lat]",
        get_size=44,
        size_scale=1,
        size_min_pixels=36,
        size_max_pixels=56,
        billboard=True,
        pickable=True,
    )
    return pdk.Deck(
        layers=[coverage_circle, anchor_dot, pin_layer],
        initial_view_state=pdk.ViewState(
            latitude=-2.99, longitude=104.35, zoom=9.2, pitch=0
        ),
        map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
        tooltip={"text": "{nama}\n{keterangan}"},
    )


def render_tab_prediksi(rf_full, xgb_full, rf_cuaca, xgb_cuaca, meta, df_clean, p, p_name, mode_fitur, pilihan_algo):
    """Merender Tab 1: Simulasi & Prediksi PM2.5 yang bersih tanpa opsi lanjutan rumit."""
    metrics = meta["metrics"]
    is_full = mode_fitur.startswith("Dengan Riwayat")

    st.subheader("Simulasi Kondisi Cuaca Hari Ini")
    st.caption(
        "Cukup atur parameter cuaca utama di bawah ini. Seluruh variabel turunan "
        "(vektor angin, siklus kalender, dan rata-rata 3–7 hari) diturunkan otomatis oleh sistem."
    )

    col_in1, col_in2 = st.columns(2)
    with col_in1:
        suhu = st.slider(
            "Suhu Udara (°C)", 24.0, 30.0, float(p["suhu"]), 0.1, key=f"suhu_{p_name}"
        )
        kelembapan = st.slider(
            "Kelembapan Relatif (%)",
            70.0,
            98.0,
            float(p["kelembapan"]),
            0.5,
            key=f"kel_{p_name}",
        )
        tekanan = st.slider(
            "Tekanan Udara (hPa)",
            1004.0,
            1013.0,
            float(p["tekanan"]),
            0.1,
            key=f"tek_{p_name}",
        )
        hujan = st.slider(
            "Curah Hujan Hari Ini (mm/hari)",
            0.0,
            90.0,
            float(p["hujan"]),
            0.5,
            key=f"huj_{p_name}",
        )

    with col_in2:
        tgl_input = st.date_input("Tanggal Estimasi", value=p["tgl"], key=f"tgl_{p_name}")
        kec_angin = st.slider(
            "Kecepatan Angin (km/jam)",
            1.0,
            15.0,
            float(p["kec"]),
            0.1,
            key=f"kec_{p_name}",
        )
        arah_angin = st.slider(
            "Arah Datangnya Angin (°)",
            0.0,
            360.0,
            float(p["arah"]),
            1.0,
            key=f"arah_{p_name}",
            help="120°–180° (Tenggara–Selatan) umumnya berasosiasi dengan kiriman asap saat musim kemarau.",
        )
        st.caption(f"Arah mata angin saat ini: **{arah_angin:.0f}° ({compass_label(arah_angin)})**")

        if is_full:
            pm25_lag1 = st.number_input(
                "PM2.5 Kemarin (µg/m³)",
                0.0,
                500.0,
                float(p["lag1"]),
                1.0,
                key=f"lag1_{p_name}",
                help="Konsentrasi PM2.5 pada 1 hari sebelumnya.",
            )
        else:
            pm25_lag1 = float(p["lag1"])
            st.info("Mode **Berdasarkan Cuaca Saja** aktif — estimasi dihitung murni dari faktor cuaca tanpa PM2.5 kemarin.")

    df_feat = build_features_from_inputs(
        tgl_input,
        suhu,
        kelembapan,
        tekanan,
        kec_angin,
        arah_angin,
        hujan,
        pm25_lag1,
        meta["all_features"],
    )

    if is_full:
        pred_rf = float(np.clip(rf_full.predict(df_feat)[0], 0, None))
        pred_xgb = float(np.clip(xgb_full.predict(df_feat)[0], 0, None))
        rmse_rf = metrics["rf_full"]["test"]["RMSE"]
        rmse_xgb = metrics["xgb_full"]["test"]["RMSE"]
    else:
        X_m = df_feat[meta["meteo_features"]]
        pred_rf = float(np.clip(rf_cuaca.predict(X_m)[0], 0, None))
        pred_xgb = float(np.clip(xgb_cuaca.predict(X_m)[0], 0, None))
        rmse_rf = metrics["rf_cuaca"]["RMSE"]
        rmse_xgb = metrics["xgb_cuaca"]["RMSE"]

    st.divider()
    st.subheader("Hasil Estimasi Konsentrasi PM2.5")

    if pilihan_algo.startswith("Bandingkan"):
        c_rf, c_xgb = st.columns(2)
        with c_rf:
            render_prediction_card("Random Forest Regressor", pred_rf, rmse_rf, "#0284c7")
        with c_xgb:
            render_prediction_card("XGBoost Regressor", pred_xgb, rmse_xgb, "#f59e0b")
        chart_vals = pd.DataFrame(
            {
                "Model": ["Random Forest", "XGBoost", "Baku Mutu (PP 22/2021)", "Rata-rata Palembang"],
                "nilai_pm25": [pred_rf, pred_xgb, 55.0, float(df_clean["pm25"].mean())],
                "Warna": ["#0284c7", "#f59e0b", "#ef4444", "#64748b"],
            }
        )
    elif pilihan_algo.startswith("Random Forest"):
        render_prediction_card("Random Forest Regressor", pred_rf, rmse_rf, "#0284c7")
        chart_vals = pd.DataFrame(
            {
                "Model": ["Random Forest", "Baku Mutu (PP 22/2021)", "Rata-rata Palembang"],
                "nilai_pm25": [pred_rf, 55.0, float(df_clean["pm25"].mean())],
                "Warna": ["#0284c7", "#ef4444", "#64748b"],
            }
        )
    else:
        render_prediction_card("XGBoost Regressor", pred_xgb, rmse_xgb, "#f59e0b")
        chart_vals = pd.DataFrame(
            {
                "Model": ["XGBoost", "Baku Mutu (PP 22/2021)", "Rata-rata Palembang"],
                "nilai_pm25": [pred_xgb, 55.0, float(df_clean["pm25"].mean())],
                "Warna": ["#f59e0b", "#ef4444", "#64748b"],
            }
        )

    st.write("")
    bar = (
        alt.Chart(chart_vals)
        .mark_bar(cornerRadiusTopRight=7, cornerRadiusBottomRight=7)
        .encode(
            x=alt.X("nilai_pm25:Q", title="Konsentrasi PM2.5 (µg/m³)"),
            y=alt.Y("Model:N", sort=None, title=""),
            color=alt.Color("Warna:N", scale=None, legend=None),
            tooltip=["Model", alt.Tooltip("nilai_pm25:Q", title="PM2.5 (µg/m³)", format=".2f")],
        )
        .properties(
            height=190,
            title="Posisi Hasil Prediksi terhadap Baku Mutu Harian (55 µg/m³) & Rata-rata Historis",
        )
    )
    st.altair_chart(bar, use_container_width=True)

    with st.expander("Lihat Rincian Variabel yang Dipakai Model"):
        st.markdown(
            """
            * **Mode Berdasarkan Cuaca Saja (13 variabel):** 6 cuaca harian (`suhu`, `kelembapan`, `tekanan`, `kecepatan angin`, `arah angin`, `curah hujan`), 2 vektor angin (`u_wind`, `v_wind`), serta 5 rata-rata bergerak cuaca (`hujan 3 & 7 hari`, `kelembapan`, `suhu`, dan `tekanan 3 hari`).
            * **Mode Dengan Riwayat PM2.5 (20 variabel):** seluruh 13 variabel cuaca di atas ditambah 4 variabel siklus kalender (`sin/cos` hari ke-*n*, bulan, hari dalam minggu) dan 3 riwayat polusi (`PM2.5 kemarin`, `2 hari lalu`, `rata-rata 3 hari`).
            """
        )


def render_tab_eda(df_clean: pd.DataFrame, df_feat_all: pd.DataFrame):
    """Merender Tab 2: Peta Lokasi & Visualisasi Eksplorasi Data (EDA) Palembang."""
    st.subheader("Peta Lokasi Penelitian & Ringkasan Data")
    map_col, info_col = st.columns([1.45, 1])

    with map_col:
        st.pydeck_chart(build_palembang_map(), use_container_width=True)
        st.caption(
            "Pin merah menunjukkan koordinat titik NASA POWER MERRA-2 (-2,99°, 104,35°, elevasi 16,04 m) "
            "dan lingkaran biru muda menggambarkan estimasi area cakupan wilayah Palembang / SPKU Musi 2."
        )

    with info_col:
        st.markdown(
            f"""
            <div class="info-box">
                <h4 style="margin-top:0; color:#0c4a6e;">Profil Dataset Kota Palembang</h4>
                <ul style="margin-bottom:0; padding-left:1.2rem; color:#334155; font-size:0.92rem; line-height:1.6;">
                    <li><b>Rentang Waktu:</b> 1 Okt 2023 – 30 Sep 2026 (<b>{len(df_clean):,} hari</b>)</li>
                    <li><b>Data Target:</b> Stasiun AQICN Musi 2 Palembang (PM2.5 harian)</li>
                    <li><b>Data Cuaca:</b> NASA POWER MERRA-2 (elevasi grid 16,04 m dpl)</li>
                    <li><b>Imputasi:</b> 39 hari kosong (3,56%) diisi dengan <i>Time Interpolation</i></li>
                    <li><b>Statistik PM2.5:</b> Rata-rata <b>{df_clean['pm25'].mean():.2f} µg/m³</b> |
                        Median <b>{df_clean['pm25'].median():.2f} µg/m³</b> | Maks <b>{df_clean['pm25'].max():.0f} µg/m³</b></li>
                    <li><b>Hari > Baku Mutu (55 µg/m³):</b> <b>{(df_clean['pm25'] > 55).mean()*100:.1f}%</b> dari total hari pengamatan</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    st.subheader("1. Tren Harian Konsentrasi PM2.5 Palembang (2023–2026)")
    df_plot = df_clean.reset_index()[["waktu", "pm25", "curah_hujan_mm", "kelembapan_persen"]]
    ts_chart = (
        alt.Chart(df_plot)
        .mark_area(
            line={"color": "#0284c7", "strokeWidth": 1.6},
            color=alt.Gradient(
                gradient="linear",
                stops=[
                    alt.GradientStop(color="rgba(56, 189, 248, 0.32)", offset=0),
                    alt.GradientStop(color="rgba(56, 189, 248, 0.03)", offset=1),
                ],
                x1=1,
                x2=1,
                y1=1,
                y2=0,
            ),
        )
        .encode(
            x=alt.X("waktu:T", title="Tanggal"),
            y=alt.Y("pm25:Q", title="Konsentrasi PM2.5 (µg/m³)"),
            tooltip=[
                alt.Tooltip("waktu:T", title="Tanggal"),
                alt.Tooltip("pm25:Q", title="PM2.5 (µg/m³)", format=".1f"),
                alt.Tooltip("curah_hujan_mm:Q", title="Curah Hujan (mm)", format=".1f"),
                alt.Tooltip("kelembapan_persen:Q", title="Kelembapan (%)", format=".1f"),
            ],
        )
        .properties(height=300)
        .interactive()
    )
    rule_55 = alt.Chart(pd.DataFrame({"y": [55]})).mark_rule(
        color="#ef4444", strokeDash=[6, 4], strokeWidth=1.8
    ).encode(y="y:Q")
    st.altair_chart(ts_chart + rule_55, use_container_width=True)
    st.caption("Garis putus-putus merah menunjukkan Baku Mutu Harian Nasional (55 µg/m³). Terlihat lonjakan berulang setiap musim kemarau.")

    st.write("")
    c_eda1, c_eda2 = st.columns(2)
    with c_eda1:
        st.subheader("2. Pola Musiman Rata-rata PM2.5 per Bulan")
        df_monthly = (
            df_clean.assign(bulan=df_clean.index.month)
            .groupby("bulan", as_index=False)["pm25"]
            .agg(["mean", "median"])
            .reset_index()
        )
        df_monthly["Bulan"] = df_monthly["bulan"].map(MONTH_NAMES)
        df_monthly["Musim"] = np.where(
            df_monthly["bulan"].isin([8, 9, 10]),
            "Puncak Kemarau (Agu–Okt)",
            "Bulan Lainnya",
        )
        month_chart = (
            alt.Chart(df_monthly)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
            .encode(
                x=alt.X("Bulan:N", sort=list(MONTH_NAMES.values()), title="Bulan"),
                y=alt.Y("mean:Q", title="Rata-rata PM2.5 (µg/m³)"),
                color=alt.Color(
                    "Musim:N",
                    scale=alt.Scale(
                        domain=["Puncak Kemarau (Agu–Okt)", "Bulan Lainnya"],
                        range=["#f59e0b", "#38bdf8"],
                    ),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=[
                    alt.Tooltip("Bulan:N"),
                    alt.Tooltip("mean:Q", title="Rata-rata", format=".2f"),
                    alt.Tooltip("median:Q", title="Median", format=".2f"),
                ],
            )
            .properties(height=300)
        )
        st.altair_chart(month_chart, use_container_width=True)

    with c_eda2:
        st.subheader("3. Distribusi Konsentrasi PM2.5 Harian")
        hist_chart = (
            alt.Chart(df_clean.reset_index())
            .mark_bar(color="#14b8a6", opacity=0.82, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("pm25:Q", bin=alt.Bin(maxbins=28), title="Rentang Konsentrasi PM2.5 (µg/m³)"),
                y=alt.Y("count():Q", title="Jumlah Hari"),
                tooltip=[alt.Tooltip("count():Q", title="Jumlah Hari")],
            )
            .properties(height=300)
        )
        rule_x = alt.Chart(pd.DataFrame({"x": [55]})).mark_rule(
            color="#ef4444", strokeDash=[5, 4], strokeWidth=2
        ).encode(x="x:Q")
        st.altair_chart(hist_chart + rule_x, use_container_width=True)
        st.caption("Sebaran condong ke kanan (right-skewed): mayoritas hari di kisaran 50–100 µg/m³, namun ada ekor kanan hingga 391 µg/m³.")

    st.divider()
    c_corr1, c_corr2 = st.columns(2)
    with c_corr1:
        st.subheader("4. Korelasi Spearman Parameter Cuaca vs PM2.5")
        corr_cols = {
            "curah_hujan_mm": "Curah Hujan Harian",
            "kelembapan_persen": "Kelembapan Relatif",
            "arah_angin_derajat": "Arah Angin (°)",
            "kecepatan_angin_kmh": "Kecepatan Angin",
            "tekanan_hPa": "Tekanan Permukaan",
            "suhu_2m_C": "Suhu Udara (2m)",
        }
        corr_series = df_clean[["pm25"] + list(corr_cols.keys())].corr(method="spearman")["pm25"].drop("pm25")
        df_corr = pd.DataFrame(
            {
                "Parameter": [corr_cols[k] for k in corr_series.index],
                "Korelasi (ρ)": corr_series.values,
                "Arah": np.where(corr_series.values < 0, "Menurunkan PM2.5 (-)", "Meningkatkan PM2.5 (+)"),
            }
        ).sort_values("Korelasi (ρ)")
        corr_chart = (
            alt.Chart(df_corr)
            .mark_bar(cornerRadius=5)
            .encode(
                x=alt.X("Korelasi (ρ):Q", title="Koefisien Korelasi Spearman (ρ)", scale=alt.Scale(domain=[-0.65, 0.45])),
                y=alt.Y("Parameter:N", sort=df_corr["Parameter"].tolist(), title=""),
                color=alt.Color(
                    "Arah:N",
                    scale=alt.Scale(
                        domain=["Menurunkan PM2.5 (-)", "Meningkatkan PM2.5 (+)"],
                        range=["#0284c7", "#f97316"],
                    ),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=["Parameter", alt.Tooltip("Korelasi (ρ):Q", format=".3f")],
            )
            .properties(height=300)
        )
        st.altair_chart(corr_chart, use_container_width=True)

    with c_corr2:
        st.subheader("5. Hubungan Bivariat Faktor Cuaca vs PM2.5")
        col_map = {
            "Curah Hujan Harian (mm/hari)": "curah_hujan_mm",
            "Hujan Rata-7Hari (mm/hari)": "hujan_roll7",
            "Kelembapan Relatif (%)": "kelembapan_persen",
            "Kelembapan Rata-3Hari (%)": "kelembapan_roll3",
            "Kecepatan Angin (km/jam)": "kecepatan_angin_kmh",
            "Arah Datangnya Angin (°)": "arah_angin_derajat",
            "Tekanan Permukaan (hPa)": "tekanan_hPa",
            "Suhu Udara (°C)": "suhu_2m_C",
        }
        var_choice = st.selectbox(
            "Pilih Variabel Cuaca untuk Dilihat Polanya",
            list(col_map.keys()),
            index=1,
        )
        chosen_col = col_map[var_choice]
        rho_val = float(df_feat_all[[chosen_col, "pm25"]].corr(method="spearman").iloc[0, 1])

        df_scat = df_feat_all[[chosen_col, "pm25"]].dropna().reset_index()
        pts_scat = (
            alt.Chart(df_scat)
            .mark_circle(size=36, opacity=0.45, color="#0ea5e9")
            .encode(
                x=alt.X(f"{chosen_col}:Q", title=var_choice),
                y=alt.Y("pm25:Q", title="PM2.5 (µg/m³)"),
                tooltip=[
                    alt.Tooltip("waktu:T", title="Tanggal"),
                    alt.Tooltip(f"{chosen_col}:Q", title=var_choice, format=".2f"),
                    alt.Tooltip("pm25:Q", title="PM2.5", format=".1f"),
                ],
            )
        )
        trend_line = pts_scat.transform_regression(chosen_col, "pm25").mark_line(
            color="#ef4444", strokeWidth=2.5
        )
        st.altair_chart((pts_scat + trend_line).properties(height=255), use_container_width=True)
        st.caption(f"Korelasi Spearman **{var_choice}** vs PM2.5: **ρ = {rho_val:.3f}**.")


def render_tab_evaluasi(rf_full, xgb_full, rf_cuaca, xgb_cuaca, meta, df_clean):
    """Merender Tab 3: Perbandingan Metode, Fitur Berpengaruh, Uji Aktual vs Prediksi & Metodologi."""
    metrics = meta["metrics"]
    bundle = compute_evaluation_bundle(rf_full, xgb_full, rf_cuaca, xgb_cuaca, meta)

    st.subheader("1. Perbandingan Performa Antar Metode & Skenario Fitur")
    df_comp = pd.DataFrame(
        [
            {
                "Metode": "RF Penuh (20 Fitur)",
                "R² Uji": metrics["rf_full"]["test"]["R2"],
                "RMSE Uji (µg/m³)": metrics["rf_full"]["test"]["RMSE"],
                "MAE Uji (µg/m³)": metrics["rf_full"]["test"]["MAE"],
            },
            {
                "Metode": "XGBoost Penuh (20 Fitur)",
                "R² Uji": metrics["xgb_full"]["test"]["R2"],
                "RMSE Uji (µg/m³)": metrics["xgb_full"]["test"]["RMSE"],
                "MAE Uji (µg/m³)": metrics["xgb_full"]["test"]["MAE"],
            },
            {
                "Metode": "RF Cuaca Murni (13 Fitur)",
                "R² Uji": metrics["rf_cuaca"]["R2"],
                "RMSE Uji (µg/m³)": metrics["rf_cuaca"]["RMSE"],
                "MAE Uji (µg/m³)": metrics["rf_cuaca"]["MAE"],
            },
            {
                "Metode": "XGBoost Cuaca Murni (13 Fitur)",
                "R² Uji": metrics["xgb_cuaca"]["R2"],
                "RMSE Uji (µg/m³)": metrics["xgb_cuaca"]["RMSE"],
                "MAE Uji (µg/m³)": metrics["xgb_cuaca"]["MAE"],
            },
        ]
    )

    c_m1, c_m2 = st.columns(2)
    with c_m1:
        r2_bar = (
            alt.Chart(df_comp)
            .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
            .encode(
                x=alt.X("R² Uji:Q", title="Skor R² Uji (semakin tinggi semakin baik)", scale=alt.Scale(domain=[0, 0.9])),
                y=alt.Y("Metode:N", sort=df_comp["Metode"].tolist(), title=""),
                color=alt.Color(
                    "Metode:N",
                    scale=alt.Scale(range=["#0284c7", "#f59e0b", "#38bdf8", "#fbbf24"]),
                    legend=None,
                ),
                tooltip=["Metode", alt.Tooltip("R² Uji:Q", format=".4f"), alt.Tooltip("RMSE Uji (µg/m³):Q", format=".2f")],
            )
            .properties(height=230, title="Perbandingan Akurasi (R² Test)")
        )
        st.altair_chart(r2_bar, use_container_width=True)

    with c_m2:
        rmse_bar = (
            alt.Chart(df_comp)
            .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
            .encode(
                x=alt.X("RMSE Uji (µg/m³):Q", title="RMSE Uji µg/m³ (semakin kecil semakin baik)"),
                y=alt.Y("Metode:N", sort=df_comp["Metode"].tolist(), title=""),
                color=alt.Color(
                    "Metode:N",
                    scale=alt.Scale(range=["#0284c7", "#f59e0b", "#38bdf8", "#fbbf24"]),
                    legend=None,
                ),
                tooltip=["Metode", alt.Tooltip("RMSE Uji (µg/m³):Q", format=".2f"), alt.Tooltip("MAE Uji (µg/m³):Q", format=".2f")],
            )
            .properties(height=230, title="Perbandingan Galat Prediksi (RMSE Test)")
        )
        st.altair_chart(rmse_bar, use_container_width=True)

    # Tabel lengkap (lebar penuh agar rapi dan tidak terpotong)
    st.markdown("#### Tabel Ringkasan Evaluasi Akhir")
    df_eval = pd.DataFrame(
        [
            {
                "Model": "Random Forest (20 Fitur)",
                "R² Train": metrics["rf_full"]["train"]["R2"],
                "R² Test": metrics["rf_full"]["test"]["R2"],
                "RMSE (µg/m³)": metrics["rf_full"]["test"]["RMSE"],
                "MAE (µg/m³)": metrics["rf_full"]["test"]["MAE"],
                "sMAPE (%)": metrics["rf_full"]["test"]["sMAPE"],
                "5-Fold CV R²": f"{metrics['rf_full']['cv_mean']:.4f} ± {metrics['rf_full']['cv_std']:.4f}",
                "Recall >55": f"{bundle['recall_rf']:.1f}%",
            },
            {
                "Model": "XGBoost (20 Fitur)",
                "R² Train": metrics["xgb_full"]["train"]["R2"],
                "R² Test": metrics["xgb_full"]["test"]["R2"],
                "RMSE (µg/m³)": metrics["xgb_full"]["test"]["RMSE"],
                "MAE (µg/m³)": metrics["xgb_full"]["test"]["MAE"],
                "sMAPE (%)": metrics["xgb_full"]["test"]["sMAPE"],
                "5-Fold CV R²": f"{metrics['xgb_full']['cv_mean']:.4f} ± {metrics['xgb_full']['cv_std']:.4f}",
                "Recall >55": f"{bundle['recall_xgb']:.1f}%",
            },
            {
                "Model": "RF Cuaca Murni (13 Fitur)",
                "R² Train": None,
                "R² Test": metrics["rf_cuaca"]["R2"],
                "RMSE (µg/m³)": metrics["rf_cuaca"]["RMSE"],
                "MAE (µg/m³)": metrics["rf_cuaca"]["MAE"],
                "sMAPE (%)": metrics["rf_cuaca"]["sMAPE"],
                "5-Fold CV R²": "—",
                "Recall >55": "—",
            },
            {
                "Model": "XGBoost Cuaca Murni (13 Fitur)",
                "R² Train": None,
                "R² Test": metrics["xgb_cuaca"]["R2"],
                "RMSE (µg/m³)": metrics["xgb_cuaca"]["RMSE"],
                "MAE (µg/m³)": metrics["xgb_cuaca"]["MAE"],
                "sMAPE (%)": metrics["xgb_cuaca"]["sMAPE"],
                "5-Fold CV R²": "—",
                "Recall >55": "—",
            },
        ]
    )
    st.dataframe(df_eval.round(4), use_container_width=True, hide_index=True)
    st.caption(
        f"Recall >55 mengukur ketepatan mendeteksi {bundle['n_over55']} hari uji yang melebihi Baku Mutu Harian PP No. 22/2021."
    )

    st.divider()
    st.subheader("2. Fitur yang Paling Berpengaruh (Feature Importance)")
    mode_imp = st.radio(
        "Tampilkan Pengaruh Fitur untuk:",
        [
            "Model Lengkap (20 Fitur — Top 10)",
            "Model Cuaca Murni (13 Fitur — Melihat Pengaruh Unsur Cuaca Tanpa Riwayat PM2.5)",
        ],
        horizontal=True,
    )
    if mode_imp.startswith("Model Lengkap"):
        df_imp_show = bundle["df_imp_full"].head(10).copy()
        imp_title = "10 Fitur Paling Berpengaruh pada Model Lengkap (Random Forest vs XGBoost)"
    else:
        df_imp_show = bundle["df_imp_meteo"].copy()
        imp_title = "Peringkat Seluruh 13 Fitur Cuaca Murni (Tanpa Riwayat PM2.5 & Kalender)"

    df_imp_long = df_imp_show.melt(
        id_vars=["Fitur", "Rata-rata (%)"],
        value_vars=["Random Forest (%)", "XGBoost (%)"],
        var_name="Algoritma",
        value_name="Bobot Pengaruh (%)",
    )
    imp_chart = (
        alt.Chart(df_imp_long)
        .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
        .encode(
            x=alt.X("Bobot Pengaruh (%):Q", title="Kontribusi Pentingnya Fitur (%)"),
            y=alt.Y("Fitur:N", sort=df_imp_show["Fitur"].tolist(), title=""),
            yOffset="Algoritma:N",
            color=alt.Color(
                "Algoritma:N",
                scale=alt.Scale(
                    domain=["Random Forest (%)", "XGBoost (%)"],
                    range=["#0284c7", "#f59e0b"],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["Fitur", "Algoritma", alt.Tooltip("Bobot Pengaruh (%):Q", format=".2f")],
        )
        .properties(height=max(270, 28 * len(df_imp_show)), title=imp_title)
    )
    st.altair_chart(imp_chart, use_container_width=True)

    st.divider()
    st.subheader("3. Evaluasi Akurasi pada Seluruh 219 Hari Data Uji: Aktual vs Prediksi")
    df_tp = bundle["df_test_preds"]
    c_sc1, c_sc2 = st.columns(2)

    with c_sc1:
        algo_scat = st.radio(
            "Pilih Model pada Scatter Plot",
            ["Random Forest", "XGBoost"],
            horizontal=True,
        )
        st.markdown(f"**Sebaran Aktual vs Prediksi {algo_scat} (Garis Ideal 1:1)**")
        max_axis = float(max(df_tp["Aktual"].max(), df_tp[algo_scat].max()) * 1.05)
        diag = alt.Chart(pd.DataFrame({"x": [0, max_axis], "y": [0, max_axis]})).mark_line(
            color="#64748b", strokeDash=[5, 4], strokeWidth=1.6
        ).encode(x="x:Q", y="y:Q")
        scat = (
            alt.Chart(df_tp)
            .mark_circle(size=52, opacity=0.72)
            .encode(
                x=alt.X("Aktual:Q", title="PM2.5 Aktual (µg/m³)", scale=alt.Scale(domain=[0, max_axis])),
                y=alt.Y(f"{algo_scat}:Q", title=f"Prediksi {algo_scat} (µg/m³)", scale=alt.Scale(domain=[0, max_axis])),
                color=alt.Color(
                    "Kategori:N",
                    scale=alt.Scale(
                        domain=["Aman (≤ 55 µg/m³)", "Sedang (55–100 µg/m³)", "Tinggi (> 100 µg/m³)"],
                        range=["#16a34a", "#0284c7", "#ef4444"],
                    ),
                    legend=alt.Legend(orient="bottom", title=None),
                ),
                tooltip=[
                    alt.Tooltip("waktu:T", title="Tanggal"),
                    alt.Tooltip("Aktual:Q", format=".2f"),
                    alt.Tooltip(f"{algo_scat}:Q", format=".2f"),
                ],
            )
            .properties(height=310)
        )
        st.altair_chart(scat + diag, use_container_width=True)

    with c_sc2:
        st.markdown("**Profil Deret Waktu 219 Hari Uji: Aktual vs RF vs XGBoost**")
        df_tp_long = df_tp.melt(
            id_vars=["waktu"],
            value_vars=["Aktual", "Random Forest", "XGBoost"],
            var_name="Seri",
            value_name="nilai_pm25",
        )
        line_test = (
            alt.Chart(df_tp_long)
            .mark_line(strokeWidth=1.7)
            .encode(
                x=alt.X("waktu:T", title="Tanggal Sampel Uji (Diurutkan 2023–2026)"),
                y=alt.Y("nilai_pm25:Q", title="Konsentrasi PM2.5 (µg/m³)"),
                color=alt.Color(
                    "Seri:N",
                    scale=alt.Scale(
                        domain=["Aktual", "Random Forest", "XGBoost"],
                        range=["#334155", "#0284c7", "#f59e0b"],
                    ),
                    legend=alt.Legend(orient="bottom", title=None),
                ),
                tooltip=[
                    alt.Tooltip("waktu:T", title="Tanggal"),
                    "Seri:N",
                    alt.Tooltip("nilai_pm25:Q", title="PM2.5 (µg/m³)", format=".1f"),
                ],
            )
            .properties(height=355)
            .interactive()
        )
        st.altair_chart(line_test, use_container_width=True)

    st.divider()
    c_m1, c_m2 = st.columns(2)
    with c_m1:
        st.markdown(
            """
            <div class="info-box">
                <h4 style="margin-top:0; color:#0c4a6e;">Ringkasan Alur Metodologi</h4>
                <ol style="margin-bottom:0; padding-left:1.2rem; color:#334155; font-size:0.9rem; line-height:1.58;">
                    <li><b>Data & Imputasi:</b> 1.096 hari (Okt 2023–Sep 2026); 39 hari kosong (3,56%) diisi memakai <i>Time Interpolation</i> (RMSE masking terendah 18,06 µg/m³).</li>
                    <li><b>Rekayasa 20 Fitur:</b> 6 cuaca mentah, vektor angin (<i>u, v</i>), siklus musiman (<i>sin/cos</i>), akumulasi cuaca 3 &amp; 7 hari, serta riwayat PM2.5.</li>
                    <li><b>Evaluasi 80:20:</b> 875 hari latih &amp; 219 hari uji acak (<code>random_state=42</code>) agar musim kemarau ekstrem &amp; normal terwakili seimbang; <i>tuning</i> <code>RandomizedSearchCV</code> 5-fold khusus di data latih.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_m2:
        st.markdown(
            """
            <div class="info-box" style="border-left-color:#14b8a6;">
                <h4 style="margin-top:0; color:#0c4a6e;">Temuan Utama &amp; Batasan Model</h4>
                <ul style="margin-bottom:0; padding-left:1.2rem; color:#334155; font-size:0.9rem; line-height:1.58;">
                    <li><b>Performa Seimbang:</b> Random Forest dan XGBoost mencatat R² ≈ 0,76 dengan kemampuan deteksi hari melampaui baku mutu (&gt; 55 µg/m³) mencapai <b>95%–98%</b>.</li>
                    <li><b>Peran Cuaca Murni:</b> Tanpa data PM2.5 kemarin, 13 variabel cuaca saja mampu menjelaskan <b>64%–68%</b> variasi PM2.5 (terkuat: Curah Hujan &amp; Kelembapan).</li>
                    <li><b>Batasan:</b> Model bersifat <i>nowcasting</i> (estimasi hari yang sama) dan cenderung sedikit <i>underestimate</i> pada lonjakan asap ekstrem (&gt; 120 µg/m³).</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Opsional kalender penuh 1.094 hari tersembunyi rapi di expander paling bawah
    with st.expander("Cek Prediksi pada Tanggal Historis Tertentu (Kalender Lengkap 2023–2026)"):
        _, df_feat_all = load_clean_dataset()
        df_model = df_feat_all.dropna().copy()
        min_d = df_model.index.min().date()
        max_d = df_model.index.max().date()
        chosen_d = st.date_input(
            "Pilih Tanggal Historis (Semua Hari Tersedia)",
            value=date(2026, 8, 23),
            min_value=min_d,
            max_value=max_d,
        )
        d_str = chosen_d.strftime("%Y-%m-%d")
        ts_pick = pd.Timestamp(chosen_d)
        row_real = df_clean.loc[ts_pick]
        X_pick = df_model.loc[[ts_pick], meta["all_features"]]
        akt_v = float(row_real["pm25"])
        rf_v = float(np.clip(rf_full.predict(X_pick)[0], 0, None))
        xgb_v = float(np.clip(xgb_full.predict(X_pick)[0], 0, None))

        status_lbl = (
            "Data Uji Asli (Unseen Test Set)"
            if d_str in bundle["test_dates_set"]
            else "Data Latih (Train Set)"
        )
        st.caption(f"Status Tanggal **{d_str}**: **{status_lbl}**")
        hm1, hm2, hm3 = st.columns(3)
        hm1.metric("PM2.5 Aktual (Musi 2)", f"{akt_v:.2f} µg/m³")
        hm2.metric("Prediksi Random Forest", f"{rf_v:.2f} µg/m³", f"{rf_v - akt_v:+.2f} µg/m³")
        hm3.metric("Prediksi XGBoost", f"{xgb_v:.2f} µg/m³", f"{xgb_v - akt_v:+.2f} µg/m³")


def main():
    """Fungsi utama aplikasi Streamlit."""
    rf_full, xgb_full, rf_cuaca, xgb_cuaca, meta = load_artifacts()
    df_clean, df_feat_all = load_clean_dataset()
    metrics = meta["metrics"]

    # ==========================================================================
    # HERO HEADER & KPI UTAMA (TEMA TERANG)
    # ==========================================================================
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">Proyek Sains Data • Kelompok 4 RB • Kota Palembang</div>
            <div class="hero-title">Dashboard Analisis &amp; Prediksi PM2.5 Berdasarkan Faktor Meteorologi</div>
            <p class="hero-sub">
                Komparasi <b>Random Forest Regressor</b> vs <b>XGBoost Regressor</b> pada data harian
                Stasiun Musi 2 Palembang (AQICN) &amp; NASA POWER MERRA-2 (Oktober 2023 – September 2026).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top: 4px solid #0284c7;">
                <div class="kpi-label">Akurasi Prediksi Utama (R²)</div>
                <div class="kpi-value">{metrics['rf_full']['test']['R2']:.4f}</div>
                <div class="kpi-note">RF: {metrics['rf_full']['test']['R2']:.4f} | XGB: {metrics['xgb_full']['test']['R2']:.4f} (cuaca + riwayat PM2.5)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top: 4px solid #0d9488;">
                <div class="kpi-label">Rata-rata Selisih Prediksi (RMSE)</div>
                <div class="kpi-value">{metrics['rf_full']['test']['RMSE']:.2f} µg/m³</div>
                <div class="kpi-note">MAE: {metrics['rf_full']['test']['MAE']:.2f} µg/m³ pada 219 hari uji</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top: 4px solid #f59e0b;">
                <div class="kpi-label">Akurasi Jika Cuaca Saja (R²)</div>
                <div class="kpi-value">{metrics['rf_cuaca']['R2']*100:.1f}%</div>
                <div class="kpi-note">Tanpa data PM2.5 kemarin (RF {metrics['rf_cuaca']['R2']*100:.1f}% | XGB {metrics['xgb_cuaca']['R2']*100:.1f}%)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            """
            <div class="kpi-card" style="border-top: 4px solid #38bdf8;">
                <div class="kpi-label">Faktor Cuaca Terkuat</div>
                <div class="kpi-value">Curah Hujan</div>
                <div class="kpi-note">Diikuti Kelembapan (ρ = -0,478) &amp; Angin</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    # ==========================================================================
    # SIDEBAR KONTROL
    # ==========================================================================
    with st.sidebar:
        st.header("Pengaturan Simulasi")
        mode_fitur = st.radio(
            "Pilih Mode Pemodelan",
            [
                "Dengan Riwayat PM2.5 (Akurasi Tertinggi)",
                "Berdasarkan Cuaca Saja (Tanpa PM2.5 Kemarin)",
            ],
            help="Pilih 'Dengan Riwayat PM2.5' untuk akurasi tertinggi, atau 'Berdasarkan Cuaca Saja' bila hanya memakai data cuaca.",
        )

        pilihan_algo = st.selectbox(
            "Algoritma yang Ditampilkan",
            [
                "Bandingkan Keduanya (RF vs XGBoost)",
                "Random Forest Regressor saja",
                "XGBoost Regressor saja",
            ],
        )

        st.divider()
        st.subheader("Contoh Skenario Cuaca")
        if "preset" not in st.session_state:
            st.session_state["preset"] = "normal"

        col_p1, col_p2 = st.columns(2)
        if col_p1.button("Musim Kemarau", use_container_width=True):
            st.session_state["preset"] = "kemarau"
        if col_p2.button("Hari Hujan", use_container_width=True):
            st.session_state["preset"] = "hujan"
        if st.button("Kondisi Normal", use_container_width=True):
            st.session_state["preset"] = "normal"

        st.divider()
        st.caption(
            "Ambang Baku Mutu Harian PP No. 22/2021: **55 µg/m³**. "
            "Model melakukan *nowcasting* (estimasi hari yang sama)."
        )

    presets = {
        "normal": dict(tgl=date(2025, 6, 15), suhu=26.8, kelembapan=88.0, tekanan=1008.5, kec=5.9, arah=150.0, hujan=4.0, lag1=73.0),
        "kemarau": dict(tgl=date(2025, 9, 20), suhu=27.8, kelembapan=78.5, tekanan=1010.2, kec=8.2, arah=138.0, hujan=0.0, lag1=185.0),
        "hujan": dict(tgl=date(2025, 1, 20), suhu=25.8, kelembapan=93.0, tekanan=1007.2, kec=4.5, arah=290.0, hujan=24.0, lag1=48.0),
    }
    p_name = st.session_state["preset"]
    p = presets[p_name]

    # ==========================================================================
    # 3 TAB UTAMA LENGKAP
    # ==========================================================================
    tab_pred, tab_eda, tab_eval = st.tabs(
        [
            "Simulasi & Prediksi PM2.5",
            "Peta & Eksplorasi Data (EDA)",
            "Perbandingan Metode, Fitur & Evaluasi",
        ]
    )

    with tab_pred:
        render_tab_prediksi(rf_full, xgb_full, rf_cuaca, xgb_cuaca, meta, df_clean, p, p_name, mode_fitur, pilihan_algo)

    with tab_eda:
        render_tab_eda(df_clean, df_feat_all)

    with tab_eval:
        render_tab_evaluasi(rf_full, xgb_full, rf_cuaca, xgb_cuaca, meta, df_clean)


if __name__ == "__main__":
    main()
