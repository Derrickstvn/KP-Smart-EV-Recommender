"""
Smart EV Recommender — Streamlit Web App
Sistem Rekomendasi & Simulasi Finansial Kendaraan Listrik

Alur Pengguna:
  1. Form (11 pertanyaan profil)
  2. Prediksi AI + Rekomendasi kendaraan
  3. Pilih kendaraan → Simulasi Kredit
  4. Dashboard performa model AI (teknis)
"""

import streamlit as st
import pandas as pd
import pickle
import os
from credit_simulation import simulasi_cicilan, cek_kelayakan_cicilan, simulasi_dp, simulasi_finansial_idr, semua_tenor, PILIHAN_TENOR
from recommendation_engine import determine_price_category, PRICE_CATEGORY_LABEL
from eda_charts import (
    EDA_CARD_CSS, CARD_COLORS,
    prepare_raw_data, prepare_features_data,
    plot_factor_vs_leads, plot_demografi_vs_leads, plot_multivariat,
    simulate_top_recommendations, plot_top_recommended_cars,
)

# ─────────────────────────────────────────────
#  KONFIGURASI HALAMAN
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Smart EV Recommender",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# CSS minimalis — flat design, eco-friendly palette
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"], .stMarkdown {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
    }
    .main-header {
        font-size: 1.8rem; font-weight: 700; color: #0F172A;
        margin-bottom: 0.2rem; letter-spacing: -0.02em;
    }
    .sub-header {
        font-size: 0.95rem; color: #475569; margin-bottom: 2rem;
    }
    .car-card {
        border: 1px solid #F1F5F9; border-radius: 8px; padding: 1.5rem;
        background: #F8FAFC; box-shadow: 0 1px 3px 0 rgba(15,23,42,0.05);
        transition: transform 0.2s ease, box-shadow 0.2s ease; margin-bottom: 1rem;
    }
    .car-card:hover { box-shadow: 0 4px 6px -1px rgba(15,23,42,0.08); }
    .car-name  { font-size: 1.1rem; font-weight: 600; color: #0F172A; margin-bottom: 0.4rem; }
    .car-spec  { font-size: 0.85rem; color: #475569; margin: 0.25rem 0; line-height: 1.4; }

    .badge-budget { background:#CCFBF1; color:#115E59; padding:3px 10px; border-radius:4px; font-size:0.75rem; font-weight:600; text-transform:uppercase; }
    .badge-menengah { background:#E0F2FE; color:#0369A1; padding:3px 10px; border-radius:4px; font-size:0.75rem; font-weight:600; text-transform:uppercase; }
    .badge-premium { background:#F3E8FF; color:#6B21A8; padding:3px 10px; border-radius:4px; font-size:0.75rem; font-weight:600; text-transform:uppercase; }

    hr { border: none; border-top: 1px solid #E2E8F0; margin: 1.5rem 0; }
    header {visibility: hidden;} #MainMenu {visibility: hidden;} footer {visibility: hidden;}

    .block-container {
        padding-top: 1.5rem !important; padding-bottom: 2rem !important;
        padding-left: 3rem !important; padding-right: 3rem !important;
    }
    div.stButton > button {
        border-radius: 6px !important; border: 1px solid #0D9488 !important;
        background-color: transparent !important; color: #0D9488 !important;
        font-weight: 500 !important; font-size: 0.9rem !important;
        padding: 0.4rem 1rem !important; transition: all 0.2s ease !important;
    }
    div.stButton > button:hover {
        background-color: #0D9488 !important; color: #FFFFFF !important;
        box-shadow: 0 2px 4px rgba(13,148,136,0.1) !important;
    }
    div.stButton > button[kind="primary"] {
        background-color: #0D9488 !important; color: #FFFFFF !important; border: none !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #0F766E !important; box-shadow: 0 4px 6px rgba(13,148,136,0.15) !important;
    }
    div[data-testid="stSegmentedControl"] button {
        padding: 0.6rem 1.5rem !important; min-height: 2.8rem !important; border-radius: 6px !important;
    }
    div[data-testid="stSegmentedControl"] button p {
        font-size: 1.05rem !important; font-weight: 600 !important;
    }

    /* ── Toggle / Switch — lebih besar & jelas ─────────────── */
    div[data-testid="stToggle"] label {
        font-size: 1.05rem !important;
        font-weight: 600 !important;
        color: #0F172A !important;
        gap: 0.75rem !important;
        align-items: center !important;
    }
    div[data-testid="stToggle"] label span[data-testid="stToggleLabel"] {
        font-size: 1.05rem !important;
    }
    /* Track (rel terkecil) */
    div[data-testid="stToggle"] input + div {
        width: 3.2rem !important;
        height: 1.75rem !important;
        border-radius: 999px !important;
    }
    /* Thumb (bulatan) */
    div[data-testid="stToggle"] input + div > div {
        width: 1.35rem !important;
        height: 1.35rem !important;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  LOAD ARTEFAK MODEL (cached)
# ─────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model    = pickle.load(open("models/xgboost_ev_model.pkl",  "rb"))
    encoders = pickle.load(open("models/label_encoders.pkl",    "rb"))
    features = pickle.load(open("models/feature_names.pkl",     "rb"))
    catalog  = pd.read_csv("data/catalog_ev.csv")
    return model, encoders, features, catalog

@st.cache_data
def load_eda_data():
    df_raw      = pd.read_csv("data/raw/global_ev_adoption_behavior_2026.csv")
    df_features = pd.read_csv("data/processed/ev_adoption_features.csv")
    df_catalog  = pd.read_csv("data/catalog_ev.csv")
    return df_raw, df_features, df_catalog

model, encoders, feature_names, catalog = load_artifacts()

# ─────────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────────
for key, default in [
    ("halaman", "form"),
    ("mobil_dipilih", None),
    ("profil_user", {}),
    ("hasil_prediksi", None),
    ("rekomendasi", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ─────────────────────────────────────────────
#  NAVBAR
# ─────────────────────────────────────────────
col_brand, col_nav = st.columns([1.8, 1.2])
with col_brand:
    st.markdown('<p style="font-size:1.85rem;font-weight:700;color:#0F172A;margin:0;padding-top:2px;' \
    'letter-spacing:-0.02em;">Smart EV Recommender</p>', unsafe_allow_html=True)
with col_nav:
    tab_aktif_default = "Rekomendasi" if st.session_state["halaman"] in ["form", "simulasi"] else "Dashboard AI"
    pilihan_menu = st.segmented_control(
        "Menu", options=["Rekomendasi", "Dashboard AI"],
        default=tab_aktif_default, label_visibility="collapsed"
    )
    if pilihan_menu == "Rekomendasi" and st.session_state["halaman"] == "dashboard":
        st.session_state["halaman"] = "form"
        st.session_state["hasil_prediksi"] = None
        st.rerun()
    elif pilihan_menu == "Dashboard AI" and st.session_state["halaman"] != "dashboard":
        st.session_state["halaman"] = "dashboard"
        st.rerun()

st.markdown('<div style="margin-top:-0.5rem;"></div>', unsafe_allow_html=True)
st.markdown("---")

# ─────────────────────────────────────────────
#  HELPER
# ─────────────────────────────────────────────
BADGE_MAP = {"Budget": "badge-budget", "Menengah": "badge-menengah", "Premium": "badge-premium"}
LABEL_MAP = {"Budget": "Budget", "Menengah": "Menengah", "Premium": "Premium"}
CITY_ENC  = {"Rural": 0, "Suburban": 1, "Urban": 2}
VEH_ENC   = {"Hatchback": 0, "SUV": 1, "Sedan": 2, "Truck": 3}

def encode_and_predict(profil):
    row = {
        "age"                           : profil["age"],
        "city_type"                     : CITY_ENC[profil["city_type"]],
        "daily_commute_km"              : profil["daily_commute_km"],
        "current_vehicle_type"          : VEH_ENC[profil["current_vehicle_type"]],
        "vehicle_age_years"             : profil["vehicle_age_years"],
        "fuel_expense_per_month"        : profil["fuel_expense_per_month"],
        "charging_station_accessibility": profil["charging_station_accessibility"],
        "nearest_charging_station_km"   : profil["nearest_charging_station_km"],
        "home_charging_available"       : profil["home_charging_available"],
        "previous_ev_experience"        : profil["previous_ev_experience"],
        "annual_income_idr"             : profil["annual_income_idr"],
    }
    df_input = pd.DataFrame([row])[feature_names]
    label = int(model.predict(df_input)[0])
    prob  = float(model.predict_proba(df_input)[0][1])
    return label, prob

def get_recommendations(profil, label, tenor_tahun: int = 5):
    income     = profil["annual_income_idr"]
    city       = profil["city_type"]
    daily_km   = profil["daily_commute_km"]
    home_chg   = profil["home_charging_available"]
    spklu_km   = profil["nearest_charging_station_km"]

    if label == 0:
        return {"status": "not_ready", "price_category": None,
                "budget_estimate": None, "recommended_cars": [],
                "warnings": [], "messages": []}

    # Kirim tenor_tahun agar kategori konsisten dengan simulasi kredit
    price_cat, harga_max = determine_price_category(income, city, tenor_tahun)
    min_range = daily_km * 1.5

    # Tentukan kategori yang boleh ditampilkan (Premium boleh lihat Premium, Menengah, Budget; Menengah boleh lihat Menengah, Budget)
    allowed_cats = [price_cat]
    if price_cat == "Premium":
        allowed_cats = ["Premium", "Menengah", "Budget"]
    elif price_cat == "Menengah":
        allowed_cats = ["Menengah", "Budget"]

    # Filter 1: kategori harga yang diizinkan
    cars = catalog[catalog["price_category"].isin(allowed_cats)].copy()
    # Filter 2: hanya mobil <= harga_max DSR
    cars = cars[cars["price_avg_idr"] <= harga_max]

    warnings = []
    # Fallback: jika tidak ada mobil sama sekali
    if len(cars) == 0:
        return {"status": "conditional", "price_category": price_cat,
                "budget_estimate": harga_max, "recommended_cars": [],
                "warnings": ["Tidak ditemukan kendaraan yang sesuai dengan profil finansial saat ini."], "messages": []}

    # Check apakah ada mobil kategori utama user yang lolos filter
    has_primary = price_cat in cars["price_category"].values
    if not has_primary:
        # Jika kategori utama kosong, beri tahu user bahwa kami menampilkan alternatif kategori di bawahnya
        for fb_cat in ["Menengah", "Budget"]:
            if fb_cat in cars["price_category"].values:
                warnings.append(
                    f"Budget Anda (Rp {harga_max/1e6:.0f} Jt) berada di batas bawah Kategori {price_cat}. "
                    f"Menampilkan alternatif Kategori {fb_cat} yang sesuai."
                )
                break

    # Filter 3: range cukup untuk komuter
    cars_ok = cars[cars["range_min_km"] >= min_range]
    
    if len(cars_ok) == 0 and len(cars) > 0:
        warnings.append(f"Tidak ada mobil yang sesuai dengan range \u2265 {min_range:.0f} km. Menampilkan semua pilihan budget yang aman.")
        cars_final = cars
    else:
        cars_final = cars_ok

    # Sort custom: Urutan Kategori (Premium -> Menengah -> Budget), lalu range_avg_km desc
    cat_order = {"Premium": 0, "Menengah": 1, "Budget": 2}
    cars_final = cars_final.copy()
    cars_final["cat_sort"] = cars_final["price_category"].map(cat_order)
    cars_final = cars_final.sort_values(["cat_sort", "range_avg_km"], ascending=[True, False])
    cars_final = cars_final.drop(columns=["cat_sort"])

    if spklu_km > 20:
        warnings.append(f"SPKLU terdekat {spklu_km:.0f} km \u2014 pertimbangkan home charging.")
    if home_chg == 0:
        warnings.append("Tidak ada home charging \u2014 ketergantungan pada SPKLU publik.")
    if city == "Rural":
        warnings.append("Wilayah Rural \u2014 infrastruktur charging masih terbatas.")

    return {
        "status"           : "conditional" if warnings else "recommended",
        "price_category"   : price_cat,
        "budget_estimate"  : harga_max,
        "recommended_cars" : cars_final[[
            "brand","model","vehicle_name","price_category",
            "price_min_idr","price_max_idr","price_avg_idr",
            "range_min_km","range_max_km","battery_kwh","seat_capacity","charging_time",
        ]].to_dict("records"),
        "warnings"         : warnings,
        "messages"         : [
            f"Kategori harga utama: **{price_cat}** ({PRICE_CATEGORY_LABEL[price_cat]})",
            f"Harga maks aman (DSR {tenor_tahun}thn): **Rp {harga_max/1e6:.0f} Jt**",
            f"Alternatif Kategori di bawahnya juga ditampilkan jika masuk budget.",
            f"Range minimum dibutuhkan: **{min_range:.0f} km** (jarak harian {daily_km:.0f} km \u00d7 1,5)",
        ],

    }

# ══════════════════════════════════════════════════════════════════
#  HALAMAN 1 — Form & Rekomendasi
# ══════════════════════════════════════════════════════════════════
if st.session_state["halaman"] == "form":
    st.markdown('<p class="sub-header">Isi profil Anda. AI kami akan menilai kesiapan adopsi dan merekomendasikan kendaraan listrik yang tepat.</p>', unsafe_allow_html=True)

    col_form, col_gap, col_info = st.columns([1.8, 0.1, 1])

    with col_form:
        st.markdown("**Profil Pengguna**")

        with st.form("form_profil"):
            c1, c2 = st.columns(2)
            with c1:
                age          = st.number_input("Usia (tahun)", min_value=17, max_value=80, value=30, step=1)
                city_type    = st.selectbox("Tipe kota / wilayah", ["Urban", "Suburban", "Rural"])
                vehicle_type = st.selectbox("Kendaraan saat ini", ["Sedan", "SUV", "Hatchback", "Truck"])
                vehicle_age  = st.number_input("Usia kendaraan (tahun)", min_value=0, max_value=30, value=4, step=1)
                home_chg     = st.radio("Ada charger di rumah?", [1, 0], format_func=lambda x: "Ya" if x == 1 else "Tidak", horizontal=True)
                prev_ev      = st.radio("Pernah pakai / mencoba EV?", [1, 0], format_func=lambda x: "Ya" if x == 1 else "Tidak", horizontal=True)
            with c2:
                daily_km     = st.number_input("Jarak berkendara harian (km)", min_value=1.0, max_value=500.0, value=30.0, step=1.0)
                fuel_expense = st.number_input("Pengeluaran BBM / bulan (Rp)", min_value=0, value=1_500_000, step=100_000)
                spklu_access = st.slider("Akses SPKLU (1 = sangat sulit, 10 = sangat mudah)", 1, 10, 6)
                spklu_km     = st.number_input("Jarak ke SPKLU terdekat (km)", min_value=0.0, value=5.0, step=0.5)
                income       = st.number_input("Pendapatan tahunan (Rp)", min_value=0, value=600_000_000, step=10_000_000)
                budget_dp    = st.number_input("Budget DP / Tabungan (Rp)", min_value=0, value=100_000_000, step=5_000_000)

            submitted = st.form_submit_button("⚡ Analisis Profil Saya", type="primary", use_container_width=True)

        if submitted:
            profil = {
                "age"                           : age,
                "city_type"                     : city_type,
                "daily_commute_km"              : daily_km,
                "current_vehicle_type"          : vehicle_type,
                "vehicle_age_years"             : vehicle_age,
                "fuel_expense_per_month"        : fuel_expense,
                "charging_station_accessibility": spklu_access,
                "nearest_charging_station_km"   : spklu_km,
                "home_charging_available"       : home_chg,
                "previous_ev_experience"        : prev_ev,
                "annual_income_idr"             : income,
                "budget_dp"                     : budget_dp,
            }
            label, prob = encode_and_predict(profil)
            rekomen     = get_recommendations(profil, label)

            st.session_state["profil_user"]    = profil
            st.session_state["hasil_prediksi"] = {"label": label, "prob": prob}
            st.session_state["rekomendasi"]    = rekomen

    with col_info:
        st.markdown("**Faktor yang dianalisis AI:**")
        for f in [
            "Usia", "Tipe kota / wilayah", "Jarak komuter harian",
            "Jenis kendaraan saat ini", "Usia kendaraan",
            "Pengeluaran BBM / bulan", "Akses SPKLU (skor 1–10)",
            "Jarak ke SPKLU terdekat", "Home charging tersedia",
            "Pengalaman EV sebelumnya", "Pendapatan tahunan",
        ]:
            st.markdown(f"· {f}")

        st.markdown("")
        st.info("💡 Data Anda hanya digunakan untuk kalkulasi di sesi ini dan tidak disimpan.")

    # ── HASIL PREDIKSI ─────────────────────────────────────────────
    if st.session_state.get("hasil_prediksi"):
        st.markdown("---")
        hp     = st.session_state["hasil_prediksi"]
        profil = st.session_state["profil_user"]

        st.markdown("**Hasil Analisis AI**")

        # ── Tenor selector reaktif (di luar form, langsung update) ──
        if hp["label"] == 1:
            st.markdown("")
            col_tenor, col_bunga, _ = st.columns([1, 1.2, 2])
            with col_tenor:
                tenor_sel = st.selectbox(
                    "🗓️ Tenor cicilan",
                    options=[1, 2, 3, 4, 5],
                    index=4,
                    format_func=lambda x: f"{x} tahun ({x*12} bulan)",
                    key="tenor_rekomen",
                )
            with col_bunga:
                pakai_bunga = st.toggle("Pakai bunga anuitas 7%", value=False, key="bunga_rekomen")

            # Rekalkulasi rekomendasi berdasarkan tenor yang dipilih
            rk = get_recommendations(profil, hp["label"], tenor_sel)
        else:
            tenor_sel  = 5
            pakai_bunga = False
            rk = st.session_state["rekomendasi"]

        c_res1, c_res2, c_res3 = st.columns(3)

        if hp["label"] == 1:
            c_res1.metric("Status Adopsi", "✅ Siap Adopsi")
            c_res2.metric("Probabilitas Kesiapan", f"{hp['prob']*100:.1f}%")
            c_res3.metric("Kategori EV yang Sesuai",
                          f"Kategori {rk['price_category']} — "
                          f"Rp {rk['budget_estimate']/1e6:.0f} Jt" if rk['budget_estimate'] else "—")
            for msg in rk.get("messages", []):
                st.markdown(f"  {msg}")
        else:
            c_res1.metric("Status Adopsi", "⏳ Belum Siap")
            c_res2.metric("Probabilitas Kesiapan", f"{hp['prob']*100:.1f}%")
            c_res3.metric("Kategori EV", "—")
            st.warning("Berdasarkan profil Anda, saat ini belum optimal untuk beralih ke EV.")
            for msg in rk.get("messages", []):
                st.markdown(f"  · {msg}")

        if rk.get("warnings"):
            for w in rk["warnings"]:
                st.warning(f"⚠️ {w}")

        # ── REKOMENDASI KENDARAAN ───────────────────────────────────
        if rk.get("recommended_cars"):
            st.markdown("---")
            st.markdown("**Rekomendasi Kendaraan Listrik**")
            st.caption(
                f"Berdasarkan budget estimasi Rp {rk['budget_estimate']/1e6:.0f} Jt "
                f"(DSR tenor {tenor_sel} tahun) "
                f"dan kebutuhan range ≥ {profil['daily_commute_km']*1.5:.0f} km/hari."
            )

            cars = rk["recommended_cars"]
            cols_per_row = 3
            income_idr   = profil["annual_income_idr"]
            budget_dp    = profil.get("budget_dp", 0)
            monthly_inc  = income_idr / 12

            for i in range(0, len(cars), cols_per_row):
                row_cars = cars[i : i + cols_per_row]
                cols = st.columns(cols_per_row)
                for j, mobil in enumerate(row_cars):
                    cat = mobil["price_category"]

                    # Hitung preview cicilan untuk tenor & bunga yang dipilih
                    sim = simulasi_cicilan(mobil["price_avg_idr"], tenor_sel, pakai_bunga)
                    lay = cek_kelayakan_cicilan(monthly_inc, sim["cicilan_bulanan"])
                    dp_sim = simulasi_dp(budget_dp, mobil["price_avg_idr"])
                    status_icon = "✅" if lay["status_cicilan"] == "Mampu" and dp_sim["status_dp"] == "Mampu" else "⚠️"
                    dsr_pct     = lay["dsr"] * 100

                    with cols[j]:
                        st.markdown(f"""
                        <div class="car-card">
                            <p class="car-name">{mobil['vehicle_name']}</p>
                            <span class="{BADGE_MAP[cat]}">{LABEL_MAP[cat]}</span>
                            <hr>
                            <p class="car-spec">💰 Rp {mobil['price_min_idr']/1e6:.0f} – {mobil['price_max_idr']/1e6:.0f} Juta</p>
                            <p class="car-spec">🔋 Range: {mobil['range_min_km']:.0f} – {mobil['range_max_km']:.0f} km</p>
                            <p class="car-spec">⚡ Baterai: {mobil['battery_kwh']:.1f} kWh</p>
                            <p class="car-spec">🪑 Kursi: {int(mobil['seat_capacity'])} penumpang</p>
                            <p class="car-spec">🔌 Charging: {mobil['charging_time']}</p>
                            <hr>
                            <p class="car-spec"><strong>💳 Cicilan {tenor_sel} thn: Rp {sim['cicilan_bulanan']/1e6:.2f} Jt/bln</strong></p>
                            <p class="car-spec">{status_icon} DSR: {dsr_pct:.1f}% &nbsp;|&nbsp; DP: Rp {sim['dp_minimal']/1e6:.0f} Jt</p>
                        </div>
                        """, unsafe_allow_html=True)
                        if st.button("Simulasi Kredit", key=f"car_{i+j}", use_container_width=True):
                            st.session_state["mobil_dipilih"] = mobil
                            st.session_state["halaman"]       = "simulasi"
                            st.rerun()


# ══════════════════════════════════════════════════════════════════
#  HALAMAN 2 — Simulasi Kredit
# ══════════════════════════════════════════════════════════════════
elif st.session_state["halaman"] == "simulasi":
    from credit_simulation import simulasi_finansial_idr, semua_tenor, PILIHAN_TENOR

    mobil  = st.session_state.get("mobil_dipilih", {})
    profil = st.session_state.get("profil_user", {})

    if st.button("← Kembali ke Rekomendasi"):
        st.session_state["halaman"] = "form"
        st.session_state["mobil_dipilih"] = None
        st.rerun()

    st.markdown(f'<p class="main-header">{mobil.get("vehicle_name", "Kendaraan")}</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Simulasi kredit kendaraan berdasarkan profil finansial Anda.</p>', unsafe_allow_html=True)
    st.markdown("---")

    col_spek, col_gap, col_sim = st.columns([1, 0.1, 1.8])

    with col_spek:
        st.markdown("**Spesifikasi Kendaraan**")
        cat = mobil.get("price_category", "Menengah")
        st.markdown(f'<span class="{BADGE_MAP[cat]}">{LABEL_MAP[cat]}</span>', unsafe_allow_html=True)
        st.markdown("")
        st.metric("Harga Rata-rata",    f"Rp {mobil.get('price_avg_idr', 0)/1e6:.0f} Juta")
        st.metric("Range Baterai",      f"{mobil.get('range_min_km', 0):.0f} – {mobil.get('range_max_km', 0):.0f} km")
        st.metric("Kapasitas Baterai",  f"{mobil.get('battery_kwh', 0):.1f} kWh")
        st.metric("Jumlah Kursi",       f"{int(mobil.get('seat_capacity', 0))} penumpang")
        st.metric("Waktu Charging",     mobil.get("charging_time", "—"))

    with col_sim:
        st.markdown("**Kalkulator Kredit**")

        income     = profil.get("annual_income_idr", 0)
        budget_dp  = profil.get("budget_dp", 0)
        harga      = mobil.get("price_avg_idr", 0)
        monthly_in = income / 12

        c_in1, c_in2 = st.columns(2)
        with c_in1:
            tenor_pilih  = st.selectbox("Tenor kredit", [1, 2, 3, 4, 5], index=4, 
                                        format_func=lambda x: f"{x} tahun ({PILIHAN_TENOR[x]} bulan)")
            gunakan_bung = st.toggle("Pakai bunga anuitas 7% p.a.", value=False)
        with c_in2:
            harga_custom = st.number_input("Sesuaikan harga (Rp)", value=int(harga), step=5_000_000)

        # Hitung DP minimum (20%) berdasarkan harga yang dipilih
        dp_minimal_val = int(harga_custom * 0.20)

        st.markdown("---")

        # Card info DP — merah jika tidak cukup, hijau jika cukup
        dp_cukup = budget_dp >= dp_minimal_val
        card_bg      = "#F0FDF9" if dp_cukup else "#FFF1F2"
        card_border  = "#99F6E4" if dp_cukup else "#FECDD3"
        label_color  = "#0F766E" if dp_cukup else "#BE123C"
        budget_color = "#0D9488" if dp_cukup else "#E11D48"
        status_text  = "✅ Cukup" if dp_cukup else "❌ Tidak Cukup"
        st.markdown(f"""
        <div style="background:{card_bg}; border:1.5px solid {card_border}; border-radius:10px;
                    padding:0.85rem 1.25rem; margin-bottom:0.6rem;">
            <p style="font-size:0.75rem; color:{label_color}; font-weight:700; margin:0 0 0.3rem 0;
                      text-transform:uppercase; letter-spacing:0.06em;">Down Payment (DP) — {status_text}</p>
            <p style="font-size:0.95rem; color:#334155; margin:0;">
                Budget DP Anda: <strong style="color:{budget_color}; font-size:1.05rem;">Rp {budget_dp/1e6:.1f} Jt</strong>
                &nbsp;&nbsp;|&nbsp;&nbsp;
                DP Minimum (20%): <strong style="color:#64748B;">Rp {dp_minimal_val/1e6:.1f} Jt</strong>
            </p>
        </div>
        """, unsafe_allow_html=True)

        col_dp_toggle, col_dp_info = st.columns([2, 1])
        with col_dp_toggle:
            pakai_budget_dp = st.toggle(
                "Sesuaikan DP dengan budget saya",
                value=(budget_dp > dp_minimal_val),
                help=f"Budget DP dari profil Anda: Rp {budget_dp/1e6:.1f} Jt | DP minimum (20%): Rp {dp_minimal_val/1e6:.1f} Jt",
            )
        dp_input = budget_dp if pakai_budget_dp else dp_minimal_val
        dp_input = max(dp_input, dp_minimal_val)  # pastikan tidak < 20%

        with col_dp_info:
            if pakai_budget_dp and budget_dp > dp_minimal_val:
                ekstra = budget_dp - dp_minimal_val
                st.metric("DP Digunakan", f"Rp {dp_input/1e6:.1f} Jt",
                          delta=f"+Rp {ekstra/1e6:.1f} Jt dari min", delta_color="normal")
            else:
                st.metric("DP Digunakan", f"Rp {dp_minimal_val/1e6:.1f} Jt",
                          delta="Minimum 20%", delta_color="off")

        hasil = simulasi_finansial_idr(
            annual_income_idr = income,
            budget_dp         = dp_input,
            harga_mobil       = harga_custom,
            nama_kendaraan    = mobil.get("vehicle_name", ""),
            tenor_tahun       = tenor_pilih,
            gunakan_bunga     = gunakan_bung,
        )

        st.markdown("---")
        st.markdown("**Ringkasan Simulasi**")

        c_m1, c_m2, c_m3 = st.columns(3)
        c_m1.metric(
            "Down Payment",
            f"Rp {hasil['dp_digunakan']/1e6:.1f} Jt",
            delta=f"Budget DP Anda: Rp {budget_dp/1e6:.1f} Jt",
            delta_color="normal" if dp_cukup else "inverse",
        )
        c_m2.metric("Cicilan / Bulan",       f"Rp {hasil['cicilan_bulanan']/1e6:.2f} Jt",
                    delta=f"Batas DSR 30%: Rp {hasil['batas_cicilan']/1e6:.2f} Jt",
                    delta_color="normal" if hasil["status_cicilan"] == "Mampu" else "inverse")
        c_m3.metric("Debt Service Ratio",    f"{hasil['dsr']*100:.1f}%",
                    delta="Aman" if hasil["dsr"] <= 0.30 else "Melebihi batas",
                    delta_color="normal" if hasil["dsr"] <= 0.30 else "inverse")

        # Status DP — pakai dp_cukup (budget asli vs minimum), bukan hasil["status_dp"]
        # karena dp_input sudah di-clamp ke minimum, hasil["status_dp"] selalu "Mampu"
        if not dp_cukup:
            st.error(f"❌ **DP:** Budget DP Anda (Rp {budget_dp/1e6:.1f} Jt) tidak cukup untuk DP minimum mobil ini (Rp {dp_minimal_val/1e6:.1f} Jt). Simulasi cicilan menggunakan DP minimum.")
        elif hasil["dp_digunakan"] > hasil["dp_minimal"]:
            st.success(
                f"✅ **DP:** Anda membayar DP Rp {hasil['dp_digunakan']/1e6:.1f} Jt "
                f"(lebih Rp {(hasil['dp_digunakan']-hasil['dp_minimal'])/1e6:.1f} Jt dari minimum). "
                f"Pokok pinjaman berkurang menjadi Rp {hasil['pokok_pinjaman']/1e6:.1f} Jt."
            )
        else:
            st.success(f"✅ **DP:** Budget DP Anda (Rp {budget_dp/1e6:.1f} Jt) mencukupi DP minimum mobil ini (Rp {hasil['dp_minimal']/1e6:.1f} Jt).")

        # Status cicilan
        if hasil["status_cicilan"] == "Mampu":
            st.success(f"✅ **Cicilan:** Rp {hasil['cicilan_bulanan']/1e6:.2f} Jt/bulan masih dalam batas aman DSR 30% (Rp {hasil['batas_cicilan']/1e6:.2f} Jt).")
        else:
            st.error(f"❌ **Cicilan:** Rp {hasil['cicilan_bulanan']/1e6:.2f} Jt/bulan melebihi batas DSR 30% (Rp {hasil['batas_cicilan']/1e6:.2f} Jt). Pertimbangkan tenor lebih panjang.")

        # Tabel semua tenor
        st.markdown("---")
        st.markdown("**Perbandingan Semua Tenor**")
        st.caption(f"Berdasarkan DP yang dipilih: Rp {dp_input/1e6:.1f} Jt (minimum 20% = Rp {dp_minimal_val/1e6:.1f} Jt)")
        tenor_data = semua_tenor(income, harga_custom, gunakan_bunga=gunakan_bung, budget_dp=dp_input)
        df_tenor = pd.DataFrame([{
            "Tenor"           : f"{r['tenor_tahun']} tahun ({r['tenor_bulan']} bln)",
            "DP Digunakan"    : f"Rp {r['dp_digunakan']/1e6:.1f} Jt",
            "Pokok Pinjaman"  : f"Rp {r['pokok_pinjaman']/1e6:.1f} Jt",
            "Cicilan/Bulan"   : f"Rp {r['cicilan_bulanan']/1e6:.2f} Jt",
            "DSR"             : f"{r['dsr']*100:.1f}%",
            "Status"          : "✅ Aman" if r["status_cicilan"] == "Mampu" else "❌ Melebihi",
        } for r in tenor_data])
        st.dataframe(df_tenor, use_container_width=True, hide_index=True)

        st.caption(f"*{hasil['metode']} — Estimasi simulasi, bukan penawaran kredit resmi.*")

# ══════════════════════════════════════════════════════════════════
#  HALAMAN 3 — Dashboard (EDA + Performa Model)
# ══════════════════════════════════════════════════════════════════
elif st.session_state["halaman"] == "dashboard":

    if st.button("← Kembali ke Rekomendasi"):
        st.session_state["halaman"] = "form"
        st.rerun()

    st.markdown('<p class="main-header">Dashboard</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Exploratory Data Analysis & Performa Model AI</p>', unsafe_allow_html=True)
    st.markdown("---")

    # ── Tab utama ─────────────────────────────────────────────────
    tab_eda, tab_model = st.tabs(["📈 EDA — Analisis Data", "🤖 Performa Model AI"])

    # ══════════════════════════════════════════════════════════════
    #  TAB EDA
    # ══════════════════════════════════════════════════════════════
    with tab_eda:
        # Inject CSS card style
        st.markdown(EDA_CARD_CSS, unsafe_allow_html=True)

        df_raw, df_features, df_catalog = load_eda_data()
        df_raw = prepare_raw_data(df_raw)
        df_feat = prepare_features_data(df_features)

        # ──────────────────────────────────────────────────────────
        #  BAGIAN 1 — Bivariat: Faktor vs Leads (2x3 grid)
        # ──────────────────────────────────────────────────────────
        st.markdown(
            '<p class="eda-section-title">Analisis Bivariat — Faktor vs Kesiapan Adopsi</p>'
            '<p class="eda-section-subtitle">Perbandingan rata-rata tiap faktor antara kelompok '
            'Siap Adopsi vs Belum Siap (48.245 responden)</p>',
            unsafe_allow_html=True,
        )

        bivariat_items = [
            ("age",                             "Usia vs Leads",              "Rata-rata usia responden per kelompok"),
            ("annual_income",                   "Pendapatan Tahunan vs Leads","Rata-rata pendapatan (USD) per kelompok"),
            ("charging_station_accessibility",  "Akses SPKLU vs Leads",       "Skor akses stasiun pengisian (1-10)"),
            ("environmental_awareness_score",   "Kesadaran Lingkungan vs Leads","Skor kesadaran lingkungan (1-10)"),
            ("range_anxiety_score",             "Range Anxiety vs Leads",     "Skor kecemasan jarak tempuh (1-10)"),
            ("ev_knowledge_score",              "Pengetahuan EV vs Leads",    "Skor pengetahuan tentang EV (1-10)"),
        ]

        # Baris 1 (3 card)
        cols_b1 = st.columns(3)
        for i, (col_name, title, subtitle) in enumerate(bivariat_items[:3]):
            with cols_b1[i]:
                st.markdown(
                    f'<div class="eda-card">'
                    f'<p class="eda-card-title">{title}</p>'
                    f'<p class="eda-card-subtitle">{subtitle}</p>',
                    unsafe_allow_html=True,
                )
                fig = plot_factor_vs_leads(df_raw, col_name, title, subtitle, CARD_COLORS[i])
                st.plotly_chart(fig, use_container_width=True, key=f"biv_{i}")
                st.markdown('</div>', unsafe_allow_html=True)

        # Baris 2 (3 card)
        cols_b2 = st.columns(3)
        for i, (col_name, title, subtitle) in enumerate(bivariat_items[3:]):
            with cols_b2[i]:
                st.markdown(
                    f'<div class="eda-card">'
                    f'<p class="eda-card-title">{title}</p>'
                    f'<p class="eda-card-subtitle">{subtitle}</p>',
                    unsafe_allow_html=True,
                )
                fig = plot_factor_vs_leads(df_raw, col_name, title, subtitle, CARD_COLORS[i + 3])
                st.plotly_chart(fig, use_container_width=True, key=f"biv_{i+3}")
                st.markdown('</div>', unsafe_allow_html=True)

        # ──────────────────────────────────────────────────────────
        #  BAGIAN 2 — Demografi vs Leads (1x2 grid)
        # ──────────────────────────────────────────────────────────
        st.markdown(
            '<p class="eda-section-title">Leads berdasarkan Demografi</p>'
            '<p class="eda-section-subtitle">Jumlah responden Siap Adopsi vs Belum Siap, '
            'dikelompokkan per kategori demografi</p>',
            unsafe_allow_html=True,
        )

        demo_items = [
            ("education_level", "Pendidikan vs Leads"),
            ("city_type",       "Tipe Kota vs Leads"),
        ]

        cols_d = st.columns(2)
        for i, (col_name, title) in enumerate(demo_items):
            with cols_d[i]:
                st.markdown(
                    f'<div class="eda-card">'
                    f'<p class="eda-card-title">{title}</p>'
                    f'<p class="eda-card-subtitle">Jumlah per kelompok adopsi</p>',
                    unsafe_allow_html=True,
                )
                fig = plot_demografi_vs_leads(df_raw, col_name, title)
                st.plotly_chart(fig, use_container_width=True, key=f"demo_{i}")
                st.markdown('</div>', unsafe_allow_html=True)

        # ──────────────────────────────────────────────────────────
        #  BAGIAN 3 — Multivariat: Faktor x Education x Leads (2x3)
        # ──────────────────────────────────────────────────────────
        st.markdown(
            '<p class="eda-section-title">Analisis Multivariat — Faktor x Pendidikan x Leads</p>'
            '<p class="eda-section-subtitle">Rata-rata tiap faktor dipecah per tingkat pendidikan, '
            'dibandingkan antar kelompok adopsi</p>',
            unsafe_allow_html=True,
        )

        multi_items = [
            ("age",                             "Usia x Pendidikan"),
            ("annual_income",                   "Pendapatan x Pendidikan"),
            ("charging_station_accessibility",  "Akses SPKLU x Pendidikan"),
            ("environmental_awareness_score",   "Kesadaran Lingkungan x Pendidikan"),
            ("range_anxiety_score",             "Range Anxiety x Pendidikan"),
            ("ev_knowledge_score",              "Pengetahuan EV x Pendidikan"),
        ]

        multi_color_pairs = [
            ["#667eea", "#e2e8f0"],
            ["#f5576c", "#fecdd3"],
            ["#4facfe", "#bae6fd"],
            ["#43e97b", "#bbf7d0"],
            ["#fa709a", "#fecdd3"],
            ["#a18cd1", "#e9d5ff"],
        ]

        # Baris 1 (3 card)
        cols_m1 = st.columns(3)
        for i, (col_name, title) in enumerate(multi_items[:3]):
            with cols_m1[i]:
                st.markdown(
                    f'<div class="eda-card">'
                    f'<p class="eda-card-title">{title}</p>'
                    f'<p class="eda-card-subtitle">Rata-rata per education level</p>',
                    unsafe_allow_html=True,
                )
                fig = plot_multivariat(df_raw, col_name, title, multi_color_pairs[i])
                st.plotly_chart(fig, use_container_width=True, key=f"multi_{i}")
                st.markdown('</div>', unsafe_allow_html=True)

        # Baris 2 (3 card)
        cols_m2 = st.columns(3)
        for i, (col_name, title) in enumerate(multi_items[3:]):
            with cols_m2[i]:
                st.markdown(
                    f'<div class="eda-card">'
                    f'<p class="eda-card-title">{title}</p>'
                    f'<p class="eda-card-subtitle">Rata-rata per education level</p>',
                    unsafe_allow_html=True,
                )
                fig = plot_multivariat(df_raw, col_name, title, multi_color_pairs[i + 3])
                st.plotly_chart(fig, use_container_width=True, key=f"multi_{i+3}")
                st.markdown('</div>', unsafe_allow_html=True)

        # ──────────────────────────────────────────────────────────
        #  BAGIAN 4 — Simulasi Top Recommendation (3 chart)
        # ──────────────────────────────────────────────────────────
        st.markdown(
            '<p class="eda-section-title">Simulasi Rekomendasi — Mobil Terpopuler</p>'
            '<p class="eda-section-subtitle">Top 5 mobil yang paling sering direkomendasikan '
            'untuk pengguna Siap Adopsi, berdasarkan logika recommendation engine</p>',
            unsafe_allow_html=True,
        )

        df_sim = simulate_top_recommendations(df_feat, df_catalog)

        cat_labels = {"Budget": "Budget", "Menengah": "Menengah", "Premium": "Premium"}
        cols_rec = st.columns(3)
        for idx, cat in enumerate(["Budget", "Menengah", "Premium"]):
            with cols_rec[idx]:
                st.markdown(
                    f'<div class="eda-card">'
                    f'<p class="eda-card-title">Mobil Terpopuler — Kategori {cat}</p>'
                    f'<p class="eda-card-subtitle">Segmen {cat_labels[cat]}</p>',
                    unsafe_allow_html=True,
                )
                fig = plot_top_recommended_cars(df_sim, cat)
                st.plotly_chart(fig, use_container_width=True, key=f"rec_{cat}")
                st.markdown('</div>', unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════
    #  TAB PERFORMA MODEL AI (konten asli, tidak diubah)
    # ══════════════════════════════════════════════════════════════
    with tab_model:
        # Load training summary
        summary = pickle.load(open("models/training_summary.pkl", "rb"))

        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Algoritma",          "XGBoost")
        col2.metric("CV Method",          "5-Fold Stratified")
        col3.metric("Tuning",             "Optuna + GridSearch")
        col4.metric("ROC-AUC (Test)",     f"{summary.get('best_roc_auc', 0):.4f}")
        col5.metric("Accuracy (Test)",    f"{summary.get('best_test_acc', 0)*100:.1f}%")

        st.markdown("---")

        # Grafik model
        tab_eval, tab_feat, tab_optuna = st.tabs(["📊 Evaluasi Model", "🎯 Feature Importance", "🔬 Optuna Analysis"])

        with tab_eval:
            if os.path.exists("reports/binary_model_evaluation.png"):
                st.image("reports/binary_model_evaluation.png", use_container_width=True)
            else:
                st.info("Grafik evaluasi belum tersedia. Jalankan model_training.ipynb terlebih dahulu.")

        with tab_feat:
            if os.path.exists("reports/feature_importance_binary.png"):
                st.image("reports/feature_importance_binary.png", use_container_width=True)
            else:
                st.info("Grafik feature importance belum tersedia.")

        with tab_optuna:
            if os.path.exists("reports/optuna_binary_analysis.png"):
                st.image("reports/optuna_binary_analysis.png", use_container_width=True)
            if os.path.exists("reports/binary_smote_comparison.png"):
                st.markdown("**Perbandingan Strategi SMOTE vs Non-SMOTE**")
                st.image("reports/binary_smote_comparison.png", use_container_width=True)

        st.markdown("---")
        st.markdown("**Detail Model Terpilih**")
        c_d1, c_d2 = st.columns(2)
        with c_d1:
            st.markdown(f"- **Model Terpilih:** {summary.get('best_model_name', '—')}")
            st.markdown(f"- **Tipe Klasifikasi:** {summary.get('model_type', 'binary').title()}")
            st.markdown("- **Label:** 0 = Belum Siap | 1 = Siap Adopsi")
            st.markdown(f"- **SMOTE Digunakan:** {'Ya' if summary.get('smote_used') else 'Tidak'}")
        with c_d2:
            st.markdown(f"- **CV ROC-AUC:** {summary.get('best_cv_auc', 0):.4f}")
            st.markdown(f"- **Test ROC-AUC:** {summary.get('best_roc_auc', 0):.4f}")
            st.markdown(f"- **Test Accuracy:** {summary.get('best_test_acc', 0)*100:.2f}%")
            st.markdown(f"- **F1-Score:** {summary.get('best_f1', 0):.4f}")
