"""
recommendation_engine.py
Menghubungkan output model XGBoost dengan catalog EV Indonesia.
Diekstrak dan disempurnakan dari catalog_preprocessing.ipynb.
"""

import pickle
import numpy as np
import pandas as pd

# ── Konstanta mapping ─────────────────────────────────────────────
CITY_TYPE_MAP         = {"Rural": 0, "Suburban": 1, "Urban": 2}
VEHICLE_TYPE_MAP      = {"Hatchback": 0, "SUV": 1, "Sedan": 2, "Truck": 3}
PRICE_CATEGORY_LABEL  = {"Budget": "Budget (< Rp 350 Jt)", "Menengah": "Menengah (Rp 350–550 Jt)", "Premium": "Premium (> Rp 550 Jt)"}

# Parameter simulasi finansial (sinkron dengan credit_simulation.py)
_DSR_MAX      = 0.30   # Batas Debt Service Ratio: maks 30% income bulanan
_DP_PERSEN    = 0.20   # DP kendaraan = 20% dari harga

# ── Load artefak model ────────────────────────────────────────────
def load_model_artifacts(base_dir: str = "."):
    """Load model XGBoost, label encoders, feature names, dan catalog EV dari folder terstruktur."""
    import os
    
    models_dir = os.path.join(base_dir, "models")
    data_dir   = os.path.join(base_dir, "data")
    
    # Deteksi path baru, fallback ke path lama jika folder models/data tidak ada
    p_model    = os.path.join(models_dir, "xgboost_ev_model.pkl") if os.path.exists(models_dir) else os.path.join(base_dir, "xgboost_ev_model.pkl")
    p_encoders = os.path.join(models_dir, "label_encoders.pkl")   if os.path.exists(models_dir) else os.path.join(base_dir, "label_encoders.pkl")
    p_features = os.path.join(models_dir, "feature_names.pkl")    if os.path.exists(models_dir) else os.path.join(base_dir, "feature_names.pkl")
    p_catalog  = os.path.join(data_dir,   "catalog_ev.csv")       if os.path.exists(data_dir)   else os.path.join(base_dir, "catalog_ev.csv")

    model    = pickle.load(open(p_model, "rb"))
    encoders = pickle.load(open(p_encoders, "rb"))
    features = pickle.load(open(p_features, "rb"))
    catalog  = pd.read_csv(p_catalog)
    return model, encoders, features, catalog


# ── Encode input user menjadi vektor fitur ────────────────────────
def encode_input(
    age: int,
    city_type: str,
    daily_commute_km: float,
    current_vehicle_type: str,
    vehicle_age_years: int,
    fuel_expense_per_month: float,
    charging_station_accessibility: int,
    nearest_charging_station_km: float,
    home_charging_available: int,
    previous_ev_experience: int,
    annual_income_idr: float,
    feature_names: list,
) -> pd.DataFrame:
    """
    Mengubah input form Streamlit menjadi DataFrame satu baris
    yang siap diproses model XGBoost.

    city_type            : 'Rural' / 'Suburban' / 'Urban'
    current_vehicle_type : 'Hatchback' / 'SUV' / 'Sedan' / 'Truck'
    """
    city_enc    = CITY_TYPE_MAP.get(city_type, 1)
    vehicle_enc = VEHICLE_TYPE_MAP.get(current_vehicle_type, 2)

    row = {
        "age"                           : age,
        "city_type"                     : city_enc,
        "daily_commute_km"              : daily_commute_km,
        "current_vehicle_type"          : vehicle_enc,
        "vehicle_age_years"             : vehicle_age_years,
        "fuel_expense_per_month"        : fuel_expense_per_month,
        "charging_station_accessibility": charging_station_accessibility,
        "nearest_charging_station_km"   : nearest_charging_station_km,
        "home_charging_available"       : home_charging_available,
        "previous_ev_experience"        : previous_ev_experience,
        "annual_income_idr"             : annual_income_idr,
    }
    return pd.DataFrame([row])[feature_names]


# ── Prediksi model ────────────────────────────────────────────────
def predict_adoption(input_df: pd.DataFrame, model) -> tuple[int, float]:
    """
    Menjalankan prediksi XGBoost.

    Returns
    -------
    (label, probabilitas_siap)
    label : 0 = Belum Siap, 1 = Siap Adopsi
    """
    label = int(model.predict(input_df)[0])
    prob  = float(model.predict_proba(input_df)[0][1])
    return label, prob


# ── Tentukan kategori harga ───────────────────────────────────────
def determine_price_category(
    annual_income_idr: float,
    city_type: str,
    tenor_tahun: int = 5,
) -> tuple[str, float]:
    """
    Tentukan kategori harga EV menggunakan pendekatan DSR (Debt Service Ratio).

    Logika:
      1. Hitung cicilan maksimal aman = 30% dari income BULANAN (DSR)
      2. Kalikan tenor (bulan) → total pokok yang bisa dicicil
      3. Bagi (1 - DP%) → harga kendaraan maksimal yang terjangkau
      4. Sesuaikan dengan tipe kota (Rural lebih konservatif)

    Contoh (income Rp 200 jt/tahun, Urban, tenor 5 tahun):
      - Monthly income     = Rp 16.666.667
      - Cicilan max (30%)  = Rp  5.000.000 / bulan
      - × 60 bulan         = Rp 300.000.000 (total pokok)
      - ÷ 80% (harga-DP)  = Rp 375.000.000 → Kategori Menengah

    Parameters
    ----------
    annual_income_idr : float  — Pendapatan tahunan (IDR)
    city_type         : str    — 'Rural' / 'Suburban' / 'Urban'
    tenor_tahun       : int    — Tenor kredit dalam tahun (default 5)

    Returns
    -------
    (kategori, harga_max_idr)
      kategori     : 'Budget' / 'Menengah' / 'Premium'
      harga_max    : harga kendaraan tertinggi yang masih aman dicicil
    """
    tenor_bulan    = tenor_tahun * 12
    monthly_income = annual_income_idr / 12

    # Cicilan maksimal aman berdasarkan DSR 30%
    cicilan_max = monthly_income * _DSR_MAX

    # Hitung balik ke harga kendaraan
    # cicilan_flat = (harga × (1 - DP%)) / tenor_bulan
    # → harga = cicilan × tenor / (1 - DP%)
    harga_max = (cicilan_max * tenor_bulan) / (1 - _DP_PERSEN)

    # Penyesuaian kota: Rural & Suburban lebih konservatif
    # karena biaya operasional EV (SPKLU publik) lebih tinggi
    if city_type == "Rural":
        harga_max *= 0.80
    elif city_type == "Suburban":
        harga_max *= 0.90
    # Urban: tidak ada pengurangan

    if harga_max < 350_000_000:
        return "Budget", harga_max
    elif harga_max <= 550_000_000:
        return "Menengah", harga_max
    else:
        return "Premium", harga_max


# ── Filter & rekomendasikan kendaraan ─────────────────────────────
def recommend_ev(
    leads_prediction: int,
    annual_income_idr: float,
    city_type: str,
    daily_km: float,
    home_charging: int = 1,
    nearest_spklu_km: float = 5.0,
    catalog_path: str = "data/catalog_ev.csv",
) -> dict:
    """
    Fungsi rekomendasi utama — menggabungkan output model ML dengan catalog EV.

    Parameters
    ----------
    leads_prediction  : 0 = Belum Siap, 1 = Siap Adopsi (output XGBoost)
    annual_income_idr : Pendapatan tahunan (IDR)
    city_type         : 'Rural' / 'Suburban' / 'Urban'
    daily_km          : Jarak komuter harian (km)
    home_charging     : 1 = ada charger di rumah, 0 = tidak
    nearest_spklu_km  : Jarak ke SPKLU terdekat (km)
    catalog_path      : Path ke catalog_ev.csv

    Returns
    -------
    dict
        status            : 'recommended' / 'conditional' / 'not_ready'
        price_category    : 'Budget' / 'Menengah' / 'Premium'
        budget_estimate   : float
        recommended_cars  : list[dict]
        warnings          : list[str]
        messages          : list[str]
    """
    catalog = pd.read_csv(catalog_path)

    result = {
        "status"           : None,
        "price_category"   : None,
        "budget_estimate"  : None,
        "recommended_cars" : [],
        "warnings"         : [],
        "messages"         : [],
    }

    # ── Cek peringatan infrastruktur ─────────────────────────────
    infra_warnings = []
    if nearest_spklu_km > 20:
        infra_warnings.append(f"SPKLU terdekat {nearest_spklu_km:.0f} km — cukup jauh, pertimbangkan home charging.")
    if home_charging == 0:
        infra_warnings.append("Tidak ada home charging — ketergantungan penuh pada SPKLU publik.")
    if city_type == "Rural":
        infra_warnings.append("Wilayah Rural — infrastruktur charging masih sangat terbatas.")

    # ── Belum Siap ────────────────────────────────────────────────
    if leads_prediction == 0:
        result["status"] = "not_ready"
        msgs = ["Berdasarkan profil Anda, saat ini belum optimal untuk beralih ke EV."]
        if annual_income_idr < 200_000_000:
            msgs.append("Pendapatan perlu ditingkatkan agar cicilan EV tidak membebani.")
        msgs.extend(infra_warnings)
        result["messages"] = msgs
        return result

    # ── Siap Adopsi ───────────────────────────────────────────────
    price_cat, harga_max = determine_price_category(annual_income_idr, city_type)
    result["price_category"]  = price_cat
    result["budget_estimate"] = harga_max

    # Tentukan kategori yang boleh ditampilkan (Premium boleh lihat Premium, Menengah, Budget; Menengah boleh lihat Menengah, Budget)
    allowed_cats = [price_cat]
    if price_cat == "Premium":
        allowed_cats = ["Premium", "Menengah", "Budget"]
    elif price_cat == "Menengah":
        allowed_cats = ["Menengah", "Budget"]

    # Filter 1: cocokkan kategori harga yang diizinkan
    cars = catalog[catalog["price_category"].isin(allowed_cats)].copy()
    # Filter 2: hanya mobil <= harga_max user (DSR-based)
    cars = cars[cars["price_avg_idr"] <= harga_max]

    # Fallback: jika tidak ada mobil sama sekali yang <= harga_max (budget sangat rendah)
    if len(cars) == 0:
        result["warnings"].append("Tidak ditemukan kendaraan yang sesuai dengan profil finansial saat ini.")
        result["recommended_cars"] = []
        result["status"] = "conditional" if infra_warnings else "recommended"
        return result

    # Check apakah ada mobil kategori utama user yang lolos filter
    has_primary = price_cat in cars["price_category"].values
    if not has_primary:
        # Jika kategori utama kosong, beri tahu user bahwa kami menampilkan alternatif kategori di bawahnya
        for fb_cat in ["Menengah", "Budget"]:
            if fb_cat in cars["price_category"].values:
                result["warnings"].append(
                    f"Budget Anda (Rp {harga_max/1e6:.0f} Jt) berada di batas bawah Kategori {price_cat}. "
                    f"Menampilkan alternatif Kategori {fb_cat} yang sesuai."
                )
                break

    # Filter 3: jarak tempuh cukup untuk komuter (range min >= daily_km * 1.5)
    min_range_needed = daily_km * 1.5
    cars_ok = cars[cars["range_min_km"] >= min_range_needed]

    if len(cars_ok) == 0:
        result["warnings"].append(
            f"Tidak ada mobil yang sesuai dengan range ≥ {min_range_needed:.0f} km. "
            "Menampilkan semua pilihan budget yang aman."
        )
        cars_final = cars
    else:
        cars_final = cars_ok

    # Sort custom: Urutan Kategori (Premium -> Menengah -> Budget), lalu range_avg_km desc
    cat_order = {"Premium": 0, "Menengah": 1, "Budget": 2}
    cars_final = cars_final.copy()
    cars_final["cat_sort"] = cars_final["price_category"].map(cat_order)
    cars_final = cars_final.sort_values(["cat_sort", "range_avg_km"], ascending=[True, False])
    cars_final = cars_final.drop(columns=["cat_sort"])

    result["status"]           = "conditional" if infra_warnings else "recommended"
    result["recommended_cars"] = cars_final[[
        "brand", "model", "vehicle_name", "price_category",
        "price_min_idr", "price_max_idr", "price_avg_idr",
        "range_min_km", "range_max_km",
        "battery_kwh", "seat_capacity", "charging_time",
    ]].to_dict("records")
    result["warnings"].extend(infra_warnings)
    result["messages"].append(
        f"Kategori harga yang sesuai: **{price_cat}** — {PRICE_CATEGORY_LABEL[price_cat]}"
    )
    result["messages"].append(
        f"Range minimum dibutuhkan: **{min_range_needed:.0f} km** "
        f"(jarak harian {daily_km:.0f} km × 1,5 faktor buffer)"
    )
    return result
