"""
eda_charts.py
Modul visualisasi EDA untuk Smart EV Recommender — Dashboard Streamlit.

Berisi:
  - Bagian 1: 6 chart bivariat (rata-rata faktor vs leads)
  - Bagian 2: 2 chart demografi (count grouped bar)
  - Bagian 3: 6 chart multivariat (faktor x education x leads)
  - Bagian 4: Simulasi top recommendation + 3 horizontal bar chart
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ══════════════════════════════════════════════════════════════════
#  KONSTANTA
# ══════════════════════════════════════════════════════════════════

_LEADS_LABEL = {1: "Siap Adopsi", 0: "Belum Siap"}
_CITY_DECODE = {0: "Rural", 1: "Suburban", 2: "Urban"}

# Palet warna gradient per card (6 pasang untuk Bagian 1 & 3)
CARD_COLORS = [
    ["#667eea", "#764ba2"],  # ungu-biru
    ["#f093fb", "#f5576c"],  # pink-merah
    ["#4facfe", "#00f2fe"],  # biru-cyan
    ["#43e97b", "#38f9d7"],  # hijau-mint
    ["#fa709a", "#fee140"],  # pink-kuning
    ["#a18cd1", "#fbc2eb"],  # lavender-pink
]

# Warna untuk grouped bar demografi
COLOR_SIAP  = "#22c55e"   # hijau
COLOR_BELUM = "#ef4444"   # merah

# Layout defaults untuk semua chart
_LAYOUT = dict(
    font=dict(family="Inter, sans-serif", size=12),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(t=10, b=30, l=40, r=10),
)


# ══════════════════════════════════════════════════════════════════
#  HELPER — Konversi leads biner (dataset mentah, teks)
# ══════════════════════════════════════════════════════════════════

@st.cache_data
def prepare_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Siapkan dataset mentah (global_ev_adoption_behavior_2026.csv).
    Leads teks (High/Medium/Low) -> biner (1=Siap Adopsi, 0=Belum Siap).
    """
    df = df.copy()
    df["leads_binary"] = df["leads"].apply(lambda x: 1 if x == "High" else 0)
    df["leads_label"]  = df["leads_binary"].map(_LEADS_LABEL)
    return df


@st.cache_data
def prepare_features_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Siapkan dataset fitur (ev_adoption_features.csv).
    Leads encoded (0=Low,1=Medium,2=High) -> biner.
    """
    df = df.copy()
    df["leads_binary"] = (df["leads"] == 2).astype(int)
    df["leads_label"]  = df["leads_binary"].map(_LEADS_LABEL)
    df["city_label"]   = df["city_type"].map(_CITY_DECODE)
    return df


# ══════════════════════════════════════════════════════════════════
#  BAGIAN 1 — Bivariat: Rata-rata Faktor vs Leads (6 card)
# ══════════════════════════════════════════════════════════════════

def plot_factor_vs_leads(
    df: pd.DataFrame,
    column: str,
    title: str,
    subtitle: str,
    color_pair: list[str] | None = None,
) -> go.Figure:
    """
    Bar chart: sumbu X = Siap Adopsi / Belum Siap,
    sumbu Y = rata-rata `column` per kelompok.
    Tiap bar punya warna gradient berbeda.
    """
    if color_pair is None:
        color_pair = ["#667eea", "#764ba2"]

    means = df.groupby("leads_binary")[column].mean().reindex([1, 0])
    labels = [_LEADS_LABEL[1], _LEADS_LABEL[0]]

    fig = go.Figure(go.Bar(
        x=labels,
        y=means.values,
        marker=dict(
            color=color_pair,
            line=dict(width=0),
        ),
        text=[f"{v:,.2f}" for v in means.values],
        textposition="outside",
        textfont=dict(size=11),
        hovertemplate="%{x}: %{y:,.2f}<extra></extra>",
        width=0.5,
    ))

    fig.update_layout(
        **_LAYOUT,
        showlegend=False,
        height=260,
        yaxis=dict(gridcolor="#f1f5f9", zeroline=False),
        xaxis=dict(showgrid=False),
    )
    return fig


# ══════════════════════════════════════════════════════════════════
#  BAGIAN 2 — Demografi vs Leads (2 card, grouped bar COUNT)
# ══════════════════════════════════════════════════════════════════

def plot_demografi_vs_leads(
    df: pd.DataFrame,
    column: str,
    title: str,
) -> go.Figure:
    """
    Grouped bar chart (COUNT): sumbu X = kategori dalam `column`,
    2 bar berdampingan per kategori (Siap Adopsi vs Belum Siap).
    """
    ct = pd.crosstab(df[column], df["leads_binary"])
    # Pastikan kolom urut: 1 (Siap) lalu 0 (Belum)
    for col in [1, 0]:
        if col not in ct.columns:
            ct[col] = 0
    ct = ct[[1, 0]]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=ct.index.tolist(),
        y=ct[1].values,
        name="Siap Adopsi",
        marker=dict(color=COLOR_SIAP),
        text=ct[1].values,
        textposition="outside",
        textfont=dict(size=10),
    ))
    fig.add_trace(go.Bar(
        x=ct.index.tolist(),
        y=ct[0].values,
        name="Belum Siap",
        marker=dict(color=COLOR_BELUM),
        text=ct[0].values,
        textposition="outside",
        textfont=dict(size=10),
    ))

    fig.update_layout(
        **_LAYOUT,
        barmode="group",
        showlegend=True,
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="center", x=0.5, font=dict(size=10),
        ),
        yaxis=dict(gridcolor="#f1f5f9", zeroline=False),
        xaxis=dict(showgrid=False),
        height=300,
    )
    return fig


# ══════════════════════════════════════════════════════════════════
#  BAGIAN 3 — Multivariat: Faktor x Education x Leads (6 card)
# ══════════════════════════════════════════════════════════════════

def plot_multivariat(
    df: pd.DataFrame,
    column: str,
    title: str,
    color_pair: list[str] | None = None,
) -> go.Figure:
    """
    Grouped bar chart: sumbu X = education_level,
    2 bar berdampingan per kategori (rata-rata `column`
    untuk leads_binary=1 vs leads_binary=0).
    """
    if color_pair is None:
        color_pair = [COLOR_SIAP, COLOR_BELUM]

    pivot = df.groupby(["education_level", "leads_binary"])[column].mean().unstack(fill_value=0)
    for col in [1, 0]:
        if col not in pivot.columns:
            pivot[col] = 0

    edu_order = sorted(pivot.index.tolist())

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=edu_order,
        y=[pivot.loc[e, 1] if e in pivot.index else 0 for e in edu_order],
        name="Siap Adopsi",
        marker=dict(color=color_pair[0] if len(color_pair) > 0 else COLOR_SIAP),
        text=[f"{pivot.loc[e, 1]:,.2f}" if e in pivot.index else "0" for e in edu_order],
        textposition="outside",
        textfont=dict(size=9),
    ))
    fig.add_trace(go.Bar(
        x=edu_order,
        y=[pivot.loc[e, 0] if e in pivot.index else 0 for e in edu_order],
        name="Belum Siap",
        marker=dict(color=color_pair[1] if len(color_pair) > 1 else COLOR_BELUM),
        text=[f"{pivot.loc[e, 0]:,.2f}" if e in pivot.index else "0" for e in edu_order],
        textposition="outside",
        textfont=dict(size=9),
    ))

    fig.update_layout(
        **_LAYOUT,
        barmode="group",
        showlegend=True,
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="center", x=0.5, font=dict(size=10),
        ),
        yaxis=dict(gridcolor="#f1f5f9", zeroline=False),
        xaxis=dict(showgrid=False, tickangle=-25, tickfont=dict(size=9)),
        height=290,
    )
    return fig


# ══════════════════════════════════════════════════════════════════
#  BAGIAN 4 — Simulasi Top Recommendation
# ══════════════════════════════════════════════════════════════════

@st.cache_data
def simulate_top_recommendations(
    df_users: pd.DataFrame,
    df_catalog: pd.DataFrame,
) -> pd.DataFrame:
    """
    Untuk setiap user dengan leads_binary == 1, jalankan logika
    determine_price_category() + filter range + sort, ambil top pick.
    Return dataframe agregasi: vehicle_name, price_category, count.

    Untuk setiap user dengan leads_binary == 1, jalankan logika
    determine_price_category() + filter range + sort, ambil top pick.
    Return dataframe agregasi: vehicle_name, price_category, count.

    Logika mengikuti recommendation_engine.py (DSR-based):
      - Cicilan max   = (annual_income_idr / 12) * 30%
      - Harga max     = cicilan_max * 60 bulan / (1 - 20% DP)
      - Rural: harga_max *= 0.80 | Suburban: *= 0.90
      - A (<350jt) | B (350-550jt) | C (>550jt)
      - Filter: range_min_km >= daily_commute_km * 1.5
      - Sort: range_avg_km desc -> top pick = baris pertama
      - Fallback: jika filter kosong, pakai semua mobil di kategori itu
    """
    siap = df_users[df_users["leads_binary"] == 1].copy()

    # Decode city_type jika masih encoded (0/1/2)
    if siap["city_type"].dtype in [np.int64, np.int32, np.float64, int, float]:
        siap["city_label"] = siap["city_type"].map(_CITY_DECODE)
    else:
        siap["city_label"] = siap["city_type"]

    records = []

    for _, row in siap.iterrows():
        income   = row["annual_income_idr"]
        city     = row["city_label"]
        daily_km = row["daily_commute_km"]

        # --- determine_price_category (DSR-based, sinkron dengan recommendation_engine.py) ---
        # Langkah 1: cicilan max berdasarkan DSR 30% income bulanan
        cicilan_max = (income / 12) * 0.30
        # Langkah 2: harga kendaraan max (tenor 5 tahun = 60 bulan, DP 20%)
        harga_max = (cicilan_max * 60) / (1 - 0.20)
        # Langkah 3: penyesuaian kota
        if city == "Rural":
            harga_max *= 0.80
        elif city == "Suburban":
            harga_max *= 0.90

        if harga_max < 350_000_000:
            price_cat = "Budget"
        elif harga_max <= 550_000_000:
            price_cat = "Menengah"
        else:
            price_cat = "Premium"

        # --- filter & sort ---
        cars = df_catalog[df_catalog["price_category"] == price_cat].copy()
        if len(cars) == 0:
            continue

        min_range = daily_km * 1.5
        cars_ok = cars[cars["range_min_km"] >= min_range]

        if len(cars_ok) == 0:
            # Fallback: pakai semua mobil di kategori
            cars_final = cars.sort_values("range_avg_km", ascending=False)
        else:
            cars_final = cars_ok.sort_values("range_avg_km", ascending=False)

        # Top pick = baris pertama
        top = cars_final.iloc[0]
        records.append({
            "vehicle_name":   top["vehicle_name"],
            "price_category": top["price_category"],
        })

    df_result = pd.DataFrame(records)
    if len(df_result) == 0:
        return pd.DataFrame(columns=["vehicle_name", "price_category", "count"])

    agg = (
        df_result
        .groupby(["price_category", "vehicle_name"])
        .size()
        .reset_index(name="count")
        .sort_values(["price_category", "count"], ascending=[True, False])
    )
    return agg


def plot_top_recommended_cars(df_result: pd.DataFrame, category: str) -> go.Figure:
    """
    Horizontal bar chart: Top 5 vehicle_name paling sering direkomendasikan
    di satu price_category tertentu (Budget, Menengah, atau Premium).
    """
    cat_colors = {"Budget": "#14B8A6", "Menengah": "#3B82F6", "Premium": "#8B5CF6"}
    color = cat_colors.get(category, "#64748b")

    subset = df_result[df_result["price_category"] == category].copy()
    subset = subset.nlargest(5, "count").sort_values("count", ascending=True)

    if len(subset) == 0:
        fig = go.Figure()
        fig.update_layout(**_LAYOUT, height=300)
        fig.add_annotation(text="Tidak ada data", xref="paper", yref="paper",
                           x=0.5, y=0.5, showarrow=False, font=dict(size=14, color="#94a3b8"))
        return fig

    fig = go.Figure(go.Bar(
        x=subset["count"].values,
        y=subset["vehicle_name"].values,
        orientation="h",
        marker=dict(color=color, line=dict(width=0)),
        text=[f"{v:,}x" for v in subset["count"].values],
        textposition="outside",
        textfont=dict(size=11),
        hovertemplate="<b>%{y}</b><br>Direkomendasikan: %{x:,} kali<extra></extra>",
    ))

    fig.update_layout(
        **_LAYOUT,
        height=300,
        yaxis=dict(showgrid=False),
        xaxis=dict(gridcolor="#f1f5f9", zeroline=False),
    )
    return fig


# ══════════════════════════════════════════════════════════════════
#  CSS CARD STYLE (untuk dipanggil dari app.py)
# ══════════════════════════════════════════════════════════════════

EDA_CARD_CSS = """
<style>
    .eda-card {
        background: #ffffff;
        border-radius: 14px;
        padding: 1.2rem 1.4rem 0.6rem 1.4rem;
        box-shadow: 0 1px 4px rgba(15,23,42,0.07), 0 4px 12px rgba(15,23,42,0.04);
        margin-bottom: 1rem;
        border: 1px solid #f1f5f9;
    }
    .eda-card-title {
        font-size: 0.95rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0 0 2px 0;
        line-height: 1.3;
    }
    .eda-card-subtitle {
        font-size: 0.78rem;
        color: #64748b;
        margin: 0 0 8px 0;
        line-height: 1.4;
    }
    .eda-section-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #0f172a;
        margin: 1.8rem 0 0.3rem 0;
        letter-spacing: -0.01em;
    }
    .eda-section-subtitle {
        font-size: 0.88rem;
        color: #475569;
        margin: 0 0 1rem 0;
    }
</style>
"""
