"""
credit_simulation.py
Modul simulasi finansial untuk Smart EV Recommender.
Diekstrak dari financial_simulation.ipynb — diadaptasi untuk input IDR langsung
(pengguna Streamlit input pendapatan dalam IDR, bukan USD dari dataset).

Modul:
  1. simulasi_dp()              — kemampuan & kebutuhan Down Payment
  2. simulasi_cicilan()         — estimasi cicilan bulanan (flat / anuitas)
  3. cek_kelayakan_cicilan()    — validasi DSR (Debt Service Ratio)
  4. simulasi_finansial_idr()   — fungsi utama gabungan (input IDR)
"""

# ================================================================
#  PARAMETER SIMULASI — sesuaikan jika perlu
# ================================================================

PERSEN_DP_MOBIL    = 0.20   # DP kendaraan = 20% dari harga mobil
PERSEN_MAX_CICILAN = 0.30   # Batas DSR: maks 30% dari income bulanan
BUNGA_TAHUNAN      = 0.07   # 7% p.a. (opsional, aktifkan dengan gunakan_bunga=True)

PILIHAN_TENOR = {            # Tenor kredit yang tersedia (tahun → bulan)
    1: 12,
    2: 24,
    3: 36,
    4: 48,
    5: 60,
}


# ================================================================
#  MODUL 2 — Simulasi Dana Down Payment
# ================================================================
def simulasi_dp(budget_dp: float, harga_mobil: float) -> dict:
    """
    Menghitung DP yang dibutuhkan kendaraan dan membandingkan
    dengan kemampuan DP (tabungan) pengguna.

    Parameters
    ----------
    budget_dp : float
        Dana yang disiapkan pengguna untuk DP dalam IDR (input form).
    harga_mobil : float
        Harga kendaraan dari catalog_ev.csv (price_avg_idr).

    Returns
    -------
    dict
        kemampuan_dp  : Dana DP dari pengguna
        dp_mobil      : DP yang dibutuhkan (20% x harga mobil)
        status_dp     : 'Mampu' / 'Tidak Mampu'
        selisih_dp    : kemampuan_dp - dp_mobil (positif = surplus)
    """
    kemampuan_dp = budget_dp
    dp_mobil     = harga_mobil * PERSEN_DP_MOBIL
    selisih_dp   = kemampuan_dp - dp_mobil
    status_dp    = "Mampu" if selisih_dp >= 0 else "Tidak Mampu"

    return {
        "kemampuan_dp" : kemampuan_dp,
        "dp_mobil"     : dp_mobil,
        "status_dp"    : status_dp,
        "selisih_dp"   : selisih_dp,
    }


# ================================================================
#  MODUL 3 — Simulasi Cicilan Bulanan
# ================================================================
def simulasi_cicilan(harga_mobil: float,
                     tenor_tahun: int = 5,
                     gunakan_bunga: bool = False,
                     dp_aktual: float = None) -> dict:
    """
    Menghitung estimasi cicilan bulanan kendaraan.

    Parameters
    ----------
    harga_mobil   : float - Harga kendaraan (IDR)
    tenor_tahun   : int   - Tenor kredit dalam tahun (1–5), default 5
    gunakan_bunga : bool  - True = anuitas berbunga 7%; False = flat (default)
    dp_aktual     : float - DP yang benar-benar dibayar customer (IDR, opsional).
                            Jika None atau < dp_minimal (20%), maka dp_minimal yang dipakai.
                            Jika lebih besar dari dp_minimal, pokok pinjaman berkurang
                            sehingga cicilan lebih kecil.

    Returns
    -------
    dict
        dp_minimal      : DP minimum kendaraan (20% x harga)
        dp_digunakan    : DP yang benar-benar digunakan dalam perhitungan
        pokok_pinjaman  : harga - dp_digunakan
        tenor_bulan     : tenor dalam bulan
        tenor_tahun     : tenor dalam tahun
        cicilan_bulanan : estimasi cicilan per bulan
        metode          : keterangan metode perhitungan
    """
    if tenor_tahun not in PILIHAN_TENOR:
        raise ValueError(f"Tenor harus salah satu dari {list(PILIHAN_TENOR.keys())} tahun.")

    dp_minimal = harga_mobil * PERSEN_DP_MOBIL

    # Gunakan dp_aktual jika diberikan dan >= dp_minimal; jika tidak, pakai dp_minimal
    if dp_aktual is not None and dp_aktual > dp_minimal:
        dp_digunakan = min(dp_aktual, harga_mobil)  # tidak melebihi harga mobil
    else:
        dp_digunakan = dp_minimal

    pokok_pinjaman = harga_mobil - dp_digunakan
    tenor_bulan    = PILIHAN_TENOR[tenor_tahun]

    if gunakan_bunga and BUNGA_TAHUNAN > 0:
        r = BUNGA_TAHUNAN / 12
        cicilan_bulanan = pokok_pinjaman * (r * (1 + r) ** tenor_bulan) / \
                          ((1 + r) ** tenor_bulan - 1)
        metode = f"Anuitas (bunga {BUNGA_TAHUNAN*100:.1f}% p.a.)"
    else:
        cicilan_bulanan = pokok_pinjaman / tenor_bulan if tenor_bulan > 0 else 0
        metode = "Flat / tanpa bunga (estimasi simulasi)"

    return {
        "dp_minimal"     : dp_minimal,
        "dp_digunakan"   : dp_digunakan,
        "pokok_pinjaman" : pokok_pinjaman,
        "tenor_bulan"    : tenor_bulan,
        "tenor_tahun"    : tenor_tahun,
        "cicilan_bulanan": cicilan_bulanan,
        "metode"         : metode,
    }


# ================================================================
#  MODUL 4 — Logika Kelayakan Cicilan (DSR)
# ================================================================
def cek_kelayakan_cicilan(monthly_income: float, cicilan_bulanan: float) -> dict:
    """
    Memeriksa apakah cicilan masih dalam batas DSR 30%.

    Parameters
    ----------
    monthly_income   : float - Pendapatan bulanan (IDR)
    cicilan_bulanan  : float - Estimasi cicilan dari Modul 3

    Returns
    -------
    dict
        batas_cicilan   : batas maksimal cicilan (30% x monthly_income)
        status_cicilan  : 'Mampu' / 'Tidak Mampu'
        dsr             : Debt Service Ratio (cicilan / income)
        selisih_cicilan : batas - cicilan (positif = masih ada ruang)
    """
    batas_cicilan   = monthly_income * PERSEN_MAX_CICILAN
    selisih_cicilan = batas_cicilan - cicilan_bulanan
    status_cicilan  = "Mampu" if selisih_cicilan >= 0 else "Tidak Mampu"
    dsr             = cicilan_bulanan / monthly_income if monthly_income > 0 else 0

    return {
        "batas_cicilan"   : batas_cicilan,
        "status_cicilan"  : status_cicilan,
        "dsr"             : dsr,
        "selisih_cicilan" : selisih_cicilan,
    }


# ================================================================
#  FUNGSI UTAMA — Simulasi Finansial Lengkap (input IDR)
# ================================================================
def simulasi_finansial_idr(annual_income_idr: float,
                           budget_dp: float,
                           harga_mobil: float,
                           nama_kendaraan: str = "",
                           tenor_tahun: int = 5,
                           gunakan_bunga: bool = False) -> dict:
    """
    Menjalankan keempat modul simulasi finansial secara terintegrasi.
    Input income langsung dalam IDR (untuk pengguna Streamlit).

    Parameters
    ----------
    annual_income_idr : float - Pendapatan tahunan dalam IDR
    budget_dp         : float - Dana DP yang disiapkan / ingin dibayar pengguna.
                                Jika > 20% harga mobil, digunakan langsung sebagai DP
                                sehingga pokok pinjaman berkurang dan cicilan lebih kecil.
    harga_mobil       : float - Harga kendaraan (IDR) dari catalog_ev.csv
    nama_kendaraan    : str   - Nama kendaraan (untuk tampilan)
    tenor_tahun       : int   - Tenor kredit 1–5 tahun (default 5)
    gunakan_bunga     : bool  - Aktifkan perhitungan anuitas (default False)

    Returns
    -------
    dict — Seluruh hasil kalkulasi gabungan
    """
    monthly_income = annual_income_idr / 12

    # 1. Modul DP (membandingkan kemampuan vs kebutuhan minimum 20%)
    dp  = simulasi_dp(budget_dp, harga_mobil)

    # 2. Modul Cicilan Bulanan — teruskan budget_dp sebagai dp_aktual
    #    sehingga jika customer bayar lebih dari 20%, cicilan lebih kecil
    cic = simulasi_cicilan(harga_mobil, tenor_tahun, gunakan_bunga, dp_aktual=budget_dp)

    # 3. Modul Kelayakan
    lay = cek_kelayakan_cicilan(monthly_income, cic["cicilan_bulanan"])

    return {
        "nama_kendaraan"  : nama_kendaraan,
        # Income
        "annual_income_idr": annual_income_idr,
        "monthly_income"  : monthly_income,
        # DP
        "kemampuan_dp"    : dp["kemampuan_dp"],
        "dp_mobil"        : dp["dp_mobil"],       # DP minimum 20% (referensi)
        "dp_minimal"      : cic["dp_minimal"],    # sama dengan dp_mobil, alias untuk UI
        "dp_digunakan"    : cic["dp_digunakan"],  # DP aktual yang dipakai hitung cicilan
        "status_dp"       : dp["status_dp"],
        "selisih_dp"      : dp["selisih_dp"],
        # Cicilan
        "harga_mobil"     : harga_mobil,
        "pokok_pinjaman"  : cic["pokok_pinjaman"],
        "tenor_tahun"     : cic["tenor_tahun"],
        "tenor_bulan"     : cic["tenor_bulan"],
        "cicilan_bulanan" : cic["cicilan_bulanan"],
        "metode"          : cic["metode"],
        # Kelayakan
        "batas_cicilan"   : lay["batas_cicilan"],
        "status_cicilan"  : lay["status_cicilan"],
        "dsr"             : lay["dsr"],
        "selisih_cicilan" : lay["selisih_cicilan"],
    }


# ================================================================
#  Helper — hitung semua tenor sekaligus (untuk tabel perbandingan)
# ================================================================
def semua_tenor(annual_income_idr: float,
                harga_mobil: float,
                gunakan_bunga: bool = False,
                budget_dp: float = 0) -> list[dict]:

    results = []
    for tenor in [1, 2, 3, 4, 5]:
        r = simulasi_finansial_idr(annual_income_idr,
                                   budget_dp=budget_dp,
                                   harga_mobil=harga_mobil,
                                   tenor_tahun=tenor,
                                   gunakan_bunga=gunakan_bunga)
        results.append(r)
    return results
