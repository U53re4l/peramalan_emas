from pathlib import Path

import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, adfuller, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox

PHI = 0.937831      # koefisien AR1 (sel O6 di Excel)
THETA = -0.905842   # koefisien MA1 (sel O7 di Excel)
BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli",
         "Agustus", "September", "Oktober", "November", "Desember"]
MINGGU = ["I", "II", "III", "IV", "V"]


def baca_data(file):
    """Cari baris judul kolom, lalu ambil Periode dan Harga Aktual."""
    mentah = pd.read_excel(file, header=None)
    for i, baris in mentah.iterrows():
        judul = [str(x).strip() for x in baris]
        kol_harga = [j for j, x in enumerate(judul) if x.startswith("Harga Aktual")]
        if "Periode" in judul and kol_harga:
            df = mentah.iloc[i + 1:, [judul.index("Periode"), kol_harga[0]]].copy()
            df.columns = ["Periode", "Y"]
            df["Y"] = pd.to_numeric(df["Y"], errors="coerce")
            return df.dropna().reset_index(drop=True)
    raise ValueError("Kolom 'Periode' dan 'Harga Aktual' tidak ditemukan.")


def hitung_arima(df):
    """Sama persis dengan rumus Excel kolom G sampai L."""
    y = df["Y"].to_numpy(dtype=float)
    n = len(y)
    dy, pred_dy, fit, err = (np.full(n, np.nan) for _ in range(4))
    for t in range(1, n):
        dy[t] = y[t] - y[t - 1]                       # G: =F6-F5
        if t == 1:
            pred_dy[t] = 0.0                          # H6: nilai awal
        else:
            pred_dy[t] = PHI * dy[t - 1] + THETA * err[t - 1]   # H
        fit[t] = y[t - 1] + pred_dy[t]                # I
        err[t] = y[t] - fit[t]                        # J
    return df.assign(dY=dy, Prediksi_dY=pred_dy, Fitted=fit, Error=err,
                     Abs_Error=np.abs(err), APE=np.abs(err) / y * 100)


def periode_berikutnya(periode, h):
    """'Oktober_V 2026' -> November_I 2026, dst (pola I-V seperti di Excel)."""
    nama, tahun = periode.rsplit(" ", 1)
    bulan, minggu = nama.split("_")
    b, m, th = BULAN.index(bulan), MINGGU.index(minggu), int(tahun)
    hasil = []
    for _ in range(h):
        m += 1
        if m == len(MINGGU):
            m, b = 0, b + 1
        if b == 12:
            b, th = 0, th + 1
        hasil.append(f"{BULAN[b]}_{MINGGU[m]} {th}")
    return hasil


def ramal(hasil, h):
    akhir = hasil.iloc[-1]
    harga = akhir["Y"]
    delta = PHI * akhir["dY"] + THETA * akhir["Error"]   # ramalan pertama
    baris = []
    for periode in periode_berikutnya(akhir["Periode"], h):
        harga += delta
        baris.append((periode, delta, harga))
        delta *= PHI                                      # error masa depan = 0
    return pd.DataFrame(baris, columns=["Periode", "Perubahan", "Prediksi"])


def angka(x, d=2):
    return f"{x:,.{d}f}".replace(",", "#").replace(".", ",").replace("#", ".")


SUMBER = "Badan Pusat Statistik/https://www.bps.go.id/id/statistics-table/2/MjQxMyMy/perkembangan-harga-rata-rata-emas-di-pasaran-jakarta--rupiah-.html"

st.set_page_config(page_title="Peramalan Harga Emas Jakarta", page_icon="🪙", layout="wide")


@st.cache_data
def estimasi(y):
    return tuple(float(v) for v in ARIMA(np.array(y), order=(1, 1, 1)).fit().params[:2])


def rp(x):
    return "Rp" + angka(x, 0)


def garis(df, judul="Harga (Rp)"):
    d = df.assign(t=range(1, len(df) + 1)).melt(["t", "Periode"], var_name="Seri", value_name="Nilai").dropna()
    st.altair_chart(alt.Chart(d).mark_line().encode(
        x=alt.X("t:Q", title="Periode ke-"), y=alt.Y("Nilai:Q", title=judul, scale=alt.Scale(zero=False)),
        color="Seri:N", tooltip=["Periode", "Seri", alt.Tooltip("Nilai:Q", format=",.0f")]
    ).interactive(), width="stretch")


def tabel(df, d=2):
    f = {k: (lambda x, d=d: angka(x, d)) for k in df.select_dtypes("number").columns}
    st.dataframe(df.style.format(f, na_rep="-"), hide_index=True, width="stretch")


menu = st.sidebar.radio("Navigasi", ["Overview", "Eksplorasi Data", "Stasioneritas", "Model ARIMA",
                                     "Evaluasi Model", "Peramalan", "Unduh Hasil"])
file = st.sidebar.file_uploader("Unggah Excel (opsional)", type=["xlsx"])
h = st.sidebar.slider("Jumlah periode ramalan", 1, 20, 10)
PHI = st.sidebar.number_input("φ₁ (AR)", -1.0, 1.0, PHI, 0.01, format="%.6f")
THETA = st.sidebar.number_input("θ₁ (MA)", -1.0, 1.0, THETA, 0.01, format="%.6f")
if file is None:
    bawaan = Path(__file__).parent / "data.xlsx"
    file = bawaan if bawaan.exists() else None
if file is None:
    st.info("Unggah file Excel di panel samping.")
    st.stop()
try:
    data = baca_data(file)
    if len(data) < 30:
        raise ValueError("Data minimal 30 baris.")
    hasil = hitung_arima(data)
    prediksi = ramal(hasil, h)
except Exception as ex:
    st.error(f"File tidak bisa diproses: {ex}")
    st.stop()

y, n = data["Y"], len(data)
dy = y.diff()
e = hasil["Error"].dropna()
mae, mse, mape = e.abs().mean(), (e ** 2).mean(), hasil["APE"].mean()
st.title("Peramalan Harga Emas Jakarta")
st.subheader(menu)

if menu == "Overview":
    c = st.columns(4)
    c[0].metric("Harga terakhir", rp(y.iloc[-1]), f"{(y.iloc[-1] / y.iloc[-2] - 1) * 100:.2f}%")
    c[1].metric("Jumlah data", n)
    c[2].metric("Harga tertinggi", rp(y.max()))
    c[2].caption(data.Periode[y.idxmax()])
    c[3].metric("Harga terendah", rp(y.min()))
    c[3].caption(data.Periode[y.idxmin()])
    st.write(f"Data {data.Periode.iloc[0]} sampai {data.Periode.iloc[-1]}. "
             f"Sumber: {SUMBER or 'belum diisi'}.")
    garis(data.rename(columns={"Y": "Aktual"}))

elif menu == "Eksplorasi Data":
    q1, q3 = dy.quantile([0.25, 0.75])
    batas = 1.5 * (q3 - q1)
    luar = (dy < q1 - batas) | (dy > q3 + batas)
    c = st.columns(3)
    c[0].metric("Data kosong (setelah dibaca)", int(y.isna().sum()))
    c[1].metric("Periode ganda", int(data.Periode.duplicated().sum()))
    c[2].metric("Lonjakan outlier (IQR)", int(luar.sum()))
    st.caption("Baris tanpa harga dibuang. Outlier dinilai dari selisih harga dan tidak dihapus.")
    st.write("**Statistik harga**")
    tabel(y.describe().rename_axis("Statistik").reset_index(name="Nilai"))
    st.write("**Daftar outlier**")
    tabel(data[luar].assign(Selisih=dy[luar]), 0)
    st.write("**Cek musiman: rata-rata selisih harga per bulan**")
    bln = dy.groupby(data.Periode.str.split("_").str[0]).mean().reindex(BULAN).dropna()
    st.altair_chart(alt.Chart(bln.rename_axis("Bulan").reset_index(name="Selisih")).mark_bar().encode(
        x=alt.X("Bulan:N", sort=BULAN), y="Selisih:Q"), width="stretch")
    st.write("**Data lengkap**")
    tabel(data, 0)

elif menu == "Stasioneritas":
    hasil_adf = []
    for nama, s in [("Harga asli", y), ("Selisih 1 kali", dy.dropna())]:
        stat, p = adfuller(s)[:2]
        hasil_adf.append((nama, stat, p, "Stasioner" if p < 0.05 else "Belum stasioner (5%)"))
    tabel(pd.DataFrame(hasil_adf, columns=["Data", "ADF", "p-value", "Kesimpulan"]), 4)
    st.write("**Grafik selisih harga**")
    garis(data[["Periode"]].assign(Selisih=dy), "Selisih (Rp)")
    for kolom, nama, fungsi in zip(st.columns(2), ["ACF", "PACF"], [acf, pacf]):
        kolom.write(f"**{nama} selisih harga**")
        kolom.bar_chart(pd.DataFrame({nama: fungsi(dy.dropna(), nlags=20)[1:]}, index=range(1, 21)))

elif menu == "Model ARIMA":
    st.write(f"ARIMA(1,1,1) dengan φ₁ = {PHI:.6f} dan θ₁ = {THETA:.6f}")
    st.latex(r"\Delta Y_t = Y_t - Y_{t-1}")
    st.latex(r"\Delta\hat{Y}_t = \phi_1 \Delta Y_{t-1} + \theta_1 e_{t-1}")
    st.latex(r"\hat{Y}_t = Y_{t-1} + \Delta\hat{Y}_t \qquad e_t = Y_t - \hat{Y}_t")
    tabel(hasil)

elif menu == "Evaluasi Model":
    st.write("**Akurasi seluruh data (sama dengan Excel)**")
    c = st.columns(3)
    c[0].metric("MAE", rp(mae))
    c[1].metric("RMSE", rp(np.sqrt(mse)))
    c[2].metric("MAPE", angka(mape, 4) + "%")
    st.caption(f"MSE {angka(mse)}. Dihitung dari {len(e)} selisih aktual dan tebakan.")
    st.write("**Uji data baru: latih 80%, uji 20%**")
    jendela = st.slider("Jendela Moving Average", 2, 12, 3)
    k = int(n * 0.8)
    a, b = estimasi(tuple(y[:k]))
    utama = PHI, THETA
    PHI, THETA = a, b
    fit = hitung_arima(data)["Fitted"]
    PHI, THETA = utama
    metode = {"ARIMA(1,1,1)": fit, "Naive": y.shift(1),
              f"Moving Average {jendela}": y.rolling(jendela).mean().shift(1)}
    skor = []
    for nama, f in metode.items():
        er = (y - f)[k:]
        skor.append((nama, er.abs().mean(), np.sqrt((er ** 2).mean()), (er.abs() / y[k:]).mean() * 100))
    skor = pd.DataFrame(skor, columns=["Metode", "MAE", "RMSE", "MAPE (%)"])
    st.caption(f"Latih {k} data, uji {n - k} data. ARIMA latih: φ₁ = {a:.6f}, θ₁ = {b:.6f}.")
    tabel(skor, 3)
    st.success("MAPE uji terkecil: " + skor.loc[skor["MAPE (%)"].idxmin(), "Metode"])
    garis(pd.DataFrame({"Periode": data.Periode, "Aktual": y, **metode}).iloc[k:])
    st.write("**Uji sisa error (Ljung-Box)**")
    lb = acorr_ljungbox(e, lags=[5, 10, 20]).rename_axis("Lag").reset_index()
    tabel(lb, 4)
    st.caption("p-value di bawah 0,05 berarti error masih berpola.")

elif menu == "Peramalan":
    tabel(prediksi)
    semua = pd.DataFrame({
        "Periode": list(data.Periode) + list(prediksi.Periode),
        "Aktual": list(y) + [np.nan] * h,
        "Fitted": list(hasil.Fitted) + [np.nan] * h,
        "Ramalan": [np.nan] * n + list(prediksi.Prediksi)})
    awal = st.slider("Tampilkan berapa data terakhir", 20, n, min(60, n))
    garis(semua.iloc[n - awal:])

else:
    for judul, df, nama in [("Unduh perhitungan", hasil, "perhitungan.csv"),
                            ("Unduh ramalan", prediksi, "ramalan.csv")]:
        st.download_button(judul, df.to_csv(index=False, sep=";", decimal=","), nama, "text/csv")
