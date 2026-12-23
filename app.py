from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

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


st.set_page_config(page_title="Peramalan Harga Emas Jakarta", page_icon="🪙", layout="wide")
st.title("Peramalan Harga Emas Jakarta")
st.caption("Metode ARIMA(1,1,1) · φ₁ = 0,937831 · θ₁ = -0,905842")

file = st.sidebar.file_uploader("Unggah file Excel dataset", type=["xlsx"])
h = st.sidebar.slider("Jumlah periode ramalan", 1, 20, 10)
if file is None:                                     # pakai data bawaan
    bawaan = Path(__file__).parent / "data.xlsx"
    file = bawaan if bawaan.exists() else None
if file is None:
    st.info("Unggah file Excel di panel samping untuk mulai.")
    st.stop()

try:
    data = baca_data(file)
    if len(data) < 3:
        raise ValueError("Data minimal 3 baris.")
    hasil = hitung_arima(data)
    prediksi = ramal(hasil, h)
except Exception as e:
    st.error(f"File tidak bisa diproses: {e}")
    st.stop()

e = hasil["Error"].dropna()
mse = (e ** 2).mean()
kolom = st.columns(4)
kolom[0].metric("MAE", "Rp" + angka(e.abs().mean()))
kolom[1].metric("MSE", angka(mse))
kolom[2].metric("RMSE", "Rp" + angka(np.sqrt(mse)))
kolom[3].metric("MAPE", angka(hasil["APE"].mean(), 4) + "%")
st.caption(f"{len(hasil)} data aktual, {len(e)} error dihitung (data pertama tidak punya selisih).")

tab1, tab2, tab3, tab4 = st.tabs(["Grafik", "Ramalan", "Perhitungan", "Rumus"])
with tab1:
    n = len(hasil)
    grafik = pd.DataFrame({
        "Aktual": list(hasil["Y"]) + [np.nan] * h,
        "Fitted": list(hasil["Fitted"]) + [np.nan] * h,
        "Ramalan": [np.nan] * n + list(prediksi["Prediksi"]),
    }, index=pd.RangeIndex(1, n + h + 1, name="t"))
    st.line_chart(grafik, color=["#8a6d1d", "#4c8bb8", "#d1495b"])
with tab2:
    st.dataframe(prediksi.style.format({"Perubahan": angka, "Prediksi": angka}),
                 hide_index=True, width="stretch")
with tab3:
    format_kolom = {k: angka for k in ["Y", "dY", "Prediksi_dY", "Fitted", "Error", "Abs_Error"]}
    format_kolom["APE"] = lambda x: angka(x, 4) + "%"
    st.dataframe(hasil.style.format(format_kolom, na_rep="-"), hide_index=True, width="stretch")
    st.download_button("Unduh hasil (CSV)", hasil.to_csv(index=False, sep=";", decimal=","),
                       "hasil_arima.csv", "text/csv")
with tab4:
    st.latex(r"\Delta Y_t = Y_t - Y_{t-1}")
    st.latex(r"\Delta\hat{Y}_t = \phi_1 \Delta Y_{t-1} + \theta_1 e_{t-1}")
    st.latex(r"\hat{Y}_t = Y_{t-1} + \Delta\hat{Y}_t \qquad e_t = Y_t - \hat{Y}_t")
    st.write("Ramalan periode ke-2 dan seterusnya: perubahan sebelumnya dikali φ₁.")
