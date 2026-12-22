"""Dasbor Streamlit — Prediksi Harga Mobil (CarPrice).

Jalankan:
    streamlit run app_streamlit.py

Semua model, preprocessing, dan angka metrik diambil dari folder yang sama
(`backend/app.py`, `models/`, `data/`), jadi tidak ada logika yang diduplikasi.
"""
import os
import sys
import random

import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from backend import app as core  # noqa: E402

st.set_page_config(page_title="AutoPrice BI · Prediksi Harga Mobil", page_icon="🚗", layout="wide")

METRICS = core.METRICS
RAW = core.TRAIN_RAW
OPTIONS = core.OPTIONS
NUM_FIELDS = core.NUM_FIELDS

KATEGORIK = ["fueltype", "aspiration", "doornumber", "carbody", "drivewheel",
             "enginelocation", "enginetype", "cylindernumber", "fuelsystem"]

st.sidebar.title("🚗 AutoPrice BI")
page = st.sidebar.radio("Halaman", ["Ringkasan", "Prediksi", "Perbandingan Model", "Analisis Dataset"])
st.sidebar.caption(f"Dataset: {METRICS['dataset']['nama']} · {METRICS['dataset']['baris']} baris")


def _apply_row(row):
    """Simpan satu baris dataset sebagai nilai awal form."""
    st.session_state["CarName"] = str(row["CarName"])
    for k in NUM_FIELDS:
        st.session_state["num_" + k] = float(row[k])
    for k in KATEGORIK:
        st.session_state["cat_" + k] = str(row[k])


def _brand_matches():
    match = RAW[RAW["CarName"].apply(core.clean_brand) == core.clean_brand(st.session_state.get("CarName", ""))]
    return match


# Nilai awal sekali saja (baris pertama dataset).
if "CarName" not in st.session_state:
    _apply_row(RAW.iloc[0])
if "_brand_last" not in st.session_state:
    st.session_state["_brand_last"] = core.clean_brand(st.session_state["CarName"])


def render_form():
    st.subheader("Spesifikasi mobil")
    with st.form("form-prediksi"):
        c1, c2, c3 = st.columns(3)

        with c1:
            CarName = st.text_input(
                "Nama mobil (CarName)", key="CarName",
                help="Contoh: 'toyota corolla', 'honda civic', 'bmw x5'. Merek dibaca dari kata pertama.",
            )
            brand = core.clean_brand(CarName)
            match = _brand_matches()
            if not brand:
                st.caption("Kosongkan? Isi nama mobil dulu, mis. *toyota corolla*.")
            elif match.empty:
                st.warning(f"Merek '{brand}' tidak ada di dataset — prediksi tetap jalan, tapi nilai fitur lain sebaiknya diisi manual.")
            else:
                st.caption(f"Merek '{brand}': {len(match)} baris di dataset.")
            if st.form_submit_button("Isi fitur dari contoh mobil pertama merek ini") and not match.empty:
                row0 = match.iloc[0]
                for k in NUM_FIELDS:
                    st.session_state["num_" + k] = float(row0[k])
                for k in KATEGORIK:
                    st.session_state["cat_" + k] = str(row0[k])
                st.session_state["_merek_terapkan"] = brand
                st.rerun()

            symboling = st.slider("symboling", -3, 3, key="num_symboling")
            wheelbase = st.number_input("wheelbase", min_value=50.0, max_value=140.0, step=0.1, key="num_wheelbase")
            carlength = st.number_input("carlength", min_value=100.0, max_value=250.0, step=0.1, key="num_carlength")
            carwidth = st.number_input("carwidth", min_value=40.0, max_value=90.0, step=0.1, key="num_carwidth")
            carheight = st.number_input("carheight", min_value=35.0, max_value=80.0, step=0.1, key="num_carheight")

        with c2:
            fueltype = st.selectbox("fueltype", OPTIONS["fueltype"], key="cat_fueltype")
            aspiration = st.selectbox("aspiration", OPTIONS["aspiration"], key="cat_aspiration")
            doornumber = st.selectbox("doornumber", OPTIONS["doornumber"], key="cat_doornumber")
            carbody = st.selectbox("carbody", OPTIONS["carbody"], key="cat_carbody")
            drivewheel = st.selectbox("drivewheel", OPTIONS["drivewheel"], key="cat_drivewheel")
            enginelocation = st.selectbox("enginelocation", OPTIONS["enginelocation"], key="cat_enginelocation")
            enginetype = st.selectbox("enginetype", OPTIONS["enginetype"], key="cat_enginetype")
            cylindernumber = st.selectbox("cylindernumber", OPTIONS["cylindernumber"], key="cat_cylindernumber")
            fuelsystem = st.selectbox("fuelsystem", OPTIONS["fuelsystem"], key="cat_fuelsystem")

        with c3:
            curbweight = st.number_input("curbweight", min_value=1000.0, max_value=5000.0, step=1.0, key="num_curbweight")
            enginesize = st.number_input("enginesize", min_value=40.0, max_value=400.0, step=1.0, key="num_enginesize")
            boreratio = st.number_input("boreratio", min_value=2.0, max_value=4.5, step=0.01, key="num_boreratio")
            stroke = st.number_input("stroke", min_value=1.5, max_value=5.0, step=0.01, key="num_stroke")
            compressionratio = st.number_input("compressionratio", min_value=5.0, max_value=25.0, step=0.1, key="num_compressionratio")
            horsepower = st.number_input("horsepower", min_value=30.0, max_value=400.0, step=1.0, key="num_horsepower")
            peakrpm = st.number_input("peakrpm", min_value=2500.0, max_value=8000.0, step=10.0, key="num_peakrpm")
            citympg = st.number_input("citympg", min_value=5.0, max_value=60.0, step=1.0, key="num_citympg")
            highwaympg = st.number_input("highwaympg", min_value=5.0, max_value=70.0, step=1.0, key="num_highwaympg")

        submitted = st.form_submit_button("Prediksi harga", use_container_width=True, type="primary")

    if st.session_state.pop("_merek_terapkan", None):
        st.caption("Nilai fitur diambil dari baris pertama merek tersebut di dataset.")

    raw = {
        "CarName": CarName, "symboling": int(symboling), "fueltype": fueltype,
        "aspiration": aspiration, "doornumber": doornumber, "carbody": carbody,
        "drivewheel": drivewheel, "enginelocation": enginelocation,
        "wheelbase": wheelbase, "carlength": carlength, "carwidth": carwidth,
        "carheight": carheight, "curbweight": curbweight, "enginesize": enginesize,
        "boreratio": boreratio, "stroke": stroke, "compressionratio": compressionratio,
        "horsepower": horsepower, "peakrpm": peakrpm, "citympg": citympg,
        "highwaympg": highwaympg, "enginetype": enginetype,
        "cylindernumber": cylindernumber, "fuelsystem": fuelsystem,
    }
    return submitted, raw


def page_ringkasan():
    st.title("Ringkasan eksekutif")
    d = METRICS["dataset"]
    top = max(METRICS["models"], key=lambda m: m["r2"])
    c = st.columns(4)
    c[0].metric("Baris dataset", f"{d['baris']}")
    c[1].metric("Fitur setelah encoding", f"{d['kolom_setelah_encoding']}")
    c[2].metric("Model terbaik (R²)", f"{top['label']} · {top['r2']:.4f}")
    c[3].metric("RMSE model terbaik", f"${top['rmse']:,.0f}")

    st.markdown(
        f"**Dataset:** {d['nama']} — {d['baris']} baris, {d['kolom_asli']} kolom asli, "
        f"target `price` ({d['target']}). Split uji {d['split_uji']}."
    )
    st.markdown(
        f"**10 model** dilatih dalam dua skenario: *Semua fitur* (59 fitur) dan *SelectKBest 14 fitur*. "
        f"Model terbaik: **{top['label']}** ({top['skenario']}) dengan R² {top['r2']:.4f}, "
        f"MAE ${top['mae']:,.0f}, RMSE ${top['rmse']:,.0f}."
    )
    tbl = pd.DataFrame([
        {"Model": m["label"], "Skenario": m["skenario"], "Fitur": m["n_fitur"],
         "R²": m["r2"], "R² (log)": m["r2_log"], "MAE ($)": m["mae"], "RMSE ($)": m["rmse"]}
        for m in METRICS["models"]
    ]).sort_values("R²", ascending=False)
    st.dataframe(tbl, use_container_width=True, hide_index=True)


def page_prediksi():
    st.title("Prediksi harga")

    if st.button("🎲 Isi dari mobil acak di dataset"):
        _apply_row(RAW.sample(1, random_state=random.randint(0, 10000)).iloc[0])
        st.rerun()

    submitted, raw = render_form()

    if submitted:
        with st.spinner("Menghitung 10 model..."):
            try:
                result = core.predict_all(raw)
            except Exception as e:
                st.error(f"Prediksi gagal: {e}")
                return
        st.session_state["hasil"] = {"input": raw, "prediksi": result}
    elif "hasil" in st.session_state:
        result = st.session_state["hasil"]["prediksi"]
    else:
        st.caption("Isi spesifikasi lalu klik **Prediksi harga**.")
        return

    best = max(result, key=lambda r: r["r2"])
    st.success(f"Prediksi harga terbaik: **${best['harga_usd']:,.0f}** — {best['label']} ({best['skenario']})")

    kurs = st.number_input("Kurs estimasi (Rp per USD)", min_value=1000, max_value=100000, value=16000, step=100)
    st.metric("Perkiraan dalam Rupiah", f"Rp {best['harga_usd'] * kurs:,.0f}")

    rows = []
    for r in sorted(result, key=lambda x: x["r2"], reverse=True):
        rows.append({
            "Model": r["label"], "Skenario": r["skenario"],
            "Harga (USD)": r["harga_usd"],
            "Harga (Rp)": r["harga_usd"] * kurs,
            "R² (uji)": r["r2"],
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("Harga dalam USD nominal dataset (mobil era 1970–80an), bukan harga pasar sekarang.")


def page_perbandingan():
    st.title("Perbandingan model")
    tbl = pd.DataFrame([
        {"Model": m["label"], "Skenario": m["skenario"], "Estimator": m["estimator"],
         "Fitur": m["n_fitur"], "R²": m["r2"], "R² (log)": m["r2_log"],
         "MAE ($)": m["mae"], "RMSE ($)": m["rmse"]}
        for m in METRICS["models"]
    ]).sort_values("R²", ascending=False)
    st.dataframe(tbl, use_container_width=True, hide_index=True)

    st.subheader("Bar chart R²")
    chart = tbl.set_index("Model")[["R²"]].sort_values("R²")
    st.bar_chart(chart, use_container_width=True)

    st.subheader("Fitur terpilih — SelectKBest (14)")
    kbest = pd.DataFrame(METRICS["top_fitur_kbest"])
    st.dataframe(kbest, use_container_width=True, hide_index=True)


def page_eda():
    st.title("Analisis dataset")
    try:
        eda = core.build_eda()
    except Exception as e:
        st.error(f"Gagal menghitung EDA: {e}")
        return

    s = eda["summary"]
    c = st.columns(4)
    c[0].metric("Baris", s["rows"])
    c[1].metric("Kolom", s["columns"])
    c[2].metric("Missing", s["missing"])
    c[3].metric("Duplikat", s["duplicates"])

    st.dataframe(pd.DataFrame(eda["quality"]), use_container_width=True, hide_index=True)

    st.subheader("Skewness per fitur numerik")
    sk = pd.DataFrame([{
        "Fitur": r["feature"], "Skew awal": r["before"],
        "Skew setelah log10": r["after_log"], "Skew setelah standardisasi": r["after_standard"],
        "Status": r["status"],
    } for r in eda["skewness"]])
    st.dataframe(sk.sort_values("Skew awal", key=lambda s: s.abs(), ascending=False),
                 use_container_width=True, hide_index=True)


if page == "Ringkasan":
    page_ringkasan()
elif page == "Prediksi":
    page_prediksi()
elif page == "Perbandingan Model":
    page_perbandingan()
else:
    page_eda()
