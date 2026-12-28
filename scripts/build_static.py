"""Bangun versi static (GitHub Pages) ke folder docs/.

Model linear diekspor sebagai koefisien + scaler, Random Forest sebagai
pohon keputusan (array node), lalu prediksi dihitung murni di JavaScript
(docs/predict.js) tanpa backend. Jalankan dari root repo:

    python scripts/build_static.py
"""
import json
import os
import shutil
import sys

import joblib

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from backend import app as core  # noqa: E402

DOCS = os.path.join(BASE, "docs")
os.makedirs(DOCS, exist_ok=True)


def contoh_rows():
    rows = []
    for _, row in core.TRAIN_RAW.iterrows():
        name = str(row["CarName"]).split()
        out = {k: (row[k].item() if hasattr(row[k], "item") else row[k])
               for k in core.TRAIN_RAW.columns if k not in ("price", "car_ID", "CarName")}
        out["brand"] = name[0].lower()
        out["model"] = " ".join(name[1:])
        rows.append(out)
    return rows


def export_models():
    models = {}
    for meta in core.METRICS["models"]:
        key = meta["key"]
        bundle = joblib.load(os.path.join(core.MODELS_DIR, key + ".pkl"))
        model, scaler = bundle["model"], bundle["scaler"]
        entry = {"features": bundle["features"]}
        if scaler is not None:
            entry["scaler_mean"] = [float(v) for v in scaler.mean_]
            entry["scaler_scale"] = [float(v) for v in scaler.scale_]
        if hasattr(model, "estimators_"):  # RandomForest
            trees = []
            for est in model.estimators_:
                t = est.tree_
                trees.append({
                    "children_left": [int(v) for v in t.children_left],
                    "children_right": [int(v) for v in t.children_right],
                    "feature": [int(v) for v in t.feature],
                    "threshold": [float(v) for v in t.threshold],
                    "value": [float(t.value[i][0][0]) for i in range(t.node_count)],
                })
            entry["type"] = "random_forest"
            entry["trees"] = trees
        else:  # model linear
            entry["type"] = "linear"
            entry["coef"] = [float(v) for v in model.coef_]
            entry["intercept"] = float(model.intercept_)
        models[key] = entry
    return models


def main():
    data = {
        "metrics": core.METRICS,
        "options": {"kategorikal": core.OPTIONS, "numerik_default": core.NUM_FIELDS},
        "eda": core.build_eda(),
        "contoh": contoh_rows(),
        "feature_columns": core.FEATURE_COLUMNS,
    }
    with open(os.path.join(DOCS, "data.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    with open(os.path.join(DOCS, "models.json"), "w", encoding="utf-8") as f:
        json.dump(export_models(), f, separators=(",", ":"))

    # Salin frontend lalu tambal bagian yang tadinya memanggil API.
    shutil.copy(os.path.join(BASE, "frontend", "styles.css"), os.path.join(DOCS, "styles.css"))
    html = open(os.path.join(BASE, "frontend", "index.html"), encoding="utf-8").read()
    html = html.replace("Dibuat dengan FastAPI + scikit-learn.",
                        "Model scikit-learn berjalan langsung di browser (static, tanpa server).")
    html = html.replace('<script src="app.js"></script>',
                        '<script src="predict.js"></script>\n  <script src="app.js"></script>')
    open(os.path.join(DOCS, "index.html"), "w", encoding="utf-8").write(html)

    js = open(os.path.join(BASE, "frontend", "app.js"), encoding="utf-8").read()
    js = js.replace(
        'async function submitPredict(ev){ev.preventDefault();const err=$("#form-error"),btn=$("#btn-prediksi");err.hidden=true;btn.disabled=true;btn.textContent="Menghitung…";try{renderResult(await getJSON("/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(collectInput())}));}catch(e){err.hidden=false;err.textContent=`Gagal memprediksi: ${e.message}`;}finally{btn.disabled=false;btn.textContent="Hitung harga";}}',
        'async function submitPredict(ev){ev.preventDefault();const err=$("#form-error"),btn=$("#btn-prediksi");err.hidden=true;btn.disabled=true;btn.textContent="Menghitung…";try{renderResult(predictAll(collectInput()));}catch(e){err.hidden=false;err.textContent=`Gagal memprediksi: ${e.message}`;}finally{btn.disabled=false;btn.textContent="Hitung harga";}}')
    js = js.replace(
        'async function loadContoh(){try{fillForm(await getJSON("/contoh"));}catch(e){console.error(e);}}',
        'async function loadContoh(){try{fillForm(CONTOH[Math.floor(Math.random()*CONTOH.length)]);}catch(e){console.error(e);}}')
    js = js.replace(
        '[METRICS,OPTIONS,DATA_EDA]=await Promise.all([getJSON("/models"),getJSON("/options"),getJSON("/eda")]);',
        'const DATA=await getJSON("data.json");METRICS=DATA.metrics;OPTIONS=DATA.options;DATA_EDA=DATA.eda;CONTOH=DATA.contoh;await loadModels(DATA.feature_columns);')
    js = js.replace('setStatus(true,"Backend terhubung")', 'setStatus(true,"Model aktif di browser")')
    js = js.replace('setStatus(false,"Backend tidak terhubung")', 'setStatus(false,"Gagal memuat model")')
    js = js.replace("let METRICS=null, OPTIONS=null, LAST_RESULT=null, DATA_EDA=null;",
                    "let METRICS=null, OPTIONS=null, LAST_RESULT=null, DATA_EDA=null, CONTOH=[];")
    assert "/predict" not in js and "/contoh" not in js and 'getJSON("/models")' not in js, "tambalan app.js gagal"
    open(os.path.join(DOCS, "app.js"), "w", encoding="utf-8").write(js)
    # predict.js ditulis manual di repo (docs/predict.js), tidak ditimpa di sini.
    for name in sorted(os.listdir(DOCS)):
        print(name, os.path.getsize(os.path.join(DOCS, name)))


if __name__ == "__main__":
    main()
