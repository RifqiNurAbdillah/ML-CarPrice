/* Prediksi harga mobil murni di browser.
   Replika preprocessing backend/app.py: mapping kategorikal, log10 untuk
   enginesize/horsepower/wheelbase, one-hot (drop_first) untuk
   brand/carbody/drivewheel/enginetype/fuelsystem, lalu scaler (bila ada)
   dan model linear / Random Forest dari models.json.
   Hasil dikembalikan dari skala log10: harga = 10 ** prediksi. */
"use strict";

let FEATURE_COLUMNS = [];
let MODELS = null;

const TYPO_MAP = { maxda: "mazda", porcshce: "porsche", toyouta: "toyota", vokswagen: "volkswagen", vw: "volkswagen" };
const DOOR_MAP = { two: 2, four: 4 };
const CYL_MAP = { two: 2, three: 3, four: 4, five: 5, six: 6, eight: 8, twelve: 12 };
const FUEL_MAP = { gas: 0, diesel: 1 };
const ASP_MAP = { std: 0, turbo: 1 };
const ENGLOC_MAP = { front: 0, rear: 1 };
const LOG_COLS = ["enginesize", "horsepower", "wheelbase"];

async function loadModels(featureColumns) {
  FEATURE_COLUMNS = featureColumns;
  const r = await fetch("models.json");
  if (!r.ok) throw new Error("models.json " + r.status);
  MODELS = await r.json();
}

function cleanBrand(value) {
  const brand = String(value).split(" ")[0].toLowerCase();
  return TYPO_MAP[brand] || brand;
}

/* Satu baris input mentah -> vektor 59 fitur sesuai FEATURE_COLUMNS. */
function encodeRow(raw) {
  const num = {
    symboling: raw.symboling,
    fueltype: FUEL_MAP[raw.fueltype],
    aspiration: ASP_MAP[raw.aspiration],
    doornumber: DOOR_MAP[raw.doornumber],
    enginelocation: ENGLOC_MAP[raw.enginelocation],
    wheelbase: raw.wheelbase,
    carlength: raw.carlength,
    carwidth: raw.carwidth,
    carheight: raw.carheight,
    curbweight: raw.curbweight,
    cylindernumber: CYL_MAP[raw.cylindernumber],
    enginesize: raw.enginesize,
    boreratio: raw.boreratio,
    stroke: raw.stroke,
    compressionratio: raw.compressionratio,
    horsepower: raw.horsepower,
    peakrpm: raw.peakrpm,
    citympg: raw.citympg,
    highwaympg: raw.highwaympg,
  };
  for (const col of LOG_COLS) num[col] = num[col] > 0 ? Math.log10(num[col]) : NaN;
  const cats = {
    brand: cleanBrand(raw.CarName),
    carbody: raw.carbody,
    drivewheel: raw.drivewheel,
    enginetype: raw.enginetype,
    fuelsystem: raw.fuelsystem,
  };
  return FEATURE_COLUMNS.map((col) => {
    if (col in num) return num[col];
    const i = col.indexOf("_");
    const prefix = col.slice(0, i), value = col.slice(i + 1);
    return cats[prefix] === value ? 1 : 0;
  });
}

function predictTree(tree, x) {
  let node = 0;
  while (tree.children_left[node] !== -1) {
    // scikit-learn membandingkan fitur sebagai float32 saat traversal pohon.
    node = Math.fround(x[tree.feature[node]]) <= tree.threshold[node]
      ? tree.children_left[node]
      : tree.children_right[node];
  }
  return tree.value[node];
}

function predictModel(entry, x59) {
  let x = x59;
  if (entry.scaler_mean) {
    x = x59.map((v, i) => (v - entry.scaler_mean[i]) / entry.scaler_scale[i]);
  }
  const idx = entry.features.map((f) => FEATURE_COLUMNS.indexOf(f));
  const feats = idx.map((i) => x[i]);
  if (entry.type === "linear") {
    let s = entry.intercept;
    for (let i = 0; i < feats.length; i++) s += entry.coef[i] * feats[i];
    return s;
  }
  let s = 0;
  for (const tree of entry.trees) s += predictTree(tree, feats);
  return s / entry.trees.length;
}

/* Bentuk hasil sama seperti POST /predict di backend. */
function predictAll(raw) {
  const x = encodeRow(raw);
  const prediksi = METRICS.models.map((meta) => ({
    key: meta.key,
    label: meta.label,
    skenario: meta.skenario,
    estimator: meta.estimator,
    n_fitur: meta.n_fitur,
    r2: meta.r2,
    mae: meta.mae,
    rmse: meta.rmse,
    harga_usd: Math.round(Math.pow(10, predictModel(MODELS[meta.key], x)) * 100) / 100,
  }));
  const best = prediksi.reduce((a, b) => (b.r2 > a.r2 ? b : a));
  return {
    input: raw,
    prediksi,
    terbaik: best.key,
    catatan: "Harga dalam USD nominal dataset CarPrice (mobil era 1970-80an), bukan harga pasar sekarang.",
  };
}
