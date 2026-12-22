"""Backend prediksi harga mobil (CarPrice) - FastAPI."""
import sys, importlib, json, os, warnings
from typing import Any, Dict, List
import numpy as np

# Compatibilitas pickle yang dibuat dengan NumPy 2.x
if "numpy._core" not in sys.modules:
    try:
        sys.modules["numpy._core"] = np.core
        for sub in ["multiarray", "numeric", "numerictypes", "umath", "_multiarray_umath", "_methods", "_exceptions", "_ufunc", "_string_helpers", "_type_aliases", "_dtype", "_shape", "fromnumeric", "function_base"]:
            try: sys.modules["numpy._core." + sub] = importlib.import_module("numpy.core." + sub)
            except Exception: pass
    except Exception: pass
warnings.filterwarnings("ignore")
import joblib
import pandas as pd
try:
    from fastapi import FastAPI, HTTPException
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel
    HAS_FASTAPI = True
except ImportError:  # Streamlit Cloud: hanya butuh bagian prediksi, tidak ada FastAPI
    HAS_FASTAPI = False
from sklearn.preprocessing import StandardScaler

BASE_DIR=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR=os.path.join(BASE_DIR,"models","semua_10_model")
FRONTEND_DIR=os.path.join(BASE_DIR,"frontend")
DATA_CSV=os.path.join(BASE_DIR,"data","CarPrice_Assignment.csv")
with open(os.path.join(BASE_DIR,"models","metrics.json"),encoding="utf-8") as f: METRICS=json.load(f)
with open(os.path.join(BASE_DIR,"models","feature_columns.json"),encoding="utf-8") as f: FEATURE_COLUMNS=json.load(f)
LOG_COLS=["enginesize","horsepower","wheelbase","price"]
OHE_COLS=["brand","carbody","drivewheel","enginetype","fuelsystem"]
TYPO_MAP={"maxda":"mazda","porcshce":"porsche","toyouta":"toyota","vokswagen":"volkswagen","vw":"volkswagen"}
DOOR_MAP={"two":2,"four":4}; CYL_MAP={"two":2,"three":3,"four":4,"five":5,"six":6,"eight":8,"twelve":12}
FUEL_MAP={"gas":0,"diesel":1}; ASP_MAP={"std":0,"turbo":1}; ENGLOC_MAP={"front":0,"rear":1}

def clean_brand(value:Any)->str:
    brand=str(value).split(" ")[0].lower()
    return TYPO_MAP.get(brand,brand)

def encode_frame(df:pd.DataFrame)->pd.DataFrame:
    df=df.copy(); df["doornumber"]=df["doornumber"].map(DOOR_MAP); df["cylindernumber"]=df["cylindernumber"].map(CYL_MAP); df["fueltype"]=df["fueltype"].map(FUEL_MAP); df["aspiration"]=df["aspiration"].map(ASP_MAP); df["enginelocation"]=df["enginelocation"].map(ENGLOC_MAP)
    df["brand"]=df["CarName"].apply(clean_brand); df=df.drop(["car_ID","CarName"],axis=1); out=pd.get_dummies(df,columns=OHE_COLS,drop_first=True,dtype=int)
    for col in LOG_COLS:
        if col in out: out[col]=np.log10(out[col].where(out[col]>0))
    return out

TRAIN_RAW=pd.read_csv(DATA_CSV)
OPTIONS={}
for col in ["fueltype","aspiration","doornumber","carbody","drivewheel","enginelocation","enginetype","cylindernumber","fuelsystem"]: OPTIONS[col]=sorted(TRAIN_RAW[col].astype(str).unique().tolist())
OPTIONS["brand"]=sorted(TRAIN_RAW["CarName"].apply(clean_brand).unique().tolist())
NUM_FIELDS={"symboling":0,"wheelbase":98.4,"carlength":176.2,"carwidth":65.6,"carheight":52.0,"curbweight":2540,"enginesize":146,"boreratio":3.62,"stroke":3.5,"compressionratio":9.3,"horsepower":116,"peakrpm":4800,"citympg":24,"highwaympg":30}
MODEL_CACHE={}

def get_model(key:str):
    if key not in MODEL_CACHE:
        path=os.path.join(MODELS_DIR,key+".pkl")
        if not os.path.exists(path): raise KeyError(key)
        MODEL_CACHE[key]=joblib.load(path)
    return MODEL_CACHE[key]

def predict_all(raw:Dict[str,Any])->List[Dict[str,Any]]:
    row=dict(raw); row["car_ID"]=-1; row["price"]=np.nan; encoded=encode_frame(pd.concat([TRAIN_RAW,pd.DataFrame([row])],ignore_index=True)); x=encoded.iloc[[-1]].drop(columns=["price"]).reindex(columns=FEATURE_COLUMNS); out=[]
    for meta in METRICS["models"]:
        b=get_model(meta["key"]); feats=b["features"]
        if b["scaler"] is not None: xmod=pd.DataFrame(b["scaler"].transform(x[FEATURE_COLUMNS]),columns=FEATURE_COLUMNS,index=x.index)[feats]
        else: xmod=x[feats]
        out.append({"key":meta["key"],"label":meta["label"],"skenario":meta["skenario"],"estimator":meta["estimator"],"n_fitur":meta["n_fitur"],"r2":meta["r2"],"mae":meta["mae"],"rmse":meta["rmse"],"harga_usd":round(float(10**b["model"].predict(xmod)[0]),2)})
    return out

if HAS_FASTAPI:
  class CarInput(BaseModel):
      CarName:str="toyota corolla"; symboling:int=0; fueltype:str="gas"; aspiration:str="std"; doornumber:str="four"; carbody:str="sedan"; drivewheel:str="fwd"; enginelocation:str="front"; wheelbase:float=98.4; carlength:float=176.2; carwidth:float=65.6; carheight:float=52.0; curbweight:int=2540; enginetype:str="ohc"; cylindernumber:str="four"; enginesize:int=146; fuelsystem:str="mpfi"; boreratio:float=3.62; stroke:float=3.5; compressionratio:float=9.3; horsepower:int=116; peakrpm:int=4800; citympg:int=24; highwaympg:int=30

def _skew_status(v:float)->str:
    a=abs(v)
    if a>1.0: return "Sangat miring"
    if a>0.5: return "Miring sedang"
    return "Simetris"

# EDA overview: missing/duplicates plus numeric skew before and after training transforms.
def build_eda():
    raw=TRAIN_RAW; numeric=raw.select_dtypes(include=[np.number]); log_cols=set(LOG_COLS)
    logged=numeric.astype(float).copy()
    for col in log_cols:
        if col in logged: logged[col]=np.log10(logged[col])
    scaled=(logged-logged.mean())/logged.std(ddof=0)
    raw_clean=raw.copy(); raw_clean["doornumber"]=raw_clean["doornumber"].map(DOOR_MAP); raw_clean["cylindernumber"]=raw_clean["cylindernumber"].map(CYL_MAP)
    num_encoded=raw_clean.select_dtypes(include=[np.number])
    skew=[]
    for col in numeric.columns:
        before=float(numeric[col].skew()); after_log=float(logged[col].skew())
        before_enc=float(num_encoded[col].skew()) if col in num_encoded else before
        skew.append({"feature":col,"before":before,"after_log":after_log,"after_standard":float(scaled[col].skew()),"transformed":col in log_cols,"status":_skew_status(before),
                     "before_encoded":before_enc,"status_encoded":_skew_status(before_enc),
                     "hist":[float(x) for x in numeric[col].dropna().astype(float).tolist()],
                     "hist_log":[float(x) for x in logged[col].dropna().astype(float).tolist()] if col in log_cols else None})
    missing=int(raw.isna().sum().sum()); duplicates=int(raw.duplicated().sum())
    return {"summary":{"rows":int(len(raw)),"columns":int(raw.shape[1]),"missing":missing,"duplicates":duplicates},"quality":[{"tahap":"Data mentah","rows":int(len(raw)),"missing":missing,"duplicates":duplicates,"note":"CarPrice_Assignment.csv sebelum preprocessing"},{"tahap":"Setelah encoding & transformasi","rows":int(len(raw)),"missing":int(encode_frame(raw).isna().sum().sum()),"duplicates":int(encode_frame(raw).duplicated().sum()),"note":"Target log10 dan fitur kategorikal one-hot; ID/nama dikeluarkan"}],"skewness":skew,"transform_note":"Empat kolom numerik pada model (enginesize, horsepower, wheelbase, price) memakai log10; lalu StandardScaler untuk model yang memerlukan. StandardScaler tidak mengubah skewness karena transformasi affine; angka sesudah normalisasi mengikuti nilai sesudah log10."}

if HAS_FASTAPI:
    app=FastAPI(title="Prediksi Harga Mobil",version="1.0.0")
    @app.get("/health")
    def health()->Dict[str,Any]: return {"status":"ok","mode":"model","n_model":len(METRICS["models"]),"dimuat":sorted(MODEL_CACHE.keys())}
    @app.get("/models")
    def models()->Dict[str,Any]: return METRICS
    @app.get("/options")
    def options()->Dict[str,Any]: return {"kategorikal":OPTIONS,"numerik_default":NUM_FIELDS}
    @app.get("/eda")
    def eda()->Dict[str,Any]: return build_eda()
    @app.get("/contoh")
    def contoh()->Dict[str,Any]:
        import random
        row=TRAIN_RAW.sample(1,random_state=random.randint(0,10000)).iloc[0]; name=str(row["CarName"]).split(); out={k:row[k].item() if hasattr(row[k],"item") else row[k] for k in TRAIN_RAW.columns if k not in ("price","car_ID","CarName")}; out["brand"]=name[0].lower(); out["model"]=" ".join(name[1:]); return out
    @app.post("/predict")
    def predict(payload:CarInput)->Dict[str,Any]:
        raw=payload.model_dump()
        for col,allowed in OPTIONS.items():
            if col!="brand" and raw[col] not in allowed: raise HTTPException(400,f"Nilai '{col}' tidak dikenal: {raw[col]}. Pilihan: {allowed}")
        result=predict_all(raw); best=max(result,key=lambda r:r["r2"]); return {"input":raw,"prediksi":result,"terbaik":best["key"],"catatan":"Harga dalam USD nominal dataset CarPrice (mobil era 1970-80an), bukan harga pasar sekarang."}
    app.mount("/static",StaticFiles(directory=os.path.join(os.path.dirname(os.path.abspath(__file__)),"static")),name="static")
    app.mount("/",StaticFiles(directory=FRONTEND_DIR,html=True),name="frontend")
