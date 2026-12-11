import io, zipfile, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Smart Energy Analytics", page_icon="⚡", layout="wide")
URL = "https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip"
TARGET = "Appliances"

st.markdown("""
<style>
.block-container{padding-top:1.5rem}
[data-testid="stMetric"]{background:rgba(120,120,120,.08);padding:14px;border-radius:12px}
.hero{padding:22px;border-radius:14px;background:linear-gradient(110deg,#102a43,#176b87);color:white}
.hero h1{color:white;margin:0}.hero p{color:#e4f1f5;margin:6px 0 0}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    req = urllib.request.Request(URL, headers={"User-Agent":"Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        zdata = r.read()
    with zipfile.ZipFile(io.BytesIO(zdata)) as z:
        csv = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        with z.open(csv) as f:
            d = pd.read_csv(f)
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d[TARGET] = pd.to_numeric(d[TARGET], errors="coerce")
    d = d.dropna(subset=["date", TARGET]).sort_values("date").reset_index(drop=True)
    d["hour"] = d.date.dt.hour
    d["day_of_week"] = d.date.dt.dayofweek
    d["month"] = d.date.dt.month
    d["is_weekend"] = (d.day_of_week >= 5).astype(int)
    d["hour_sin"] = np.sin(2*np.pi*d.hour/24)
    d["hour_cos"] = np.cos(2*np.pi*d.hour/24)
    d["weekday_sin"] = np.sin(2*np.pi*d.day_of_week/7)
    d["weekday_cos"] = np.cos(2*np.pi*d.day_of_week/7)
    return d

@st.cache_resource
def models(d):
    excluded = {TARGET, "date", "rv1", "rv2"}
    feats = [c for c in d.select_dtypes(include=np.number).columns if c not in excluded]
    X = d[feats].replace([np.inf,-np.inf], np.nan)
    y = d[TARGET]
    ok = X.notna().all(axis=1) & y.notna()
    X, y = X.loc[ok], y.loc[ok]
    split = int(len(X)*.8)
    Xtr, Xte, ytr, yte = X.iloc[:split], X.iloc[split:], y.iloc[:split], y.iloc[split:]
    lr = LinearRegression().fit(Xtr,ytr)
    rf = RandomForestRegressor(n_estimators=120,max_depth=18,min_samples_leaf=2,
                               random_state=42,n_jobs=-1).fit(Xtr,ytr)
    preds = {"Linear Regression":lr.predict(Xte),"Random Forest":rf.predict(Xte)}
    rows=[]
    for name,p in preds.items():
        rows.append({"Model":name,"MAE (Wh)":mean_absolute_error(yte,p),
                     "RMSE (Wh)":np.sqrt(mean_squared_error(yte,p)),"R²":r2_score(yte,p)})
    metric = pd.DataFrame(rows).sort_values("RMSE (Wh)")
    bestname = metric.iloc[0]["Model"]
    best = rf if bestname=="Random Forest" else lr
    result = pd.DataFrame({"Waktu":d.loc[yte.index,"date"].values,
                           "Aktual (Wh)":yte.values,"Prediksi (Wh)":preds[bestname]})
    return feats, metric, result, best, Xtr, ytr

st.markdown('<div class="hero"><h1>⚡ Smart Energy Analytics Dashboard</h1><p>Business intelligence dan prediksi konsumsi energi peralatan rumah tangga</p></div>',unsafe_allow_html=True)
st.sidebar.title("Navigasi")
page = st.sidebar.radio("Pilih halaman",["Overview","Descriptive Analytics","Diagnostic Analytics","Predictive Analytics","Simulasi Prediksi","Tentang Dataset"])
uploaded = st.sidebar.file_uploader("Opsional: unggah CSV dataset",type=["csv"])

try:
    if uploaded:
        raw = pd.read_csv(uploaded)
        raw["date"] = pd.to_datetime(raw["date"],errors="coerce")
        raw["Appliances"] = pd.to_numeric(raw["Appliances"],errors="coerce")
        d = raw.dropna(subset=["date","Appliances"]).sort_values("date").reset_index(drop=True)
        d["hour"]=d.date.dt.hour; d["day_of_week"]=d.date.dt.dayofweek; d["month"]=d.date.dt.month
        d["is_weekend"]=(d.day_of_week>=5).astype(int)
        d["hour_sin"]=np.sin(2*np.pi*d.hour/24); d["hour_cos"]=np.cos(2*np.pi*d.hour/24)
        d["weekday_sin"]=np.sin(2*np.pi*d.day_of_week/7); d["weekday_cos"]=np.cos(2*np.pi*d.day_of_week/7)
    else:
        d=load_data()
except Exception as e:
    st.error(f"Dataset tidak berhasil dimuat: {e}")
    st.markdown("[Unduh dataset resmi dari UCI](https://archive.ics.uci.edu/dataset/374/appliances-energy-prediction), lalu unggah CSV melalui sidebar.")
    st.stop()

if d.empty:
    st.error("Tidak ada data valid untuk dianalisis."); st.stop()

with st.sidebar:
    st.caption(f"{len(d):,} observasi tersedia")
    dates=st.date_input("Filter tanggal",value=(d.date.min().date(),d.date.max().date()),
                        min_value=d.date.min().date(),max_value=d.date.max().date())
if isinstance(dates,tuple) and len(dates)==2:
    v=d[(d.date.dt.date>=dates[0])&(d.date.dt.date<=dates[1])].copy()
else: v=d.copy()
if v.empty:
    st.warning("Tidak ada data pada periode tersebut."); st.stop()

def fmt(x): return f"{x:,.1f}".replace(",","X").replace(".",",").replace("X",".")

if page=="Overview":
    st.subheader("Ringkasan Eksekutif")
    a,b,c,e=st.columns(4)
    a.metric("Jumlah observasi",f"{len(v):,}")
    b.metric("Rata-rata energi",f"{fmt(v[TARGET].mean())} Wh")
    c.metric("Total energi",f"{fmt(v[TARGET].sum()/1000)} kWh")
    e.metric("Konsumsi tertinggi",f"{fmt(v[TARGET].max())} Wh")
    daily=v.set_index("date")[TARGET].resample("D").mean().reset_index()
    col1,col2=st.columns(2)
    with col1:
        st.plotly_chart(px.line(daily,x="date",y=TARGET,title="Rata-rata konsumsi energi per hari",
                                labels={"date":"Tanggal",TARGET:"Energi (Wh)"}),use_container_width=True)
    with col2:
        h=v.groupby("hour",as_index=False)[TARGET].mean()
        st.plotly_chart(px.bar(h,x="hour",y=TARGET,title="Rata-rata konsumsi menurut jam",
                               labels={"hour":"Jam",TARGET:"Energi (Wh)"}),use_container_width=True)
    st.info("Gunakan filter tanggal untuk mengeksplorasi perubahan pola konsumsi. Nilai KPI mengikuti periode yang dipilih.")

elif page=="Descriptive Analytics":
    st.subheader("Descriptive Analytics")
    a,b,c=st.columns(3)
    a.metric("Median",f"{fmt(v[TARGET].median())} Wh")
    b.metric("Standar deviasi",f"{fmt(v[TARGET].std())} Wh")
    c.metric("Jumlah variabel",str(len(v.columns)))
    x,y=st.columns(2)
    with x: st.plotly_chart(px.histogram(v,x=TARGET,nbins=35,marginal="box",title="Distribusi konsumsi energi"),use_container_width=True)
    with y: st.plotly_chart(px.box(v,x="day_of_week",y=TARGET,title="Sebaran konsumsi berdasarkan hari"),use_container_width=True)
    st.markdown("**Statistik deskriptif**")
    st.dataframe(v.select_dtypes("number").describe().T,use_container_width=True)
    st.markdown("**Pratinjau data**")
    st.dataframe(v.head(30),use_container_width=True)
    st.download_button("Unduh data terfilter CSV",v.to_csv(index=False).encode(), "energy_filtered.csv","text/csv")

elif page=="Diagnostic Analytics":
    st.subheader("Diagnostic Analytics")
    st.caption("Korelasi menunjukkan hubungan statistik, bukan bukti sebab-akibat.")
    corr=v.select_dtypes("number").corr()
    s=corr[TARGET].drop(TARGET).sort_values()
    chosen=pd.concat([s.head(7),s.tail(7)]).drop_duplicates()
    st.plotly_chart(px.bar(x=chosen.values,y=chosen.index,orientation="h",
                           title="Korelasi variabel dengan konsumsi energi",
                           labels={"x":"Korelasi Pearson","y":"Variabel"}),use_container_width=True)
    c1,c2=st.columns(2)
    candidates=[x for x in ["T1","T2","T3","T_out","RH_1","RH_2","RH_out","Windspeed","lights"] if x in v]
    with c1:
        selected=st.selectbox("Pilih variabel",candidates)
        st.plotly_chart(px.scatter(v.sample(min(2500,len(v)),random_state=42),x=selected,y=TARGET,
                                   trendline="ols",title=f"{selected} dan konsumsi energi",opacity=.55),use_container_width=True)
    with c2:
        st.plotly_chart(px.imshow(corr,color_continuous_scale="RdBu_r",zmin=-1,zmax=1,
                                  title="Heatmap korelasi",aspect="auto"),use_container_width=True)
    strongest=s.abs().idxmax()
    st.info(f"Variabel dengan korelasi absolut terbesar pada data terpilih adalah **{strongest}** (r = {s[strongest]:.3f}). Interpretasikan sebagai keterkaitan, bukan penyebab langsung.")

elif page=="Predictive Analytics":
    st.subheader("Predictive Analytics")
    st.write("Data dibagi secara kronologis: 80% bagian awal untuk pelatihan dan 20% bagian akhir untuk pengujian.")
    with st.spinner("Melatih model..."):
        feats,metric,res,best,Xtr,ytr=models(d)
    st.dataframe(metric.style.format({"MAE (Wh)":"{:.2f}","RMSE (Wh)":"{:.2f}","R²":"{:.3f}"}),use_container_width=True)
    st.success(f"Model terbaik berdasarkan RMSE: **{metric.iloc[0]['Model']}**")
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=res.Waktu,y=res["Aktual (Wh)"],name="Aktual",mode="lines"))
    fig.add_trace(go.Scatter(x=res.Waktu,y=res["Prediksi (Wh)"],name="Prediksi",mode="lines"))
    fig.update_layout(title="Aktual dibanding prediksi pada data testing",xaxis_title="Waktu",yaxis_title="Energi (Wh)",height=430)
    st.plotly_chart(fig,use_container_width=True)
    st.plotly_chart(px.scatter(res,x="Aktual (Wh)",y="Prediksi (Wh)",title="Plot aktual vs prediksi",opacity=.5),use_container_width=True)
    st.download_button("Unduh hasil prediksi CSV",res.to_csv(index=False).encode(),"prediction_results.csv","text/csv")
    st.caption("Metrik dihitung saat aplikasi berjalan. R² bukan persentase akurasi klasifikasi.")

elif page=="Simulasi Prediksi":
    st.subheader("Simulasi Prediksi")
    st.write("Masukkan nilai fitur lingkungan dan waktu untuk memperoleh estimasi konsumsi energi.")
    with st.spinner("Menyiapkan model..."):
        feats,metric,res,best,Xtr,ytr=models(d)
    med=Xtr.median()
    values={}
    cols=st.columns(3)
    for i,f in enumerate(feats):
        with cols[i%3]:
            if f in ["hour","day_of_week","month","is_weekend"]:
                values[f]=st.number_input(f,value=int(med[f]),step=1,key=f"input_{f}")
            else:
                values[f]=st.number_input(f,value=float(med[f]),format="%.2f",key=f"input_{f}")
    if st.button("Hitung estimasi",type="primary"):
        pred=float(best.predict(pd.DataFrame([values],columns=feats))[0])
        st.metric("Estimasi energi per interval 10 menit",f"{fmt(max(0,pred))} Wh")
        st.caption(f"Model: {metric.iloc[0]['Model']}. Ini estimasi model, bukan pengukuran meter listrik.")
        if pred>ytr.quantile(.75): st.warning("Estimasi termasuk kelompok 25% nilai tertinggi pada data training.")
        else: st.info("Estimasi berada di bawah batas kuartil ke-75 data training.")

else:
    st.subheader("Tentang Proyek dan Dataset")
    st.markdown("""
**Tujuan:** memahami pola konsumsi energi peralatan rumah tangga dan memprediksi konsumsi berdasarkan kondisi lingkungan.

**Sumber:** Candanedo (2017), *Appliances Energy Prediction*, UCI Machine Learning Repository.  
[Dataset dan dokumentasi resmi](https://archive.ics.uci.edu/dataset/374/appliances-energy-prediction) · [DOI: 10.24432/C5VC8G](https://doi.org/10.24432/C5VC8G)

**Metode:** statistik deskriptif, korelasi Pearson, Linear Regression, Random Forest Regressor.  
**Evaluasi:** MAE, RMSE, dan R² dengan pembagian data kronologis.  
**Lisensi:** CC BY 4.0.

**Batasan:** data berasal dari satu rumah di Belgia, sehingga hasilnya tidak otomatis mewakili rumah tangga di Indonesia. Korelasi tidak membuktikan kausalitas.
""")

st.divider()
st.caption("Smart Energy Analytics Dashboard · UAS Kecerdasan dan Analisa Bisnis · UCI Appliances Energy Prediction")
