import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(
    page_title="Superstore Sales Analytics & Profit Predictor",
    page_icon="📊",
    layout="wide",
)

FEATURES = ["Category", "Sub-Category", "Region", "Segment", "Ship Mode", "Sales", "Quantity", "Discount"]
REPO_URL = "https://github.com/iiijul/streamlit_app"


@st.cache_data
def load_data():
    df = pd.read_csv("data/superstore.csv", encoding="latin1")
    df["Order Date"] = pd.to_datetime(df["Order Date"])
    df["Ship Date"] = pd.to_datetime(df["Ship Date"])
    df["Year"] = df["Order Date"].dt.year
    df["YearMonth"] = df["Order Date"].dt.to_period("M").astype(str)
    df["Shipping Days"] = (df["Ship Date"] - df["Order Date"]).dt.days
    df["Profit Margin (%)"] = (df["Profit"] / df["Sales"]) * 100
    return df


@st.cache_resource
def load_or_train_model(df):
    model_path = "models/profit_model.joblib"
    if os.path.exists(model_path):
        try:
            return joblib.load(model_path)
        except Exception:
            pass

    cat_cols = ["Category", "Sub-Category", "Region", "Segment", "Ship Mode"]
    num_cols = ["Sales", "Quantity", "Discount"]
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )
    pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=120, max_depth=14, min_samples_leaf=3, random_state=42, n_jobs=-1
        )),
    ])
    X = df[FEATURES]
    y_margin = df["Profit"] / df["Sales"]
    pipe.fit(X, y_margin)
    return pipe


df = load_data()
model = load_or_train_model(df)

# --- SIDEBAR FILTERS ---
st.sidebar.header("🔎 Filter Dashboard")
st.sidebar.caption("Filter ini berlaku untuk Tab 2 (Dashboard Analitik) dan Tab 4 (Eksplorasi Data).")
years = sorted(df["Year"].unique())
selected_years = st.sidebar.multiselect("Tahun", years, default=years)

regions = sorted(df["Region"].unique())
selected_regions = st.sidebar.multiselect("Region", regions, default=regions)

categories = sorted(df["Category"].unique())
selected_categories = st.sidebar.multiselect("Category", categories, default=categories)

segments = sorted(df["Segment"].unique())
selected_segments = st.sidebar.multiselect("Segment", segments, default=segments)

filtered_df = df[
    (df["Year"].isin(selected_years))
    & (df["Region"].isin(selected_regions))
    & (df["Category"].isin(selected_categories))
    & (df["Segment"].isin(selected_segments))
]

st.sidebar.divider()
st.sidebar.link_button("📂 Lihat Repository GitHub", REPO_URL, use_container_width=True)

# --- HEADER ---
st.title("📊 Superstore Sales Analytics & Profit Predictor")
st.caption(
    "End-to-end Data Analytics & Machine Learning dari Kaggle Superstore Sales — "
    "dikerjakan di Google Colab, disimpan di GitHub, dan di-deploy otomatis ke Streamlit."
)

tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 1. Ringkasan & EDA",
    "📈 2. Dashboard Analitik",
    "🤖 3. Modeling & Simulator",
    "📋 4. Data & Cara Replikasi",
])

# ==================== TAB 1: RINGKASAN & EDA ====================
with tab1:
    st.subheader("1. Gambaran Dataset & Kualitas Data")
    st.write(
        "Dataset **Sample Superstore** dari Kaggle (`vivek468/superstore-dataset-final`) berisi catatan "
        "transaksi penjualan retail di Amerika Serikat selama 4 tahun (**2014–2017**). "
        "Sebelum membangun dashboard dan model prediksi, dilakukan tahap *Exploratory Data Analysis (EDA)* di Google Colab."
    )

    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Jumlah Baris", f"{df.shape[0]:,}")
    q2.metric("Jumlah Kolom", f"{df.shape[1]}")
    q3.metric("Missing Values", f"{int(df.isna().sum().sum())}")
    q4.metric("Data Duplikat", f"{int(df.duplicated().sum())}")

    st.divider()
    st.subheader("2. Temuan Utama (Key Insights) dari EDA")
    st.markdown(
        """
        - **Performa Keseluruhan:** Total penjualan mencapai **$2,30 juta** dengan total profit **$286,4 ribu** (margin rata-rata **12,47%** dari 5.009 pesanan).
        - **Anomali Kategori *Furniture*:** Penjualan *Furniture* ($742K) lebih tinggi daripada *Office Supplies* ($719K), tetapi margin profitnya sangat tipis (**2,49%**) dibanding *Technology* (**17,40%**) dan *Office Supplies* (**17,04%**).
        - **Produk yang Merugi:** Sub-kategori **Tables (-$17,7K)**, **Bookcases (-$3,5K)**, dan **Supplies (-$1,2K)** menyumbang kerugian terbesar. Sebaliknya, **Copiers**, **Phones**, dan **Accessories** menjadi motor profit utama.
        - **Efek Diskon Tinggi:** Diskon mulai dari **30% ke atas** secara konsisten menggerus margin hingga menyebabkan rata-rata profit menjadi negatif.
        - **Pola Musiman:** Penjualan melonjak tajam setiap kuartal ke-4 (September–Desember).
        """
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Ringkasan Performa per Category**")
        cat_tbl = df.groupby("Category", as_index=False).agg(
            Sales=("Sales", "sum"),
            Profit=("Profit", "sum"),
            Orders=("Order ID", "nunique"),
            Avg_Discount=("Discount", "mean"),
        )
        cat_tbl["Margin (%)"] = (cat_tbl["Profit"] / cat_tbl["Sales"]) * 100
        cat_tbl["Avg_Discount"] = cat_tbl["Avg_Discount"] * 100
        st.dataframe(
            cat_tbl.rename(columns={"Avg_Discount": "Rata-rata Diskon (%)"}).style.format({
                "Sales": "${:,.0f}",
                "Profit": "${:,.0f}",
                "Rata-rata Diskon (%)": "{:.1f}%",
                "Margin (%)": "{:.2f}%",
            }),
            use_container_width=True,
            hide_index=True,
        )

    with col_b:
        st.markdown("**5 Sub-Category dengan Profit Terendah (Perlu Evaluasi)**")
        sub_low = df.groupby("Sub-Category", as_index=False)[["Sales", "Profit"]].sum().sort_values("Profit").head(5)
        sub_low["Margin (%)"] = (sub_low["Profit"] / sub_low["Sales"]) * 100
        st.dataframe(
            sub_low.style.format({"Sales": "${:,.0f}", "Profit": "${:,.0f}", "Margin (%)": "{:.2f}%"}),
            use_container_width=True,
            hide_index=True,
        )

    with st.expander("💻 Lihat Kode: Download Kaggle & EDA di Google Colab"):
        st.code(
            '''import os, shutil, kagglehub
import pandas as pd

# 1. Download dataset publik dari Kaggle tanpa perlu upload kaggle.json
path = kagglehub.dataset_download("vivek468/superstore-dataset-final")
csv_file = [f for f in os.listdir(path) if f.endswith(".csv")][0]
os.makedirs("data", exist_ok=True)
shutil.copy(os.path.join(path, csv_file), "data/superstore.csv")

# 2. Load & bersihkan tipe data
df = pd.read_csv("data/superstore.csv", encoding="latin1")
df["Order Date"] = pd.to_datetime(df["Order Date"])
df["YearMonth"] = df["Order Date"].dt.to_period("M").astype(str)
df["Profit Margin (%)"] = (df["Profit"] / df["Sales"]) * 100

# 3. Cek kualitas data & ringkasan per kategori
print("Missing:", df.isna().sum().sum(), "| Duplikat:", df.duplicated().sum())
print(df.groupby("Category")[["Sales", "Profit"]].sum())''',
            language="python",
        )

# ==================== TAB 2: DASHBOARD ANALITIK ====================
with tab2:
    if filtered_df.empty:
        st.warning("Tidak ada data yang cocok dengan filter di sidebar.")
    else:
        total_sales = filtered_df["Sales"].sum()
        total_profit = filtered_df["Profit"].sum()
        margin = (total_profit / total_sales * 100) if total_sales > 0 else 0.0
        total_orders = filtered_df["Order ID"].nunique()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Sales", f"${total_sales:,.0f}")
        c2.metric("Total Profit", f"${total_profit:,.0f}")
        c3.metric("Profit Margin", f"{margin:.2f}%")
        c4.metric("Total Orders", f"{total_orders:,}")

        st.divider()

        col_left, col_right = st.columns(2)
        with col_left:
            monthly = filtered_df.groupby("YearMonth", as_index=False)[["Sales", "Profit"]].sum()
            fig_trend = px.line(
                monthly, x="YearMonth", y=["Sales", "Profit"],
                title="Tren Penjualan & Profit Bulanan",
                labels={"value": "USD ($)", "YearMonth": "Bulan", "variable": "Metrik"},
            )
            fig_trend.update_layout(hovermode="x unified")
            st.plotly_chart(fig_trend, use_container_width=True)

        with col_right:
            sub_df = filtered_df.groupby("Sub-Category", as_index=False)[["Sales", "Profit"]].sum().sort_values("Profit")
            sub_df["Status"] = sub_df["Profit"].apply(lambda x: "Untung" if x >= 0 else "Rugi")
            fig_sub = px.bar(
                sub_df, x="Profit", y="Sub-Category", orientation="h",
                color="Status", color_discrete_map={"Untung": "#2E86AB", "Rugi": "#E74C3C"},
                title="Total Profit per Sub-Category",
                hover_data={"Sales": ":,.2f", "Profit": ":,.2f"},
            )
            st.plotly_chart(fig_sub, use_container_width=True)

        col_left2, col_right2 = st.columns(2)
        with col_left2:
            disc_df = filtered_df.groupby("Discount", as_index=False).agg(
                Avg_Profit=("Profit", "mean"), Orders=("Order ID", "count")
            )
            fig_disc = px.bar(
                disc_df, x="Discount", y="Avg_Profit", text_auto=".1f",
                color="Avg_Profit", color_continuous_scale="RdYlGn",
                title="Rata-rata Profit Berdasarkan Tingkat Diskon",
                labels={"Discount": "Diskon (0.2 = 20%)", "Avg_Profit": "Rata-rata Profit ($)"},
            )
            st.plotly_chart(fig_disc, use_container_width=True)

        with col_right2:
            reg_df = filtered_df.groupby("Region", as_index=False)[["Sales", "Profit"]].sum()
            fig_reg = px.bar(
                reg_df, x="Region", y=["Sales", "Profit"], barmode="group",
                title="Perbandingan Sales & Profit per Region",
                labels={"value": "USD ($)", "variable": "Metrik"},
            )
            st.plotly_chart(fig_reg, use_container_width=True)

        with st.expander("💻 Lihat Kode: Visualisasi Interaktif Plotly"):
            st.code(
                '''import plotly.express as px

# Contoh grafik Profit per Sub-Category (Untung vs Rugi)
sub_df = df.groupby("Sub-Category", as_index=False)[["Sales", "Profit"]].sum().sort_values("Profit")
sub_df["Status"] = sub_df["Profit"].apply(lambda x: "Untung" if x >= 0 else "Rugi")
fig = px.bar(
    sub_df, x="Profit", y="Sub-Category", orientation="h",
    color="Status", color_discrete_map={"Untung": "#2E86AB", "Rugi": "#E74C3C"},
    title="Total Profit per Sub-Category"
)
fig.show()  # di Colab | di Streamlit gunakan st.plotly_chart(fig)''',
                language="python",
            )

# ==================== TAB 3: MODELING & SIMULATOR ====================
with tab3:
    st.subheader("1. Strategi & Evaluasi Model Machine Learning")
    st.write(
        "Karena nilai transaksi (*Sales*) memiliki rentang yang sangat lebar dan mengandung *outlier* besar, "
        "model **Random Forest Regressor** dilatih untuk memprediksi **Profit Margin (`Profit / Sales`)** terlebih dahulu, "
        "lalu merekonstruksi estimasi Profit dengan rumus `Profit = Sales × Prediksi Margin`. "
        "Pendekatan ini meningkatkan R² Profit dari **7,9%** menjadi **71,4%**."
    )

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("R² (Profit Margin)", "96.18%")
    e2.metric("R² (Profit $)", "71.37%")
    e3.metric("MAE (Rata-rata Error)", "$18.10")
    e4.metric("Akurasi Untung/Rugi", "94.65%")

    # Feature Importance dari model
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    importances = model.named_steps["regressor"].feature_importances_
    fi_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
    fi_df["Feature"] = fi_df["Feature"].str.replace("cat__", "").str.replace("num__", "")
    fi_top = fi_df.sort_values("Importance", ascending=True).tail(8)

    fig_fi = px.bar(
        fi_top, x="Importance", y="Feature", orientation="h",
        title="Top 8 Fitur Paling Berpengaruh Terhadap Profit Margin",
        color="Importance", color_continuous_scale="Blues",
    )
    st.plotly_chart(fig_fi, use_container_width=True)

    with st.expander("💻 Lihat Kode: Training & Menyimpan Model Random Forest"):
        st.code(
            '''import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

features = ["Category", "Sub-Category", "Region", "Segment", "Ship Mode", "Sales", "Quantity", "Discount"]
X = df[features]
y_margin = df["Profit"] / df["Sales"]
X_train, X_test, y_train, y_test = train_test_split(X, y_margin, test_size=0.2, random_state=42)

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), features[:5]),
    ("num", "passthrough", features[5:]),
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(n_estimators=120, max_depth=14, min_samples_leaf=3, random_state=42)),
])
model.fit(X_train, y_train)

# Simpan model terkompresi (~3.5 MB) agar ringan di GitHub
joblib.dump(model, "models/profit_model.joblib", compress=3)''',
            language="python",
        )

    st.divider()
    st.subheader("2. Simulator Prediksi Profit & Sensitivitas Diskon")
    st.write("Coba ubah kategori produk, nilai penjualan, dan slider diskon untuk melihat prediksi untung/rugi secara real-time:")

    col_in1, col_in2 = st.columns(2)
    with col_in1:
        in_category = st.selectbox("Category", sorted(df["Category"].unique()))
        valid_subs = sorted(df[df["Category"] == in_category]["Sub-Category"].unique())
        in_sub = st.selectbox("Sub-Category", valid_subs)
        in_region = st.selectbox("Region", sorted(df["Region"].unique()))
        in_segment = st.selectbox("Segment", sorted(df["Segment"].unique()))

    with col_in2:
        in_ship = st.selectbox("Ship Mode", sorted(df["Ship Mode"].unique()))
        in_sales = st.number_input("Nilai Penjualan / Sales ($)", min_value=1.0, max_value=25000.0, value=500.0, step=50.0)
        in_qty = st.slider("Quantity (Jumlah Barang)", min_value=1, max_value=14, value=3)
        in_discount_pct = st.slider("Diskon (%)", min_value=0, max_value=80, value=10, step=5)
        in_discount = in_discount_pct / 100.0

    input_df = pd.DataFrame([{
        "Category": in_category,
        "Sub-Category": in_sub,
        "Region": in_region,
        "Segment": in_segment,
        "Ship Mode": in_ship,
        "Sales": in_sales,
        "Quantity": in_qty,
        "Discount": in_discount,
    }])

    pred_margin = float(model.predict(input_df)[0])
    pred_profit = pred_margin * in_sales

    m1, m2, m3 = st.columns(3)
    m1.metric("Estimasi Profit", f"${pred_profit:,.2f}")
    m2.metric("Estimasi Profit Margin", f"{pred_margin * 100:.1f}%")
    if pred_profit >= 0:
        m3.success("✅ Status: **UNTUNG**")
    else:
        m3.error("⚠️ Status: **RUGI** (Pertimbangkan turunkan diskon)")

    disc_grid = np.arange(0, 0.85, 0.05)
    sim_rows = pd.DataFrame([{
        "Category": in_category,
        "Sub-Category": in_sub,
        "Region": in_region,
        "Segment": in_segment,
        "Ship Mode": in_ship,
        "Sales": in_sales,
        "Quantity": in_qty,
        "Discount": d,
    } for d in disc_grid])
    sim_margins = model.predict(sim_rows)
    sim_df = pd.DataFrame({
        "Diskon (%)": disc_grid * 100,
        "Prediksi Profit ($)": sim_margins * in_sales,
    })

    fig_sim = px.line(
        sim_df, x="Diskon (%)", y="Prediksi Profit ($)", markers=True,
        title=f"Simulasi Sensitivitas Diskon untuk {in_sub} (Sales: ${in_sales:,.0f})",
    )
    fig_sim.add_hline(y=0, line_dash="dash", line_color="red", annotation_text="Titik Impas ($0)")
    fig_sim.add_vline(x=in_discount_pct, line_dash="dot", line_color="green", annotation_text=f"Diskon Dipilih ({in_discount_pct}%)")
    st.plotly_chart(fig_sim, use_container_width=True)

# ==================== TAB 4: DATA & CARA REPLIKASI ====================
with tab4:
    st.subheader("📋 Data Transaksi Terfilter")
    st.write(f"Menampilkan **{len(filtered_df):,}** baris transaksi (maks. 500 baris di pratinjau tabel).")
    st.dataframe(filtered_df.head(500), use_container_width=True)

    csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Data Terfilter (CSV)",
        data=csv_bytes,
        file_name="superstore_filtered.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("🚀 Cara Menduplikasi Project Ini di Google Colab (Untuk Pemula)")
    st.markdown(
        """
        Project ini dirancang agar mudah diikuti dan diduplikasi dari nol menggunakan **Google Colab + GitHub + Streamlit Community Cloud**:
        1. **Siapkan Repo & Token GitHub:** Buat repository kosong di GitHub dan buat *Personal Access Token* (izin `Contents: Read and write` atau scope `repo`), lalu simpan di **Colab Secrets** dengan nama `GITHUB_TOKEN`.
        2. **Clone Repo di Colab:** Jalankan `git clone` dan masuk ke folder repo dengan `%cd nama_repo`.
        3. **Download Data & Jalankan EDA/Modeling:** Ikuti cuplikan kode di Tab 1–3 untuk mengunduh dataset Kaggle ke `data/superstore.csv` dan menyimpan model ke `models/profit_model.joblib`.
        4. **Tulis `app.py` & `requirements.txt`:** Gunakan magic command `%%writefile app.py` dan `%%writefile requirements.txt` di cell Colab.
        5. **Push ke GitHub & Deploy:** Jalankan `git add .`, `git commit`, dan `git push`, lalu hubungkan repo ke **[share.streamlit.io](https://share.streamlit.io)**.
        """
    )

    with st.expander("💻 Lihat Kode: Push dari Google Colab ke GitHub"):
        st.code(
            '''from google.colab import userdata

TOKEN = userdata.get("GITHUB_TOKEN")
USERNAME = "username_github_kamu"
REPO = "nama_repo_kamu"

# Clone repo (sekali di awal)
!git clone https://{TOKEN}@github.com/{USERNAME}/{REPO}.git
%cd {REPO}

# Setelah membuat data/, models/, app.py, dan requirements.txt:
!git config --global user.name "{USERNAME}"
!git config --global user.email "{USERNAME}@users.noreply.github.com"
!git add .
!git commit -m "Deploy Superstore Analytics & Profit Predictor"
!git branch -M main
!git push -u origin main''',
            language="python",
        )

    st.link_button("📂 Buka Source Code Lengkap di GitHub", REPO_URL)
