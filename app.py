import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(
    page_title="Superstore Sales Analytics & Profit Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

FEATURES = ["Category", "Sub-Category", "Region", "Segment", "Ship Mode", "Sales", "Quantity", "Discount"]
REPO_URL = "https://github.com/iiijul/streamlit_app"
FONT_STACK = "'Plus Jakarta Sans', 'Helvetica Neue', Helvetica, Arial, sans-serif"


# --- THEME PALETTE & CSS ---
def get_theme(dark_mode: bool) -> dict:
    if dark_mode:
        return {
            "bg": "#0B1120",
            "surface": "#111827",
            "surface_alt": "#1E293B",
            "sidebar_bg": "#0F172A",
            "border": "#1E293B",
            "text": "#F8FAFC",
            "muted": "#94A3B8",
            "accent": "#38BDF8",
            "accent_soft": "rgba(56, 189, 248, 0.16)",
            "profit": "#34D399",
            "profit_soft": "rgba(52, 211, 153, 0.15)",
            "loss": "#F87171",
            "loss_soft": "rgba(248, 113, 113, 0.14)",
            "grid": "rgba(148, 163, 184, 0.14)",
            "zero_line": "rgba(148, 163, 184, 0.45)",
            "hover_bg": "#1E293B",
            "plotly_template": "plotly_dark",
        }
    return {
        "bg": "#F8FAFC",
        "surface": "#FFFFFF",
        "surface_alt": "#F1F5F9",
        "sidebar_bg": "#FFFFFF",
        "border": "#E2E8F0",
        "text": "#0F172A",
        "muted": "#475569",
        "accent": "#2563EB",
        "accent_soft": "rgba(37, 99, 235, 0.12)",
        "profit": "#059669",
        "profit_soft": "rgba(5, 150, 105, 0.12)",
        "loss": "#DC2626",
        "loss_soft": "rgba(220, 38, 38, 0.10)",
        "grid": "rgba(15, 23, 42, 0.08)",
        "zero_line": "rgba(15, 23, 42, 0.35)",
        "hover_bg": "#FFFFFF",
        "plotly_template": "plotly_white",
    }


def inject_css(t: dict):
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"], .stApp, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {{
            font-family: {FONT_STACK} !important;
        }}
        code, pre, .stCode, [data-testid="stCode"] {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
        }}

        /* App & Sidebar Surfaces */
        .stApp, [data-testid="stAppViewContainer"] {{
            background-color: {t['bg']} !important;
            color: {t['text']} !important;
        }}
        [data-testid="stHeader"] {{
            background-color: {t['bg']} !important;
        }}
        [data-testid="stSidebar"] {{
            background-color: {t['sidebar_bg']} !important;
            border-right: 1px solid {t['border']} !important;
        }}
        [data-testid="stSidebar"] * {{
            color: {t['text']} !important;
        }}

        /* Typography */
        h1, h2, h3, h4, h5, h6 {{
            font-family: {FONT_STACK} !important;
            color: {t['text']} !important;
            letter-spacing: -0.02em;
        }}
        p, li, label, .stMarkdown, [data-testid="stWidgetLabel"] p {{
            color: {t['text']} !important;
        }}
        [data-testid="stCaptionContainer"] p, .stCaption {{
            color: {t['muted']} !important;
        }}

        /* KPI Metric Cards */
        [data-testid="stMetric"] {{
            background-color: {t['surface']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 14px !important;
            padding: 16px 20px !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
            transition: transform 0.15s ease, border-color 0.15s ease;
        }}
        [data-testid="stMetric"]:hover {{
            border-color: {t['accent']} !important;
            transform: translateY(-1px);
        }}
        [data-testid="stMetricLabel"] p {{
            color: {t['muted']} !important;
            font-weight: 600 !important;
            font-size: 0.85rem !important;
        }}
        [data-testid="stMetricValue"] {{
            color: {t['text']} !important;
            font-weight: 700 !important;
            font-size: 1.75rem !important;
        }}

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
            border-bottom: 1px solid {t['border']};
            padding-bottom: 4px;
        }}
        .stTabs [data-baseweb="tab"] {{
            background-color: transparent !important;
            color: {t['muted']} !important;
            border-radius: 10px 10px 0 0 !important;
            padding: 10px 16px !important;
            font-weight: 600 !important;
        }}
        .stTabs [aria-selected="true"] {{
            color: {t['accent']} !important;
            border-bottom: 2.5px solid {t['accent']} !important;
        }}

        /* Expanders & Containers */
        [data-testid="stExpander"] {{
            background-color: {t['surface']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 12px !important;
        }}
        [data-testid="stExpander"] summary p {{
            color: {t['text']} !important;
            font-weight: 600 !important;
        }}

        /* Inputs & Selects */
        [data-baseweb="select"] > div, [data-baseweb="input"] > div, .stNumberInput input {{
            background-color: {t['surface']} !important;
            color: {t['text']} !important;
            border-color: {t['border']} !important;
            border-radius: 10px !important;
        }}
        [data-baseweb="tag"] {{
            background-color: {t['accent_soft']} !important;
            color: {t['text']} !important;
        }}
        .stButton > button, .stDownloadButton > button, .stLinkButton > a {{
            background-color: {t['surface']} !important;
            color: {t['text']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover, .stLinkButton > a:hover {{
            border-color: {t['accent']} !important;
            color: {t['accent']} !important;
        }}

        /* Insight Card */
        .insight-card {{
            background-color: {t['surface']};
            border: 1px solid {t['border']};
            border-left: 4px solid {t['accent']};
            border-radius: 12px;
            padding: 18px 22px;
            margin-bottom: 16px;
        }}
        .insight-card ul {{
            margin: 0;
            padding-left: 18px;
        }}
        .insight-card li {{
            margin-bottom: 8px;
            line-height: 1.6;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_fig(fig: go.Figure, t: dict, title: str, subtitle: str = "", height: int = 420) -> go.Figure:
    full_title = f"<b>{title}</b>"
    if subtitle:
        full_title += f"<br><span style='font-size:12px;color:{t['muted']}'>{subtitle}</span>"
    fig.update_layout(
        template=t["plotly_template"],
        title=dict(text=full_title, x=0.0, xanchor="left", font=dict(size=16, color=t["text"], family=FONT_STACK)),
        font=dict(family=FONT_STACK, size=12, color=t["text"]),
        paper_bgcolor=t["surface"],
        plot_bgcolor=t["surface"],
        height=height,
        margin=dict(l=24, r=24, t=72, b=36),
        hoverlabel=dict(bgcolor=t["hover_bg"], font_size=12, font_family=FONT_STACK, font_color=t["text"], bordercolor=t["border"]),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0, title=None, font=dict(size=12, color=t["text"])),
    )
    fig.update_xaxes(showgrid=False, linecolor=t["border"], tickfont=dict(color=t["muted"]), title_font=dict(color=t["muted"]))
    fig.update_yaxes(showgrid=True, gridcolor=t["grid"], gridwidth=1, zeroline=True, zerolinecolor=t["zero_line"], tickfont=dict(color=t["muted"]), title_font=dict(color=t["muted"]))
    return fig


def fmt_k(val: float) -> str:
    sign = "-" if val < 0 else ""
    v = abs(val)
    if v >= 1_000_000:
        return f"{sign}${v/1_000_000:.2f}M"
    if v >= 1_000:
        return f"{sign}${v/1_000:.1f}K"
    return f"{sign}${v:.0f}"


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

# --- SIDEBAR: THEME TOGGLE & FILTERS ---
st.sidebar.markdown("### 🎨 Tampilan")
dark_mode = st.sidebar.toggle("🌙 Dark Mode", value=False)
t = get_theme(dark_mode)
inject_css(t)

st.sidebar.divider()
st.sidebar.markdown("### 🔎 Filter Dashboard")
st.sidebar.caption("Berlaku pada Tab 2 (Dashboard Analitik) dan Tab 4 (Data).")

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
st.sidebar.link_button("📂 Repository GitHub", REPO_URL, use_container_width=True)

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

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("2. Temuan Utama (Key Insights) dari EDA")
    st.markdown(
        """
        <div class="insight-card">
        <ul>
            <li><b>Performa Keseluruhan:</b> Total penjualan mencapai <b>$2,30 juta</b> dengan total profit <b>$286,4 ribu</b> (margin rata-rata <b>12,47%</b> dari 5.009 pesanan).</li>
            <li><b>Anomali Kategori Furniture:</b> Penjualan Furniture ($742K) melampaui Office Supplies ($719K), namun margin profitnya sangat tipis (<b>2,49%</b>) dibanding Technology (<b>17,40%</b>) dan Office Supplies (<b>17,04%</b>).</li>
            <li><b>Produk yang Merugi:</b> Sub-kategori <b>Tables (-$17,7K)</b>, <b>Bookcases (-$3,5K)</b>, dan <b>Supplies (-$1,2K)</b> menyumbang kerugian terbesar; sebaliknya <b>Copiers</b>, <b>Phones</b>, dan <b>Accessories</b> adalah motor profit utama.</li>
            <li><b>Efek Diskon Tinggi:</b> Diskon mulai dari <b>30% ke atas</b> secara konsisten menggerus margin hingga rata-rata profit berubah negatif.</li>
            <li><b>Pola Musiman:</b> Penjualan melonjak tajam setiap kuartal ke-4 (September–Desember).</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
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
        c1.metric("Total Sales", fmt_k(total_sales))
        c2.metric("Total Profit", fmt_k(total_profit))
        c3.metric("Profit Margin", f"{margin:.2f}%")
        c4.metric("Total Orders", f"{total_orders:,}")

        st.markdown("<br>", unsafe_allow_html=True)

        # --- Row 1: Monthly Trend & Sub-Category Profit ---
        col_left, col_right = st.columns([1.15, 1])

        with col_left:
            monthly = filtered_df.groupby("YearMonth", as_index=False)[["Sales", "Profit"]].sum()
            monthly["Margin"] = np.where(monthly["Sales"] > 0, (monthly["Profit"] / monthly["Sales"]) * 100, 0)
            peak_row = monthly.loc[monthly["Sales"].idxmax()]

            fig_trend = go.Figure()
            fig_trend.add_trace(go.Scatter(
                x=monthly["YearMonth"], y=monthly["Sales"], name="Sales",
                mode="lines", fill="tozeroy", fillcolor=t["accent_soft"],
                line=dict(color=t["accent"], width=2.5),
                customdata=monthly["Margin"],
                hovertemplate="<b>Sales:</b> $%{y:,.0f}<br><b>Margin:</b> %{customdata:.1f}%<extra></extra>",
            ))
            fig_trend.add_trace(go.Scatter(
                x=monthly["YearMonth"], y=monthly["Profit"], name="Profit",
                mode="lines", line=dict(color=t["profit"], width=2.5),
                hovertemplate="<b>Profit:</b> $%{y:,.0f}<extra></extra>",
            ))
            fig_trend.add_annotation(
                x=peak_row["YearMonth"], y=peak_row["Sales"],
                text=f"Puncak: {fmt_k(peak_row['Sales'])}",
                showarrow=True, arrowhead=2, ax=-40, ay=-28,
                font=dict(size=11, color=t["accent"], family=FONT_STACK),
                bgcolor=t["surface"], bordercolor=t["accent"], borderwidth=1,
            )
            style_fig(
                fig_trend, t,
                title="Tren Penjualan & Profit Bulanan",
                subtitle="Lonjakan musiman konsisten terjadi di kuartal akhir (Q4)",
                height=440,
            )
            fig_trend.update_layout(hovermode="x unified")
            fig_trend.update_yaxes(tickprefix="$", separatethousands=True)
            st.plotly_chart(fig_trend, use_container_width=True)

        with col_right:
            sub_df = filtered_df.groupby("Sub-Category", as_index=False)[["Sales", "Profit"]].sum().sort_values("Profit")
            sub_df["Margin"] = np.where(sub_df["Sales"] > 0, (sub_df["Profit"] / sub_df["Sales"]) * 100, 0)
            sub_df["Color"] = np.where(sub_df["Profit"] >= 0, t["profit"], t["loss"])
            sub_df["Label"] = sub_df["Profit"].apply(fmt_k)

            fig_sub = go.Figure(go.Bar(
                x=sub_df["Profit"], y=sub_df["Sub-Category"], orientation="h",
                marker=dict(color=sub_df["Color"], line=dict(width=0)),
                text=sub_df["Label"], textposition="outside",
                textfont=dict(size=10, color=t["muted"], family=FONT_STACK),
                customdata=np.stack([sub_df["Sales"], sub_df["Margin"]], axis=-1),
                hovertemplate=(
                    "<b>%{y}</b><br>Profit: $%{x:,.0f}<br>"
                    "Sales: $%{customdata[0]:,.0f}<br>Margin: %{customdata[1]:.1f}%<extra></extra>"
                ),
            ))
            style_fig(
                fig_sub, t,
                title="Profit per Sub-Category (Untung vs Rugi)",
                subtitle="Hijau = kontributor profit | Merah = produk merugi",
                height=440,
            )
            fig_sub.update_xaxes(showgrid=True, gridcolor=t["grid"], zeroline=True, zerolinecolor=t["zero_line"], zerolinewidth=1.5, tickprefix="$")
            fig_sub.update_yaxes(showgrid=False)
            fig_sub.update_layout(margin=dict(l=24, r=56, t=72, b=36))
            st.plotly_chart(fig_sub, use_container_width=True)

        # --- Row 2: Discount Impact & Region Performance ---
        col_left2, col_right2 = st.columns(2)

        with col_left2:
            disc_df = filtered_df.groupby("Discount", as_index=False).agg(
                Avg_Profit=("Profit", "mean"), Orders=("Order ID", "count")
            )
            disc_df["Disc_Label"] = (disc_df["Discount"] * 100).round(0).astype(int).astype(str) + "%"
            disc_df["Color"] = np.where(disc_df["Avg_Profit"] >= 0, t["profit"], t["loss"])

            fig_disc = go.Figure(go.Bar(
                x=disc_df["Discount"] * 100, y=disc_df["Avg_Profit"],
                marker=dict(color=disc_df["Color"]),
                text=disc_df["Avg_Profit"].apply(lambda v: f"${v:,.0f}"),
                textposition="outside",
                textfont=dict(size=10, color=t["muted"], family=FONT_STACK),
                customdata=disc_df["Orders"],
                hovertemplate="<b>Diskon %{x:.0f}%</b><br>Rata-rata Profit: $%{y:,.2f}<br>Jumlah Item: %{customdata:,}<extra></extra>",
            ))
            fig_disc.add_vrect(
                x0=27, x1=84, fillcolor=t["loss_soft"], line_width=0,
                annotation_text="Zona Rugi (≥30%)", annotation_position="top right",
                annotation_font=dict(size=11, color=t["loss"], family=FONT_STACK),
            )
            style_fig(
                fig_disc, t,
                title="Dampak Diskon Terhadap Rata-rata Profit",
                subtitle="Rata-rata profit berbalik negatif mulai dari diskon 30%",
                height=410,
            )
            fig_disc.update_xaxes(title_text="Tingkat Diskon (%)", ticksuffix="%")
            fig_disc.update_yaxes(title_text="Rata-rata Profit ($)", tickprefix="$")
            st.plotly_chart(fig_disc, use_container_width=True)

        with col_right2:
            reg_df = filtered_df.groupby("Region", as_index=False)[["Sales", "Profit"]].sum().sort_values("Sales", ascending=False)
            reg_df["Margin"] = np.where(reg_df["Sales"] > 0, (reg_df["Profit"] / reg_df["Sales"]) * 100, 0)

            fig_reg = go.Figure()
            fig_reg.add_trace(go.Bar(
                x=reg_df["Region"], y=reg_df["Sales"], name="Sales",
                marker_color=t["accent"], text=reg_df["Sales"].apply(fmt_k), textposition="outside",
                textfont=dict(size=11, color=t["muted"], family=FONT_STACK),
                customdata=reg_df["Margin"],
                hovertemplate="<b>%{x}</b><br>Sales: $%{y:,.0f}<br>Margin: %{customdata:.1f}%<extra></extra>",
            ))
            fig_reg.add_trace(go.Bar(
                x=reg_df["Region"], y=reg_df["Profit"], name="Profit",
                marker_color=t["profit"], text=reg_df["Profit"].apply(fmt_k), textposition="outside",
                textfont=dict(size=11, color=t["muted"], family=FONT_STACK),
                customdata=reg_df["Margin"],
                hovertemplate="<b>%{x}</b><br>Profit: $%{y:,.0f}<br>Margin: %{customdata:.1f}%<extra></extra>",
            ))
            style_fig(
                fig_reg, t,
                title="Perbandingan Sales & Profit per Region",
                subtitle="Diurutkan dari wilayah dengan penjualan tertinggi",
                height=410,
            )
            fig_reg.update_layout(barmode="group", bargap=0.28, bargroupgap=0.08)
            fig_reg.update_yaxes(tickprefix="$", separatethousands=True)
            st.plotly_chart(fig_reg, use_container_width=True)

        with st.expander("💻 Lihat Kode: Visualisasi Interaktif Plotly"):
            st.code(
                '''import plotly.graph_objects as go

# Contoh grafik diverging bar Profit per Sub-Category dengan label langsung
sub_df = df.groupby("Sub-Category", as_index=False)[["Sales", "Profit"]].sum().sort_values("Profit")
colors = ["#059669" if v >= 0 else "#DC2626" for v in sub_df["Profit"]]

fig = go.Figure(go.Bar(
    x=sub_df["Profit"], y=sub_df["Sub-Category"], orientation="h",
    marker_color=colors,
    text=[f"${v/1000:.1f}K" for v in sub_df["Profit"]],
    textposition="outside"
))
fig.update_layout(title="Profit per Sub-Category", font_family="Plus Jakarta Sans, Helvetica")
fig.show()  # di Colab | di Streamlit gunakan st.plotly_chart(fig, use_container_width=True)''',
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

    st.markdown("<br>", unsafe_allow_html=True)

    # Feature Importance Chart
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    importances = model.named_steps["regressor"].feature_importances_
    fi_df = pd.DataFrame({"Feature": feature_names, "Importance": importances * 100})
    fi_df["Feature"] = fi_df["Feature"].str.replace("cat__", "").str.replace("num__", "")
    fi_top = fi_df.sort_values("Importance", ascending=True).tail(8)
    fi_colors = [t["accent"] if f == "Discount" else t["muted"] for f in fi_top["Feature"]]

    fig_fi = go.Figure(go.Bar(
        x=fi_top["Importance"], y=fi_top["Feature"], orientation="h",
        marker=dict(color=fi_colors),
        text=fi_top["Importance"].apply(lambda v: f"{v:.1f}%"),
        textposition="outside",
        textfont=dict(size=11, color=t["muted"], family=FONT_STACK),
        hovertemplate="<b>%{y}</b><br>Kontribusi: %{x:.2f}%<extra></extra>",
    ))
    style_fig(
        fig_fi, t,
        title="Top 8 Fitur Paling Berpengaruh Terhadap Profit Margin",
        subtitle="Diskon mendominasi 88,8% variasi profit margin transaksi",
        height=360,
    )
    fig_fi.update_xaxes(showgrid=True, gridcolor=t["grid"], ticksuffix="%", range=[0, 100])
    fig_fi.update_yaxes(showgrid=False)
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
    sim_profits = sim_margins * in_sales

    fig_sim = go.Figure()
    fig_sim.add_trace(go.Scatter(
        x=disc_grid * 100, y=sim_profits, name="Kurva Prediksi Profit",
        mode="lines+markers", line=dict(color=t["accent"], width=3),
        marker=dict(size=7, color=[t["profit"] if p >= 0 else t["loss"] for p in sim_profits]),
        hovertemplate="<b>Diskon %{x:.0f}%</b><br>Prediksi Profit: $%{y:,.2f}<extra></extra>",
    ))
    fig_sim.add_trace(go.Scatter(
        x=[in_discount_pct], y=[pred_profit], name="Pilihan Kamu",
        mode="markers", marker=dict(size=14, symbol="diamond", color=t["profit"] if pred_profit >= 0 else t["loss"], line=dict(width=2, color=t["text"])),
        hovertemplate="<b>Pilihan Kamu (%{x:.0f}%)</b><br>Estimasi Profit: $%{y:,.2f}<extra></extra>",
    ))
    fig_sim.add_hline(y=0, line_dash="dash", line_color=t["loss"], line_width=1.5, annotation_text="Titik Impas ($0)", annotation_font=dict(color=t["loss"], family=FONT_STACK))
    fig_sim.add_vline(x=in_discount_pct, line_dash="dot", line_color=t["muted"], line_width=1.2)
    style_fig(
        fig_sim, t,
        title=f"Kurva Sensitivitas Diskon — {in_sub}",
        subtitle=f"Simulasi perubahan profit pada nilai penjualan ${in_sales:,.0f} (hijau = untung, merah = rugi)",
        height=400,
    )
    fig_sim.update_xaxes(title_text="Diskon (%)", ticksuffix="%")
    fig_sim.update_yaxes(title_text="Prediksi Profit ($)", tickprefix="$")
    st.plotly_chart(fig_sim, use_container_width=True)

# ==================== TAB 4: DATA & CARA REPLIKASI ====================
with tab4:
    st.subheader("📋 Data Transaksi Terfilter")
    st.write(f"Menampilkan **{len(filtered_df):,}** baris transaksi (maks. 500 baris pada pratinjau tabel).")
    st.dataframe(filtered_df.head(500), use_container_width=True)

    csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Data Terfilter (CSV)",
        data=csv_bytes,
        file_name="superstore_filtered.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("🚀 Cara Menduplikasi Project Ini di Google Colab (Ramah Pemula)")
    st.markdown(
        """
        <div class="insight-card">
        <ol style="margin:0; padding-left:18px; line-height:1.75;">
            <li><b>Siapkan Repo & Token GitHub:</b> Buat repository kosong di GitHub dan buat <i>Personal Access Token</i> (izin <code>Contents: Read and write</code> atau scope <code>repo</code>), lalu simpan di <b>Colab Secrets</b> dengan nama <code>GITHUB_TOKEN</code>.</li>
            <li><b>Clone Repo di Colab:</b> Jalankan <code>git clone</code> lalu masuk ke folder repo dengan <code>%cd nama_repo</code>.</li>
            <li><b>Download Data & Jalankan EDA/Modeling:</b> Ikuti cuplikan kode di Tab 1–3 untuk menyimpan dataset ke <code>data/superstore.csv</code> dan model ke <code>models/profit_model.joblib</code>.</li>
            <li><b>Tulis <code>app.py</code> & <code>requirements.txt</code>:</b> Gunakan magic command <code>%%writefile app.py</code> dan <code>%%writefile requirements.txt</code> di cell Colab.</li>
            <li><b>Push ke GitHub & Deploy:</b> Jalankan <code>git add .</code>, <code>git commit</code>, dan <code>git push</code>, lalu hubungkan repo ke <a href="https://share.streamlit.io" target="_blank">share.streamlit.io</a>.</li>
        </ol>
        </div>
        """,
        unsafe_allow_html=True,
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
