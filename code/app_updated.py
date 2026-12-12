from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from data_prep import prepare_dataframe, quality_audit


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "orders_cleaned.csv"
MAP_PATH = ROOT / "assets" / "azerbaijan_map.png"
MAP_LIGHT_PATH = ROOT / "assets" / "map_light.png"
MAP_DARK_PATH = ROOT / "assets" / "map_dark.png"
MONTHS = ["Yan", "Fev", "Mar", "Apr", "May", "İyn", "İyl", "Avq", "Sen", "Okt", "Noy", "Dek"]
AGE_ORDER = ["18–25", "26–35", "36–50", "51+"]
NAV = {
    "Overview": ("home", "Ümumi baxış"),
    "Trends": ("bar_chart", "Zaman trendləri"),
    "Categories": ("layers", "Kateqoriyalar"),
    "Geography": ("location_on", "Coğrafi təhlil"),
    "Delivery": ("local_shipping", "Çatdırılma"),
    "Customers": ("groups", "Müştərilər"),
    "Payments": ("credit_card", "Ödəniş üsulları"),
}

st.set_page_config(
    page_title="E-commerce Sales Intelligence",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_source() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH, encoding="utf-8-sig")


def money(value: float) -> str:
    if pd.isna(value):
        return "—"
    return f"₼ {value:,.2f}"


def count(value: int | float) -> str:
    if pd.isna(value):
        return "—"
    return f"{value:,.0f}"


def style_page(dark: bool) -> tuple[str, str, str]:
    bg = "#071426" if dark else "#F4F7FC"
    card = "#10213A" if dark else "#FFFFFF"
    fg = "#F1F6FF" if dark else "#17243B"
    muted = "#9DB0C9" if dark else "#65758D"
    border = "#233A57" if dark else "#DCE4EF"
    accent = "#17B9D5" if dark else "#315FEA"
    st.markdown(
        f"""
        <style>
          :root{{--bg:{bg};--card:{card};--fg:{fg};--muted:{muted};--border:{border};--accent:{accent};}}
          html, body, [data-testid="stAppViewContainer"] {{ background:var(--bg); color:var(--fg); }}
          [data-testid="stHeader"] {{ background:transparent; }}
          .main .block-container {{ max-width:100%; padding:1.1rem 1.35rem 1.6rem 1.15rem; }}
          section[data-testid="stSidebar"] {{ width:82px !important; min-width:82px !important; background:var(--bg); border-right:1px solid var(--border); }}
          section[data-testid="stSidebar"] > div {{ width:82px !important; }}
          [data-testid="stSidebarUserContent"] {{ padding:0.8rem 0.55rem; }}
          .side-logo {{ display:flex; align-items:center; justify-content:center; width:52px; height:52px; margin:0 auto 16px; border-radius:16px; background:var(--card); border:1px solid var(--border); box-shadow:0 8px 24px rgba(28,66,125,.16); }}
          .side-logo svg {{ width:30px; height:30px; fill:none; stroke:var(--muted); stroke-width:2; stroke-linecap:round; stroke-linejoin:round; }}
          section[data-testid="stSidebar"] [data-testid="stButton"] {{ display:flex; justify-content:center; margin:.26rem 0; }}
          section[data-testid="stSidebar"] [data-testid="stButton"] button {{ width:50px; min-width:50px; height:50px; padding:0; border-radius:17px; border:1px solid transparent; color:var(--muted); background:transparent; transition:all .18s ease; }}
          section[data-testid="stSidebar"] [data-testid="stButton"] button:hover {{ color:var(--accent); background:var(--card); border-color:var(--border); }}
          section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] {{ color:#fff; background:{accent}; border-color:{accent}; box-shadow:0 6px 20px rgba(35,102,245,.30); }}
          section[data-testid="stSidebar"] [data-testid="stButton"] button [data-testid="stIconMaterial"] {{ font-size:1.55rem; }}
          .top-title {{ display:flex; align-items:center; gap:10px; font-size:1.72rem; line-height:1.12; font-weight:750; letter-spacing:-.035em; color:var(--fg); margin:0; white-space:nowrap; }}
          .brand-mark {{ display:inline-flex; width:38px; height:38px; flex:0 0 38px; }}
          .brand-mark svg {{ width:100%; height:100%; }}
          .top-sub {{ color:var(--muted); font-size:.86rem; margin-top:.28rem; }}
          .panel-title {{ font-size:1.02rem; font-weight:650; color:var(--fg); margin:0 0 .3rem; }}
          div[data-testid="stMetric"] {{ background:var(--card); border:1px solid var(--border); padding:15px 18px; border-radius:18px; min-height:105px; box-shadow:0 3px 12px rgba(20,40,80,.05); }}
          div[data-testid="stMetricLabel"] p {{ color:var(--muted); font-size:.9rem; }}
          div[data-testid="stMetricValue"] {{ color:var(--fg); font-weight:750; font-size:1.65rem; }}
          .kpi-grid {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:14px; margin:.65rem 0 1rem; }}
          .kpi-card {{ min-height:112px; display:flex; align-items:center; gap:16px; padding:14px 17px; border:1px solid var(--border); border-radius:20px; background:var(--card); box-shadow:0 4px 16px rgba(20,40,80,.06); }}
          .kpi-icon {{ width:64px; min-width:64px; height:68px; display:flex; align-items:center; justify-content:center; border-right:1px solid var(--border); padding-right:14px; color:{accent}; }}
          .kpi-icon svg {{ width:42px; height:42px; fill:none; stroke:currentColor; stroke-width:1.7; stroke-linecap:round; stroke-linejoin:round; }}
          .kpi-body {{ min-width:0; flex:1; }}
          .kpi-label {{ color:var(--muted); font-size:.88rem; margin-bottom:3px; }}
          .kpi-value {{ color:var(--fg); font-size:1.48rem; font-weight:760; letter-spacing:-.025em; white-space:nowrap; }}
          .kpi-foot {{ height:25px; display:flex; align-items:center; justify-content:space-between; gap:8px; color:var(--muted); font-size:.72rem; }}
          .kpi-spark {{ width:92px; height:28px; overflow:visible; }}
          .side-logo {{ color:{accent}; }}
          div[data-testid="stVerticalBlockBorderWrapper"] {{ border:1px solid var(--border); background:var(--card); border-radius:19px; padding:12px 14px; }}
          [data-testid="stDataFrame"] {{ border:1px solid var(--border); border-radius:13px; overflow:hidden; }}
          .stSelectbox, .stMultiSelect, .stDateInput {{ min-width:0; }}
          .stSelectbox [data-baseweb="select"] > div, .stMultiSelect [data-baseweb="select"] > div, .stDateInput input {{ border-radius:14px; background:var(--card); border-color:var(--border); min-height:46px; }}
          .stButton button {{ border-radius:14px; }}
          .answer {{ color:var(--muted); font-size:.92rem; }}
          hr {{ border-color:var(--border); }}
          @media(max-width:1100px) {{ .kpi-grid {{ grid-template-columns:repeat(2,minmax(0,1fr)); }} }}
          @media(max-width:620px) {{ .kpi-grid {{ grid-template-columns:1fr; }} .kpi-card {{ min-height:94px; }} .top-title {{ font-size:1.35rem; white-space:normal; }} .brand-mark {{ width:32px; height:32px; flex-basis:32px; }} }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    return bg, fg, muted


def style_chart(fig: go.Figure, dark: bool, height: int | None = None) -> go.Figure:
    fg = "#DCE8F7" if dark else "#2A3850"
    grid = "rgba(148,172,203,.16)" if dark else "rgba(92,112,143,.16)"
    fig.update_layout(
        template="plotly_dark" if dark else "plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": fg, "family": "Inter, Segoe UI, sans-serif", "size": 12},
        margin={"l": 6, "r": 8, "t": 24, "b": 10},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0, "font": {"color": fg}},
        hoverlabel={"bgcolor": "#10213A" if dark else "#FFFFFF", "font": {"color": fg}},
    )
    # Plotly templates can retain pale tick/legend defaults even after the page
    # theme changes. Set every text-bearing chart element explicitly.
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=grid, tickfont={"color": fg}, title_font={"color": fg})
    fig.update_yaxes(showgrid=True, gridcolor=grid, zeroline=False, linecolor=grid, tickfont={"color": fg}, title_font={"color": fg})
    fig.update_coloraxes(colorbar={"tickfont": {"color": fg}, "title_font": {"color": fg}})
    if height:
        fig.update_layout(height=height)
    return fig


def city_metrics(data: pd.DataFrame) -> pd.DataFrame:
    out = data.groupby("city", as_index=False).agg(
        Revenue=("revenue", "sum"), Orders=("order_id", "nunique")
    )
    out["Avg. Order Value"] = out["Revenue"] / out["Orders"].replace(0, np.nan)
    total = out["Orders"].sum()
    out["Order Share"] = out["Orders"] / total * 100 if total else 0
    return out.sort_values("Revenue", ascending=False)


CITY_COORDS = {
    "Gəncə": (46.36, 40.68), "Mingəçevir": (47.05, 40.77), "Şəki": (47.17, 41.19),
    "Quba": (48.51, 41.36), "Sumqayıt": (49.63, 40.59), "Bakı": (49.87, 40.41),
    "Şirvan": (48.92, 39.93), "Lənkəran": (48.85, 38.75),
}

def make_map(city_df: pd.DataFrame, dark: bool) -> go.Figure:
    accent = "#1BBBDD" if dark else "#3264E8"
    label_color = "#EAF5FF" if dark else "#17243B"
    label_bg = "#10243A" if dark else "#FFFFFF"
    border = "#35BDE2" if dark else "#C9D7ED"
    fig = go.Figure()
    map_path = MAP_DARK_PATH if dark else MAP_LIGHT_PATH
    if not map_path.exists():
        map_path = MAP_PATH
    map_source = "data:image/png;base64," + base64.b64encode(map_path.read_bytes()).decode("ascii")
    fig.add_layout_image(dict(source=map_source, xref="x", yref="y", x=0, y=384, sizex=518, sizey=384, sizing="stretch", layer="below"))
    points = city_df.loc[city_df["city"].isin(CITY_COORDS)].copy()
    if not points.empty:
        coords = points["city"].map(CITY_COORDS)
        # Pixel positions are fitted to the boundaries in the supplied map image.
        points["map_x"] = coords.map(lambda value: 36 + (value[0] - 44.5) / 6.0 * 446)
        image_y = coords.map(lambda value: 20 + (41.9 - value[1]) / 3.6 * 348)
        points["map_y"] = 384 - image_y
        max_revenue = max(float(points["Revenue"].max()), 1)
        sizes = 10 + 17 * np.sqrt(points["Revenue"].clip(lower=0) / max_revenue)
        fig.add_trace(go.Scatter(
            x=points["map_x"], y=points["map_y"], mode="markers", text=points["city"],
            marker={"size": sizes, "color": accent, "line": {"width": 2, "color": "#FFFFFF" if not dark else "#BDEFFF"}, "opacity": .98},
            customdata=np.column_stack([points["Revenue"], points["Orders"], points["Order Share"]]),
            hovertemplate="%{text}<br>Gəlir: ₼ %{customdata[0]:,.2f}<br>Sifariş: %{customdata[1]:,.0f}<br>Pay: %{customdata[2]:.1f}%<extra></extra>",
            showlegend=False,
        ))
        for _, point in points.iterrows():
            fig.add_annotation(x=point["map_x"], y=point["map_y"], text=str(point["city"]), showarrow=False,
                xshift=25, yshift=8, bgcolor=label_bg, bordercolor=border, borderwidth=1, borderpad=4,
                font={"size": 10, "color": label_color, "family": "Inter, Segoe UI, sans-serif"})
    fig.update_layout(showlegend=False, margin={"l": 0, "r": 0, "t": 0, "b": 0}, height=455, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(visible=False, range=[0, 518], constrain="domain")
    fig.update_yaxes(visible=False, range=[0, 384], scaleanchor="x", scaleratio=1, constrain="domain")
    return style_chart(fig, dark, 455)


def monthly_summary(data: pd.DataFrame) -> pd.DataFrame:
    frame = data.assign(period=data["order_date"].dt.to_period("M").astype(str))
    out = frame.groupby("period", as_index=False).agg(
        Revenue=("revenue", "sum"), Orders=("order_id", "nunique")
    ).sort_values("period")
    return out


KPI_ICONS = {
    "revenue": '<svg viewBox="0 0 48 48" aria-hidden="true"><ellipse cx="22" cy="11" rx="13" ry="5"/><path d="M9 11v8c0 2.8 5.8 5 13 5 3 0 5.8-.4 8-1.1M35 13v8M9 19v8c0 2.8 5.8 5 13 5 2.8 0 5.2-.4 7.2-1M35 21v5M9 27v7c0 2.8 5.8 5 13 5 2.6 0 5-.3 7-1M35 29v5c0 2.8-5.8 5-13 5"/></svg>',
    "orders": '<svg viewBox="0 0 48 48" aria-hidden="true"><path d="M5 8h5l4.3 23.5a4 4 0 0 0 4 3.3h17.4a4 4 0 0 0 3.9-3.1L43 16H12"/><path d="M17 22h22M19 28h18"/><circle cx="19" cy="40" r="2.4"/><circle cx="35" cy="40" r="2.4"/></svg>',
    "aov": '<svg viewBox="0 0 48 48" aria-hidden="true"><path d="M12 17h24l2.5 25h-29L12 17Z"/><path d="M18 18v-5a6 6 0 0 1 12 0v5"/><path d="M18 25v3a6 6 0 0 0 12 0v-3"/></svg>',
    "rating": '<svg viewBox="0 0 48 48" aria-hidden="true"><path d="m24 5 5.8 12 13.2 1.9-9.5 9.2 2.2 13L24 35l-11.7 6.1 2.2-13L5 18.9 18.2 17 24 5Z"/></svg>',
}


def sparkline_svg(values: pd.Series, color: str) -> str:
    clean = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if not len(clean):
        clean = np.array([0.0, 0.0])
    if len(clean) == 1:
        clean = np.repeat(clean, 2)
    low, high = float(np.min(clean)), float(np.max(clean))
    spread = high - low or 1.0
    coords = []
    for index, value in enumerate(clean):
        x = 3 + index * 86 / (len(clean) - 1)
        y = 22 - ((float(value) - low) / spread) * 18
        coords.append(f"{x:.1f},{y:.1f}")
    line = " ".join(coords)
    area = f"3,27 {line} 89,27"
    return (f'<svg class="kpi-spark" viewBox="0 0 92 30" preserveAspectRatio="none" aria-hidden="true">'
            f'<polygon points="{area}" fill="{color}" opacity=".10"/>'
            f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>')


def render_kpi_cards(data: pd.DataFrame, monthly: pd.DataFrame, dark: bool) -> None:
    orders = int(data["order_id"].nunique())
    revenue = float(data["revenue"].sum())
    aov = revenue / orders if orders else np.nan
    rating = float(data["rating"].mean()) if data["rating"].notna().any() else np.nan
    monthly_rating = data.dropna(subset=["rating"]).assign(period=lambda frame: frame["order_date"].dt.to_period("M").astype(str)).groupby("period")["rating"].mean()
    monthly_aov = monthly.assign(aov=monthly["Revenue"] / monthly["Orders"].replace(0, np.nan))["aov"]
    accent = "#20C3E8" if dark else "#3264E8"
    cards = [
        ("revenue", "Ümumi gəlir", f"₼ {revenue:,.0f}", monthly["Revenue"]),
        ("orders", "Sifariş sayı", f"{orders:,}", monthly["Orders"]),
        ("aov", "Orta sifariş dəyəri", money(aov), monthly_aov),
        ("rating", "Orta reytinq", f"{rating:.2f} / 5" if pd.notna(rating) else "—", monthly_rating),
    ]
    html = ['<div class="kpi-grid">']
    for icon, label, value, trend in cards:
        html.append(
            f'<div class="kpi-card"><div class="kpi-icon">{KPI_ICONS[icon]}</div>'
            f'<div class="kpi-body"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>'
            f'<div class="kpi-foot"><span>Aylıq dinamika</span>{sparkline_svg(trend, accent)}</div></div></div>'
        )
    html.append('</div>')
    st.markdown("".join(html), unsafe_allow_html=True)


def header_filters(data: pd.DataFrame, dark_mode: bool) -> tuple[pd.DataFrame, bool]:
    if "dark_mode" not in st.session_state:
        st.session_state.dark_mode = True
    style_page(st.session_state.dark_mode)
    if data.empty:
        st.error("Təhlil üçün məlumat yoxdur.")
        st.stop()
    min_date = data["order_date"].min().date()
    max_date = data["order_date"].max().date()
    title, date_col, city_col, category_col, payment_col = st.columns([3.7, 2.0, 1.55, 1.75, 1.9])
    with title:
        st.markdown('<div class="top-title"><span class="brand-mark"><svg viewBox="0 0 42 42" aria-hidden="true"><rect x="5" y="23" width="6" height="14" rx="2" fill="#32C4D7"/><rect x="16" y="15" width="6" height="22" rx="2" fill="#4285F4"/><rect x="27" y="7" width="6" height="30" rx="2" fill="#315FEA"/><path d="M4 20 15 13 25 14 37 3" fill="none" stroke="#315FEA" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/></svg></span>E-commerce Sales Intelligence</div><div class="top-sub">Satış və müştəri analitikası · sifariş məlumatlarına əsaslanır</div>', unsafe_allow_html=True)
    with date_col:
        st.caption("Tarix aralığı")
        dates = st.date_input("Tarix aralığı", value=(min_date, max_date), min_value=min_date, max_value=max_date, label_visibility="collapsed")
    with city_col:
        st.caption("Şəhər")
        cities = st.multiselect("Şəhər", sorted(data["city"].dropna().unique()), placeholder="Bütün şəhərlər", label_visibility="collapsed")
    with category_col:
        st.caption("Kateqoriya")
        categories = st.multiselect("Kateqoriya", sorted(data["category"].dropna().unique()), placeholder="Bütün kateqoriyalar", label_visibility="collapsed")
    with payment_col:
        st.caption("Ödəniş üsulu")
        payments = st.multiselect("Ödəniş üsulu", sorted(data["payment_method"].dropna().unique()), placeholder="Bütün üsullar", label_visibility="collapsed")
    if isinstance(dates, (tuple, list)):
        start = dates[0] if len(dates) > 0 and dates[0] else min_date
        end = dates[1] if len(dates) > 1 and dates[1] else max_date
    else:
        start = end = dates
    filtered = data.loc[
        data["order_date"].notna()
        & data["order_date"].dt.date.between(start, end)
        & (data["city"].isin(cities) if cities else True)
        & (data["category"].isin(categories) if categories else True)
        & (data["payment_method"].isin(payments) if payments else True)
    ].copy()
    return filtered, bool(st.session_state.dark_mode)


def show_overview(data: pd.DataFrame, dark: bool, raw: pd.DataFrame, full_clean: pd.DataFrame) -> None:
    if data.empty:
        st.warning("Seçilmiş filtrlər üzrə sifariş yoxdur.")
        return
    city_df = city_metrics(data)
    top_map, city_table = st.columns([1.22, 1])
    with top_map:
        with st.container(border=True):
            st.markdown('<div class="panel-title">Gəlir · şəhərlər üzrə xəritə</div>', unsafe_allow_html=True)
            st.plotly_chart(make_map(city_df, dark), use_container_width=True, config={"displayModeBar": False})
    with city_table:
        with st.container(border=True):
            st.markdown('<div class="panel-title">Şəhər göstəriciləri</div>', unsafe_allow_html=True)
            table = city_df.rename(columns={"city": "Şəhər", "Revenue": "Gəlir", "Orders": "Sifariş", "Avg. Order Value": "Orta çek", "Order Share": "Sifariş payı"})
            table["Gəlir"] = table["Gəlir"].map(money)
            table["Orta çek"] = table["Orta çek"].map(money)
            table["Sifariş"] = table["Sifariş"].map(count)
            table["Sifariş payı"] = table["Sifariş payı"].map(lambda value: f"{value:.1f}%")
            st.dataframe(table, use_container_width=True, hide_index=True, height=455)

    monthly = monthly_summary(data)
    orders = int(data["order_id"].nunique())
    revenue = float(data["revenue"].sum())
    render_kpi_cards(data, monthly, dark)
    cats = data.groupby("category", as_index=False).agg(Revenue=("revenue", "sum"), Orders=("order_id", "nunique")).sort_values("Revenue", ascending=False)
    pay = data.groupby("payment_method", as_index=False).agg(Orders=("order_id", "nunique"))
    charts = st.columns([1.25, 1.05, .95])
    with charts[0]:
        with st.container(border=True):
            st.markdown('<div class="panel-title">Aylıq gəlir və sifarişlər</div>', unsafe_allow_html=True)
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(go.Scatter(x=monthly["period"], y=monthly["Revenue"], name="Gəlir", mode="lines+markers", line={"color": "#3264F5" if not dark else "#1BBBDD", "width": 3}, marker={"size": 6}), secondary_y=False)
            fig.add_trace(go.Bar(x=monthly["period"], y=monthly["Orders"], name="Sifariş", marker_color="#8175EE", opacity=.82), secondary_y=True)
            style_chart(fig, dark, 300)
            fig.update_yaxes(title_text="Gəlir (₼)", secondary_y=False)
            fig.update_yaxes(title_text="Sifariş", secondary_y=True, showgrid=False)
            fig.update_xaxes(tickangle=-35, nticks=8)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with charts[1]:
        with st.container(border=True):
            st.markdown('<div class="panel-title">Gəlir · kateqoriyalar üzrə</div>', unsafe_allow_html=True)
            cat = cats.sort_values("Revenue", ascending=True)
            fig = px.bar(cat, x="Revenue", y="category", orientation="h", color="Revenue", color_continuous_scale=[[0, "#7375EC"], [1, "#3264F5"]], labels={"category": "Kateqoriya", "Revenue": "Gəlir (₼)"})
            fig.update_layout(coloraxis_showscale=False, yaxis_title="")
            st.plotly_chart(style_chart(fig, dark, 300), use_container_width=True, config={"displayModeBar": False})
    with charts[2]:
        with st.container(border=True):
            st.markdown('<div class="panel-title">Sifarişlər · ödəniş üsulu</div>', unsafe_allow_html=True)
            fig = px.pie(pay, values="Orders", names="payment_method", hole=.62, color_discrete_sequence=["#3264F5", "#1BA99E", "#8065EB", "#F5A623"])
            fig.update_traces(textposition="inside", textinfo="percent")
            fig.add_annotation(text=f"{orders:,}<br>sifariş", showarrow=False, font={"size": 15, "color": "#F1F6FF" if dark else "#17243B"})
            fig.update_layout(legend={"orientation": "v", "y": .5, "x": 1.02, "xanchor": "left"})
            st.plotly_chart(style_chart(fig, dark, 300), use_container_width=True, config={"displayModeBar": False})

    if "Bakı" in city_df["city"].values:
        baku = city_df.loc[city_df["city"].eq("Bakı")].iloc[0]
        st.caption(f"Bakının sifariş payı {baku['Order Share']:.1f}% · gəlir payı {baku['Revenue'] / revenue * 100:.1f}%  |  Göstərilən sifariş: {orders:,}")
    show_quality_notes(raw, full_clean)


def show_quality_notes(raw: pd.DataFrame, data: pd.DataFrame) -> None:
    with st.expander("Məlumat keyfiyyəti və standartlaşdırma qeydləri", expanded=False):
        audit, summary = quality_audit(raw)
        cols = st.columns(6)
        cols[0].metric("Sətir sayı", count(summary["rows"]))
        cols[1].metric("Boş xana", count(summary["missing_cells"]))
        cols[2].metric("Dublikat sətir", count(summary["duplicate_rows"]))
        cols[3].metric("Təkrarlanan ID", count(summary["duplicate_order_ids"]))
        cols[4].metric("Etibarsız dəyər", count(summary["invalid_values"]))
        cols[5].metric("Ekstremal", count(summary["outlier_flags"]))
        st.caption("Audit mənbə CSV üzrədir. Mümkün, lakin ekstremal qiymət və çatdırılma dəyərləri ayrıca işarələnir və avtomatik silinmir.")
        st.dataframe(audit, use_container_width=True, hide_index=True, height=400)
        decisions = pd.DataFrame([
            ["Tam təkrar sətir", "Sil", "Sifarişi iki dəfə saymamaq üçün."],
            ["Tarix, şəhər, kateqoriya, ödəniş", "Standartlaşdır", "Vahid yazılış və tarix formatı."],
            ["Yanlış ID və ya tarix", "Təhlildən çıxar", "Sifariş sayı və zaman filtri üçün əsasdır."],
            ["Yaş, miqdar, qiymət", "Etibarsız dəyəri medianla doldur", "Sifariş və gəlir hesablanmasını qorumaq üçün."],
            ["Çatdırılma və reytinq boşdursa", "Boş saxla", "Məlumat uydurulmur; uyğun təhlildən çıxarılır."],
            ["revenue", "quantity × unit_price ilə yenidən hesabla", "Gəlir mənbə dəyərindən deyil, sifariş məlumatından alınır."],
            ["Ekstremal müsbət göstərici", "Saxla və işarələ", "Topdan sifariş və gecikməni avtomatik silməmək üçün."],
            ["Yaş qrupları", "18–25, 26–35, 36–50, 51+", "50 yaş yalnız bir qrupa düşür."],
        ], columns=["Sahə", "Qərar", "Əsaslandırma"])
        st.dataframe(decisions, use_container_width=True, hide_index=True)
        export = data.copy()
        export["order_date"] = export["order_date"].dt.strftime("%Y-%m-%d")
        st.download_button("Standartlaşdırılmış CSV-ni endir", export.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"), "orders_cleaned_standardized.csv", "text/csv", type="primary")


def show_trends(data: pd.DataFrame, dark: bool) -> None:
    st.title("Monthly Sales & Seasonality")
    monthly = monthly_summary(data)
    if monthly.empty:
        st.info("Seçilmiş dövr üzrə nəticə yoxdur.")
        return
    best = monthly.loc[monthly["Revenue"].idxmax()]
    worst = monthly.loc[monthly["Revenue"].idxmin()]
    c1, c2 = st.columns(2)
    c1.metric("Ən güclü ay", best["period"], money(float(best["Revenue"])))
    c2.metric("Ən zəif ay", worst["period"], money(float(worst["Revenue"])))
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=monthly["period"], y=monthly["Revenue"], name="Gəlir", mode="lines+markers", line={"color": "#18BBDD" if dark else "#3264F5", "width": 3}), secondary_y=False)
    fig.add_trace(go.Bar(x=monthly["period"], y=monthly["Orders"], name="Sifarişlər", marker_color="#8175EE", opacity=.75), secondary_y=True)
    style_chart(fig, dark, 420)
    fig.update_yaxes(title_text="Gəlir (₼)", secondary_y=False)
    fig.update_yaxes(title_text="Sifariş sayı", secondary_y=True, showgrid=False)
    st.plotly_chart(fig, use_container_width=True)
    month_rollup = monthly.assign(month=pd.PeriodIndex(monthly["period"], freq="M").month).groupby("month", as_index=False).agg(avg_monthly_revenue=("Revenue", "mean"))
    month_rollup["Month"] = month_rollup["month"].map(lambda m: MONTHS[int(m)-1])
    fig = px.bar(month_rollup, x="Month", y="avg_monthly_revenue", color="avg_monthly_revenue", color_continuous_scale=[[0, "#7375EC"], [1, "#18BBDD"]], labels={"avg_monthly_revenue": "Orta aylıq gəlir (₼)"})
    fig.update_layout(coloraxis_showscale=False)
    st.plotly_chart(style_chart(fig, dark, 330), use_container_width=True)
    st.info(f"Təqvim ayı üzrə orta aylıq gəlir ən yüksək {month_rollup.loc[month_rollup['avg_monthly_revenue'].idxmax(), 'Month']} ayında olub. Dataset yalnız {data['order_date'].dt.year.nunique()} il əhatə edir; səbəbi kampaniya və bayramlarla təsdiqləmək üçün əlavə məlumat lazımdır.")


def show_categories(data: pd.DataFrame, dark: bool) -> None:
    st.title("Category Analysis")
    cat = data.groupby("category", as_index=False).agg(Revenue=("revenue", "sum"), Orders=("order_id", "nunique"), Units=("quantity", "sum"))
    cat["AOV"] = cat["Revenue"] / cat["Orders"].replace(0, np.nan)
    cat["Revenue Share"] = cat["Revenue"] / cat["Revenue"].sum() * 100
    cat["Order Share"] = cat["Orders"] / cat["Orders"].sum() * 100
    best_orders = cat.loc[cat["Orders"].idxmax()]
    best_revenue = cat.loc[cat["Revenue"].idxmax()]
    left, right = st.columns(2)
    left.metric("Ən çox sifariş edilən", best_orders["category"], f"{int(best_orders['Orders']):,} sifariş")
    right.metric("Ən çox gəlir gətirən", best_revenue["category"], money(float(best_revenue["Revenue"])))
    c1, c2 = st.columns(2)
    for col, metric, color in [(c1, "Revenue", "Blues"), (c2, "Orders", "Purples")]:
        with col:
            fig = px.bar(cat.sort_values(metric), x=metric, y="category", orientation="h", color=metric, color_continuous_scale=color)
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(style_chart(fig, dark, 390), use_container_width=True)
    shown = cat.rename(columns={"category": "Kateqoriya", "Revenue": "Gəlir", "Orders": "Sifariş", "Units": "Vahid", "AOV": "Orta çek", "Revenue Share": "Gəlir payı %", "Order Share": "Sifariş payı %"}).copy()
    shown["Gəlir"] = shown["Gəlir"].map(money)
    shown["Orta çek"] = shown["Orta çek"].map(money)
    st.dataframe(shown, use_container_width=True, hide_index=True)


def show_geography(data: pd.DataFrame, dark: bool) -> None:
    st.title("Geographic Analysis")
    summary = city_metrics(data)
    baku = summary.loc[summary["city"].eq("Bakı")]
    if not baku.empty:
        row = baku.iloc[0]
        a, b, c = st.columns(3)
        a.metric("Bakının sifariş payı", f"{row['Order Share']:.1f}%")
        b.metric("Bakının gəlir payı", f"{row['Revenue'] / summary['Revenue'].sum() * 100:.1f}%")
        c.metric("Bakıda orta çek", money(float(row["Avg. Order Value"])))
    left, right = st.columns([1.2, 1])
    with left:
        st.plotly_chart(make_map(summary, dark), use_container_width=True)
    with right:
        shown = summary.rename(columns={"city": "Şəhər", "Revenue": "Gəlir", "Orders": "Sifariş", "Avg. Order Value": "Orta çek", "Order Share": "Sifariş payı"}).copy()
        shown["Gəlir"] = shown["Gəlir"].map(money)
        shown["Orta çek"] = shown["Orta çek"].map(money)
        shown["Sifariş payı"] = shown["Sifariş payı"].map(lambda value: f"{value:.1f}%")
        st.dataframe(shown, use_container_width=True, hide_index=True, height=455)


def show_delivery(data: pd.DataFrame, dark: bool) -> None:
    st.title("Delivery Performance & Satisfaction")
    delivery = data.dropna(subset=["delivery_days"])
    city_days = delivery.groupby("city", as_index=False).agg(Avg_Days=("delivery_days", "mean"), Median_Days=("delivery_days", "median"))
    fig = px.bar(city_days.sort_values("Avg_Days"), x="Avg_Days", y="city", orientation="h", color="Avg_Days", color_continuous_scale=[[0, "#7375EC"], [1, "#18BBDD"]], labels={"city": "Şəhər", "Avg_Days": "Orta çatdırılma (gün)"})
    fig.update_layout(coloraxis_showscale=False)
    st.plotly_chart(style_chart(fig, dark, 350), use_container_width=True)
    region = delivery.groupby("region_type")["delivery_days"].mean()
    if {"Bakı", "Regionlar"}.issubset(set(region.index)):
        diff = float(region["Regionlar"] - region["Bakı"])
        st.info(f"Regionlarda çatdırılma Bakıya nisbətən {abs(diff):.2f} gün {'gec' if diff > 0 else 'tez'} başa çatır. 90 günlük ekstremal qeyd orta göstəriciyə təsir edə bilər.")
    st.subheader("Çatdırılma müddəti və reytinq")
    pairs = data.dropna(subset=["delivery_days", "rating"])
    if len(pairs) < 2:
        st.info("Korrelyasiya üçün kifayət qədər müşahidə yoxdur.")
        return
    corr = float(pairs["delivery_days"].corr(pairs["rating"]))
    fast = pairs.loc[pairs["delivery_days"] <= 2, "rating"].mean()
    late = pairs.loc[pairs["delivery_days"] >= 5, "rating"].mean()
    a, b, c = st.columns(3)
    a.metric("Pearson korrelyasiyası", f"{corr:.3f}")
    b.metric("1–2 gün", f"{fast:.2f} / 5" if pd.notna(fast) else "—")
    c.metric("5+ gün", f"{late:.2f} / 5" if pd.notna(late) else "—")
    pairs = pairs.copy()
    delay_order = ["1–2 gün", "3–4 gün", "5–7 gün", "8+ gün"]
    pairs["delay_group"] = pd.cut(
        pairs["delivery_days"],
        bins=[0, 2, 4, 7, np.inf],
        labels=delay_order,
        right=True,
        ordered=True,
    )
    delay_summary = (
        pairs.groupby("delay_group", observed=True)
        .agg(Average_Rating=("rating", "mean"), Orders=("order_id", "nunique"))
        .reindex(delay_order)
        .dropna(subset=["Average_Rating"])
        .reset_index()
    )
    overall_rating = float(pairs["rating"].mean())
    accent = "#20C3E8" if dark else "#3264E8"
    label = "#DCE8F7" if dark else "#2A3850"
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=delay_summary["delay_group"],
        y=delay_summary["Average_Rating"],
        mode="lines+markers+text",
        name="Orta reytinq",
        text=[f"{value:.2f}<br>n={int(total):,}" for value, total in zip(delay_summary["Average_Rating"], delay_summary["Orders"])],
        textposition="top center",
        textfont={"color": label, "size": 11},
        marker={"size": 11, "color": accent, "line": {"color": "#FFFFFF" if not dark else "#BDEFFF", "width": 2}},
        line={"color": accent, "width": 3},
        customdata=delay_summary[["Orders"]],
        hovertemplate="%{x}<br>Orta reytinq: %{y:.2f} / 5<br>Sifariş sayı: %{customdata[0]:,.0f}<extra></extra>",
    ))
    fig.add_hline(
        y=overall_rating,
        line_dash="dot",
        line_color="#93A4BA" if not dark else "#64809E",
        annotation_text=f"Ümumi orta: {overall_rating:.2f}",
        annotation_position="bottom right",
        annotation_font_color=label,
    )
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title_text="Çatdırılma müddəti", categoryorder="array", categoryarray=delay_order)
    fig.update_yaxes(title_text="Orta reytinq (1–5)", range=[1, 5], dtick=1)
    st.plotly_chart(style_chart(fig, dark, 400), use_container_width=True)
    extreme_count = int(pairs["delivery_days"].ge(30).sum())
    st.caption(
        "Nöqtələr çatdırılma müddəti qrupları üzrə orta reytinqi, n isə sifariş sayını göstərir. "
        f"30+ günlük ekstremal qeydlər saxlanılıb ({extreme_count} sifariş). Pearson korrelyasiyası bütün uyğun qeydlər üzrə hesablanır; əlaqə səbəb-nəticəni sübut etmir."
    )


def show_customers_payments(data: pd.DataFrame, dark: bool, payments_only: bool = False) -> None:
    if payments_only:
        st.title("Payment Method Analysis")
    else:
        st.title("Customer Segmentation")
        customer = data.dropna(subset=["age_group"])
        if not customer.empty:
            mix = pd.crosstab(customer["age_group"], customer["category"], normalize="index").reindex(AGE_ORDER).fillna(0) * 100
            st.subheader("Kateqoriya seçimi · yaş qrupu üzrə")
            fig = px.imshow(mix, text_auto=".0f", aspect="auto", color_continuous_scale="Blues", labels={"x": "Kateqoriya", "y": "Yaş qrupu", "color": "Sifariş payı %"})
            st.plotly_chart(style_chart(fig, dark, 330), use_container_width=True)
            age = customer.groupby("age_group", as_index=False, observed=False).agg(Revenue=("revenue", "sum"), Orders=("order_id", "nunique"))
            age["Avg. Order Value"] = age["Revenue"] / age["Orders"].replace(0, np.nan)
            age["Top Category"] = age["age_group"].map(customer.groupby("age_group", observed=True)["category"].agg(lambda values: values.mode().iloc[0] if not values.mode().empty else "—"))
            age["Payment Preference"] = age["age_group"].map(customer.groupby("age_group", observed=True)["payment_method"].agg(lambda values: values.mode().iloc[0] if not values.mode().empty else "—"))
            shown = age.rename(columns={"age_group": "Yaş qrupu", "Revenue": "Gəlir", "Orders": "Sifariş", "Avg. Order Value": "Orta çek", "Top Category": "Ən çox seçilən kateqoriya", "Payment Preference": "Ən çox istifadə edilən ödəniş"}).copy()
            shown["Gəlir"] = shown["Gəlir"].map(money)
            shown["Orta çek"] = shown["Orta çek"].map(money)
            st.dataframe(shown, use_container_width=True, hide_index=True)
        return

    st.subheader("Ödəniş üsulları · pay və əlaqələr")
    payment = data.groupby("payment_method", as_index=False).agg(Orders=("order_id", "nunique"), Revenue=("revenue", "sum"))
    left, right = st.columns(2)
    with left:
        fig = px.pie(payment, values="Orders", names="payment_method", hole=.58, color_discrete_sequence=["#3264F5", "#19A99E", "#8266E8", "#F5A623"])
        fig.update_traces(textinfo="percent", textposition="inside")
        st.plotly_chart(style_chart(fig, dark, 350), use_container_width=True)
    with right:
        fig = px.bar(payment.sort_values("Revenue"), x="Revenue", y="payment_method", orientation="h", color="Revenue", color_continuous_scale=[[0, "#7375EC"], [1, "#18BBDD"]])
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_chart(fig, dark, 350), use_container_width=True)
    heat_cols = st.columns(3)
    matrices = [
        (pd.crosstab(data["category"], data["payment_method"], normalize="index") * 100, "Kateqoriya × ödəniş"),
        (pd.crosstab(data["city"], data["payment_method"], normalize="index") * 100, "Şəhər × ödəniş"),
        (pd.crosstab(data["age_group"], data["payment_method"], normalize="index") * 100, "Yaş qrupu × ödəniş"),
    ]
    for col, (matrix, title) in zip(heat_cols, matrices):
        with col:
            st.markdown(f"**{title}**")
            fig = px.imshow(matrix.fillna(0), text_auto=".0f", aspect="auto", color_continuous_scale="Blues", labels={"x": "Ödəniş", "y": "Qrup", "color": "%"})
            st.plotly_chart(style_chart(fig, dark, 315), use_container_width=True)


try:
    raw = load_source()
    clean = prepare_dataframe(raw)
except Exception as exc:
    st.error(f"Məlumat yüklənmədi: {exc}")
    st.stop()

with st.sidebar:
    st.markdown('<div class="side-logo"><svg viewBox="0 0 48 48" aria-hidden="true"><path d="M5 8h5l4 23a4 4 0 0 0 4 3h17a4 4 0 0 0 4-3l4-15H12"/><circle cx="19" cy="40" r="2.5"/><circle cx="35" cy="40" r="2.5"/></svg></div>', unsafe_allow_html=True)
    if "dark_mode" not in st.session_state:
        st.session_state.dark_mode = True
    if st.button(" ", icon=":material/light_mode:" if st.session_state.dark_mode else ":material/dark_mode:", help="Açıq / tünd görünüş", use_container_width=True, key="theme_toggle"):
        st.session_state.dark_mode = not st.session_state.dark_mode
        st.rerun()
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    if "nav_page" not in st.session_state or st.session_state.nav_page not in NAV:
        st.session_state.nav_page = "Overview"
    for target, (icon, title) in NAV.items():
        if st.button(" ", icon=f":material/{icon}:", help=title, type="primary" if st.session_state.nav_page == target else "secondary", use_container_width=True, key=f"nav_{target}"):
            st.session_state.nav_page = target
            st.rerun()
    page = st.session_state.nav_page

style_page(st.session_state.dark_mode)
filtered, dark = header_filters(clean, st.session_state.dark_mode)
st.caption(f"{filtered['order_id'].nunique():,} sifariş · {filtered['order_date'].min():%Y-%m-%d} — {filtered['order_date'].max():%Y-%m-%d}")

if page == "Overview":
    show_overview(filtered, dark, raw, clean)
elif page == "Trends":
    show_trends(filtered, dark)
elif page == "Categories":
    show_categories(filtered, dark)
elif page == "Geography":
    show_geography(filtered, dark)
elif page == "Delivery":
    show_delivery(filtered, dark)
elif page == "Customers":
    show_customers_payments(filtered, dark, payments_only=False)
elif page == "Payments":
    show_customers_payments(filtered, dark, payments_only=True)

