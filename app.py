"""ShishuCanvas Purchase Predictor - Streamlit dashboard.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from src import predict as P

st.set_page_config(
    page_title="ShishuCanvas Purchase Predictor",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
    :root {
      --bg:#07080d; --surface:#101321; --surface2:#151a2b; --surface3:#1b2035;
      --border:rgba(151,157,205,.23); --text:#f3f3fb; --muted:#9a9db6;
      --purple:#8b5cf6; --violet:#a78bfa; --blue:#6477ff; --pink:#c084fc;
      --radius:17px;
    }
    html, body, [class*="css"] { font-family:'Manrope',sans-serif !important; }
    .stApp { background:radial-gradient(ellipse at 78% 0%,rgba(91,69,180,.13),transparent 36%),linear-gradient(135deg,#080910 0%,#0b0e19 58%,#090a12 100%); color:var(--text); }
    [data-testid="stAppViewContainer"] { background:transparent; }
    [data-testid="stHeader"] { background:rgba(7,8,13,.72) !important; height:3.1rem; z-index:999990; }
    [data-testid="stDecoration"], [data-testid="stStatusWidget"], #MainMenu, footer { display:none !important; }
    /* Keep the native header toolbar mounted: it may contain the sidebar toggle. */
    [data-testid="stToolbar"] { visibility:visible !important; opacity:1 !important; }
    /* Keep Streamlit's real sidebar toggle visible and clickable. */
    [data-testid="stHeader"] button, [data-testid="stSidebarCollapseButton"] button,
    [data-testid="stSidebarCollapsedControl"] button, [data-testid="stExpandSidebarButton"] button {
      display:inline-flex !important; visibility:visible !important; opacity:1 !important;
      pointer-events:auto !important; color:#e7e7fb !important; background:#171b2b !important;
      border:1px solid rgba(151,157,205,.32) !important; border-radius:10px !important;
      width:2.35rem !important; height:2.35rem !important; box-shadow:0 0 18px rgba(124,91,255,.14) !important;
    }
    [data-testid="stHeader"] button svg, [data-testid="stSidebarCollapseButton"] button svg,
    [data-testid="stSidebarCollapsedControl"] button svg, [data-testid="stExpandSidebarButton"] button svg { color:#e7e7fb !important; fill:currentColor !important; }
    /* Robust collapsed-sidebar opener: Streamlit versions differ in DOM structure. */
    [data-testid="stSidebarCollapsedControl"] {
      display:flex !important; visibility:visible !important; opacity:1 !important;
      pointer-events:auto !important; position:fixed !important; top:.55rem !important;
      left:.65rem !important; z-index:1000005 !important;
    }
    [data-testid="stSidebarCollapsedControl"] button,
    [data-testid="stSidebarCollapseButton"] button,
    [data-testid="stExpandSidebarButton"],
    button[kind="header"] {
      display:inline-flex !important; visibility:visible !important; opacity:1 !important;
      pointer-events:auto !important; position:relative !important; z-index:1000006 !important;
      color:#f3f0ff !important; background:linear-gradient(145deg,#24213e,#171a2b) !important;
      border:1px solid rgba(167,139,250,.55) !important; border-radius:10px !important;
      min-width:2.35rem !important; min-height:2.35rem !important;
      box-shadow:0 0 18px rgba(139,92,246,.28) !important;
    }
    [data-testid="stSidebarCollapsedControl"] svg,
    [data-testid="stSidebarCollapseButton"] svg,
    [data-testid="stExpandSidebarButton"] svg,
    button[kind="header"] svg {
      display:block !important; visibility:visible !important; opacity:1 !important;
      color:#f3f0ff !important; fill:currentColor !important; stroke:currentColor !important;
    }
    /* Explicitly target Streamlit's accessible sidebar toggle buttons.
       The opener may be the button itself, not a child of the test-id wrapper. */
    button[aria-label="Open sidebar"],
    button[aria-label="Close sidebar"],
    button[title="Open sidebar"],
    button[title="Close sidebar"] {
      display:inline-flex !important;
      visibility:visible !important;
      opacity:1 !important;
      pointer-events:auto !important;
      align-items:center !important;
      justify-content:center !important;
      min-width:2.5rem !important;
      min-height:2.5rem !important;
      color:#f3f0ff !important;
      background:linear-gradient(145deg,#24213e,#171a2b) !important;
      border:1px solid rgba(167,139,250,.65) !important;
      border-radius:10px !important;
      box-shadow:0 0 18px rgba(139,92,246,.32) !important;
      z-index:1000007 !important;
    }
    button[aria-label="Open sidebar"] {
      position:fixed !important;
      top:.55rem !important;
      left:.65rem !important;
    }
    button[aria-label="Open sidebar"] svg,
    button[aria-label="Close sidebar"] svg,
    button[title="Open sidebar"] svg,
    button[title="Close sidebar"] svg {
      display:block !important;
      visibility:visible !important;
      opacity:1 !important;
      color:#f3f0ff !important;
      fill:currentColor !important;
      stroke:currentColor !important;
    }
    /* Keep the expand control above the app header and content after collapse. */
    [data-testid="stSidebarCollapsedControl"] * { pointer-events:auto !important; }
    .block-container { max-width:1600px; padding:1.25rem 2rem 2.5rem; }
    h1,h2,h3,h4,h5 { font-family:'Manrope',sans-serif !important; color:var(--text) !important; letter-spacing:-.035em; }
    h1 { font-size:1.8rem !important; font-weight:750 !important; }
    h2 { font-size:1.14rem !important; font-weight:700 !important; }
    h3 { font-size:1rem !important; font-weight:700 !important; }
    p,li,label,.stMarkdown { color:#e4e5f2; }
    [data-testid="stCaptionContainer"],.stCaption { color:var(--muted) !important; font-size:.76rem !important; }
    hr { border-color:var(--border) !important; }
    /* Sidebar */
    [data-testid="stSidebar"] { background:linear-gradient(180deg,#101322 0%,#0c0f1b 100%) !important; border-right:1px solid var(--border); }
    [data-testid="stSidebar"] > div:first-child { padding:1.2rem .85rem; }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap:.65rem; }
    [data-testid="stSidebar"] [data-testid="stRadio"] > div { gap:.48rem; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
      display:flex; align-items:center; min-height:2.75rem; padding:.55rem .75rem;
      border:1px solid transparent; border-radius:11px; background:transparent;
      color:#b9bdd2 !important; font-size:.84rem; font-weight:600; transition:all .18s ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:#1a1e31; border-color:var(--border); color:white !important; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
      color:#fff !important; border-color:rgba(143,111,255,.48);
      background:linear-gradient(100deg,rgba(113,88,255,.28),rgba(113,88,255,.08));
      box-shadow:0 0 20px rgba(111,82,255,.2),inset 0 0 16px rgba(126,91,255,.1);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] input { display:none; }
    [data-testid="stSidebar"] [data-testid="stMetric"] { background:#14192a; border-color:var(--border); padding:.7rem .8rem; }
    .brand-row { display:flex; align-items:center; gap:.7rem; padding:.25rem .25rem .9rem; }
    .brand-mark { width:36px;height:36px;display:grid;place-items:center;border-radius:10px;background:linear-gradient(140deg,#8e7bff,#5943db);box-shadow:0 0 22px rgba(124,92,255,.5); }
    .brand-mark svg { width:24px;height:24px; }
    .brand-name { font-size:1rem;font-weight:800;letter-spacing:-.045em;color:#f7f7ff;line-height:1.1; }
    .brand-caption { font-size:.57rem;letter-spacing:.14em;color:#999bb8;font-weight:700;margin-top:.2rem; }
    /* Header */
    .top-title { font-size:1.35rem;font-weight:750;letter-spacing:-.045em;color:#f4f4fc;padding:.35rem 0; }
    .top-meta { display:flex;justify-content:flex-end;align-items:center;gap:.75rem;color:#c6c8dc;font-size:1.1rem;padding:.35rem 0; }
    .avatar { display:grid;place-items:center;width:32px;height:32px;border-radius:50%;background:linear-gradient(135deg,#b9a6ff,#5142ad);border:2px solid rgba(207,195,255,.7);color:#fff;font-size:.72rem;font-weight:800; }
    [data-testid="stTextInput"] input { background:#171b2b !important;border:1px solid rgba(151,157,205,.25) !important;border-radius:12px !important;color:#f5f4ff !important;min-height:2.55rem; }
    [data-testid="stTextInput"] input::placeholder { color:#8589a5 !important; }
    /* Cards */
    [data-testid="stVerticalBlockBorderWrapper"] { background:linear-gradient(145deg,rgba(20,24,42,.98),rgba(13,16,29,.98)) !important;border:1px solid var(--border) !important;border-radius:var(--radius) !important;box-shadow:0 10px 30px rgba(0,0,0,.22),inset 0 1px 0 rgba(255,255,255,.025); }
    [data-testid="stMetric"] { background:linear-gradient(145deg,#191e33,#111626);border:1px solid rgba(151,157,205,.22);border-radius:15px;padding:.9rem 1rem;box-shadow:0 8px 24px rgba(0,0,0,.16); }
    [data-testid="stMetricLabel"] { color:#c1c3d8 !important;font-size:.76rem !important;font-weight:600; }
    [data-testid="stMetricValue"] { color:#f8f7ff !important;font-family:'Manrope',sans-serif;font-size:1.75rem !important;font-weight:800;letter-spacing:-.05em; }
    [data-testid="stMetricDelta"] { color:#b39aff !important; }
    /* Widgets */
    [data-testid="stWidgetLabel"] label,.stRadio label,.stCheckbox label { color:#d7d8e9 !important;font-size:.82rem !important; }
    [data-baseweb="select"] > div,[data-testid="stNumberInput"] input,[data-testid="stTextArea"] textarea,
    [data-testid="stFileUploader"] section { background:#171b2b !important;color:#f3f3fb !important;border:1px solid rgba(151,157,205,.25) !important;border-radius:10px !important; }
    [data-baseweb="select"] span,[role="option"] { color:#f3f3fb !important; }
    [data-baseweb="popover"],[data-baseweb="menu"] { background:#171b2b !important;border:1px solid var(--border) !important; }
    input,textarea { color-scheme:dark; }
    .stButton > button,.stDownloadButton > button,[data-testid="stFormSubmitButton"] > button {
      min-height:2.55rem;border-radius:10px;background:linear-gradient(110deg,#7658ed,#8c55e9) !important;
      color:white !important;border:1px solid rgba(185,157,255,.48) !important;font-weight:700;
      box-shadow:0 7px 20px rgba(108,76,230,.22);transition:all .18s ease;
    }
    .stButton > button:hover,.stDownloadButton > button:hover,[data-testid="stFormSubmitButton"] > button:hover { filter:brightness(1.12);transform:translateY(-1px);box-shadow:0 9px 24px rgba(108,76,230,.32); }
    [data-testid="stTabs"] [data-baseweb="tab-list"] { gap:.35rem;background:#14182a;border:1px solid var(--border);border-radius:12px;padding:.3rem; }
    [data-testid="stTabs"] button[data-baseweb="tab"] { color:#aeb1ca;border-radius:9px;padding:.55rem .9rem;font-weight:650; }
    [data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] { color:white;background:#282448; }
    [data-testid="stTabs"] [data-baseweb="tab-highlight"] { background:#9275ff; }
    [data-testid="stExpander"] { background:#14182a;border:1px solid var(--border);border-radius:12px;overflow:hidden; }
    [data-testid="stExpander"] summary { color:#f0efff;font-weight:650; }
    [data-testid="stAlert"] { background:#1a1d31;border:1px solid var(--border);border-radius:11px;color:#eee; }
    [data-testid="stProgressBar"] > div > div > div { background:linear-gradient(90deg,#6c5ce7,#b26aff);border-radius:99px; }
    [data-testid="stProgressBar"] > div { background:#252940;border-radius:99px; }
    [data-testid="stDataFrame"],[data-testid="stTable"] { border:1px solid var(--border);border-radius:11px;overflow:hidden; }
    [data-testid="stFileUploaderDropzone"] { background:#15192a;border:1px dashed #5c568b;border-radius:11px; }
    .eyebrow { color:#a78bfa;font-size:.68rem;font-weight:800;letter-spacing:.16em;text-transform:uppercase;margin:.1rem 0 .25rem; }
    .muted-line { color:#999db8;font-size:.78rem; }
    .stage-pill { display:inline-flex;align-items:center;padding:.34rem .72rem;border-radius:999px;background:rgba(139,92,246,.16);border:1px solid rgba(167,139,250,.4);color:#c8b8ff;font-size:.78rem;font-weight:700; }
    .chart-title { font-size:.98rem;font-weight:750;color:#f4f3ff;letter-spacing:-.025em; }
    .chart-subtitle { color:#9296b1;font-size:.72rem;margin-top:.18rem; }
    .kpi-note { color:#9b9fba;font-size:.68rem; }
    @media(max-width:900px) { .block-container{padding:1rem 1rem 2rem;} }
    @media(max-width:640px) { .block-container{padding:.85rem .7rem 1.5rem;} h1{font-size:1.5rem !important;} [data-testid="stMetricValue"]{font-size:1.4rem !important;} }
    </style>
    """,
    unsafe_allow_html=True,
)

INFO = P.load_info()
CATS = INFO["stages"]["stage3_checkout"]["categories"]

# ------------------------------------------------------------------ form defaults / presets
DEFAULTS = dict(
    traffic_source="meta_ads", device_type="mobile", operating_system="Android", browser="Facebook_InApp",
    region="Dhaka", hour_of_day=21, day_of_week="Tuesday", visit_number=1, days_since_last_visit=3,
    product_page_views=6, category_page_views=2, informational_page_views=0, unique_product_views=4,
    viewed_hero_product=True, product_page_duration_seconds=120, scroll_depth_max_pct=55,
    browse_duration_seconds=150, add_to_cart_count=0, remove_from_cart_count=0, cart_value_bdt=0,
    checkout_started=False, checkout_step_count=0, checkout_duration_seconds=0,
)
PRESETS = {
    "Casual browser (first visit, from Meta ad)": {},
    "Returning visitor with items in cart": dict(
        traffic_source="direct", device_type="mobile", operating_system="Android", browser="Chrome",
        visit_number=3, days_since_last_visit=2, product_page_views=14, category_page_views=3,
        unique_product_views=9, product_page_duration_seconds=430, scroll_depth_max_pct=78,
        browse_duration_seconds=520, add_to_cart_count=2, cart_value_bdt=2400),
    "Checkout in progress (cart + payment step)": dict(
        traffic_source="direct", device_type="mobile", operating_system="Android", browser="Chrome",
        visit_number=2, days_since_last_visit=1, product_page_views=10, category_page_views=2,
        unique_product_views=7, product_page_duration_seconds=380, scroll_depth_max_pct=82,
        browse_duration_seconds=450, add_to_cart_count=2, cart_value_bdt=2200,
        checkout_started=True, checkout_step_count=3, checkout_duration_seconds=110),
}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def apply_preset():
    name = st.session_state["preset_choice"]
    for k, v in {**DEFAULTS, **PRESETS[name]}.items():
        st.session_state[k] = v


# ------------------------------------------------------------------ sidebar navigation
LOGO = """<div class='brand-mark'><svg viewBox='0 0 48 48' xmlns='http://www.w3.org/2000/svg'><path d='M10 8.5C10 6.6 11.6 5 13.5 5H39v25.5C39 36.3 33.3 42 27.5 42H9V17.5C9 12.5 13 8.5 18 8.5h13v7H19c-1.7 0-3 1.3-3 3v15h11.5c2.5 0 4.5-2 4.5-4.5V12H13.5C11.6 12 10 10.4 10 8.5Z' fill='white'/><path d='M22 19h10v9c0 2.2-1.8 4-4 4h-6V19Z' fill='#b6a5ff'/></svg></div>"""
with st.sidebar:
    st.markdown(f"<div class='brand-row'>{LOGO}<div><div class='brand-name'>ShishuCanvas</div><div class='brand-caption'>PURCHASE INTELLIGENCE</div></div></div>", unsafe_allow_html=True)
    st.markdown("<div class='muted-line' style='padding:.2rem .4rem .45rem'>WORKSPACE</div>", unsafe_allow_html=True)
    page_options = ["Dashboard", "Predict one visitor", "Batch (CSV)", "Model performance", "About & limits"]
    active_page = st.radio("Navigation", page_options, index=0, label_visibility="collapsed", key="active_page")
    st.markdown("<div style='height:.4rem'></div>", unsafe_allow_html=True)
    st.markdown("<div class='muted-line' style='padding:.2rem .4rem'>MODEL SNAPSHOT</div>", unsafe_allow_html=True)
    st.metric("Training sessions", f"{INFO['n_rows']:,}")
    st.metric("Purchase rate", f"{INFO['positive_rate']:.2%}")
    st.markdown(f"<div class='muted-line' style='padding:.4rem'>● &nbsp; {len(P.STAGE_ORDER)} prediction stages</div>", unsafe_allow_html=True)
    st.markdown("<div style='height:1px;background:rgba(151,157,205,.18);margin:.6rem 0'></div><div class='muted-line' style='padding:.2rem .4rem'>ShishuCanvas · ML Dashboard</div>", unsafe_allow_html=True)


def render_page_brand():
    st.markdown(f"<div class='brand-row' style='padding:.1rem 0 .6rem'>{LOGO}<div><div class='brand-caption'>SHISHUCANVAS</div><div class='brand-name' style='font-size:1.05rem'>Purchase Intelligence</div></div></div>", unsafe_allow_html=True)


def plot_layout(fig, height=280, showlegend=True):
    fig.update_layout(
        height=height, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family='Manrope, sans-serif', color='#bfc1d8', size=10),
        margin=dict(l=8,r=8,t=10,b=8), showlegend=showlegend,
        legend=dict(orientation='h',yanchor='bottom',y=1.02,x=0,font=dict(size=9,color='#bfc1d8')),
        xaxis=dict(showgrid=False,zeroline=False,tickfont=dict(size=9,color='#9296b1'),linecolor='rgba(151,157,205,.13)'),
        yaxis=dict(showgrid=True,gridcolor='rgba(151,157,205,.13)',zeroline=False,tickfont=dict(size=9,color='#9296b1'),linecolor='rgba(151,157,205,.13)'),
        hoverlabel=dict(bgcolor='#1b1d32',bordercolor='#6e61b6',font=dict(color='#fff',family='Manrope')),
    )
    return fig


def card_heading(title, subtitle=None):
    sub = f"<div class='chart-subtitle'>{subtitle}</div>" if subtitle else ""
    st.markdown(f"<div class='chart-title'>{title}</div>{sub}", unsafe_allow_html=True)

# ------------------------------------------------------------------ dashboard
if active_page == "Dashboard":
    # Compact application header inspired by the supplied reference.
    h1, h2, h3 = st.columns([1.0, 1.65, .72], vertical_alignment="center")
    with h1:
        st.markdown("<div class='top-title'>Dashboard</div>", unsafe_allow_html=True)
    with h2:
        search_term = st.text_input("Search dashboard", placeholder="⌕   Search metrics, sources, regions...", label_visibility="collapsed", key="dashboard_search")
    with h3:
        st.markdown("<div class='top-meta'><span>✉</span><span>♧</span><span class='avatar'>SC</span></div>", unsafe_allow_html=True)

    df = pd.read_csv(P.ROOT / "data" / "shishucanvas-dataset.csv")
    metrics = P.load_metrics()
    total = len(df)
    purchases = int(df["purchase"].sum())
    purchase_rate = purchases / total if total else 0
    cart_sessions = int((df["add_to_cart_count"] > 0).sum())
    checkout_sessions = int((df["checkout_started"] > 0).sum())
    avg_cart = float(df.loc[df["cart_value_bdt"] > 0, "cart_value_bdt"].mean()) if (df["cart_value_bdt"] > 0).any() else 0

    # Dataset-backed monthly trend: sessions, cart sessions, purchases.
    monthly = df.groupby("visit_month").agg(
        Sessions=("session_id","count"),
        Add_to_cart=("add_to_cart_count",lambda x: int((x>0).sum())),
        Purchases=("purchase","sum")
    ).reindex(range(1,13),fill_value=0)

    def spark_svg(values, color="#8b78ff", fill=True):
        vals=[float(v) for v in values]
        if not vals: vals=[0,0]
        lo,hi=min(vals),max(vals); span=(hi-lo) or 1
        pts=[]
        for i,v in enumerate(vals):
            x=4+i*(112/max(len(vals)-1,1)); y=34-(v-lo)/span*27
            pts.append(f"{x:.1f},{y:.1f}")
        line=" ".join(pts)
        area=f"4,38 {line} 116,38" if fill else ""
        fill_svg=f"<polygon points='{area}' fill='{color}' opacity='.15'/>" if fill else ""
        return f"<svg viewBox='0 0 120 42' width='100%' height='42' preserveAspectRatio='none'>{fill_svg}<polyline points='{line}' fill='none' stroke='{color}' stroke-width='2.4' stroke-linecap='round' stroke-linejoin='round'/><circle cx='{pts[-1].split(',')[0]}' cy='{pts[-1].split(',')[1]}' r='2.7' fill='{color}' stroke='#f4edff' stroke-width='1'/></svg>"

    returning_rate=float(df["is_returning_visitor"].mean()) if "is_returning_visitor" in df else 0
    metric_specs=[
        ("Total Sessions",f"{total:,}","Dataset sessions",spark_svg(monthly["Sessions"].tolist(),"#7882ff")),
        ("Purchase Rate",f"{purchase_rate:.1%}","Sessions converted",spark_svg(monthly["Purchases"].tolist(),"#b16cff")),
        ("Add-to-Cart",f"{cart_sessions:,}","Sessions with cart activity",spark_svg(monthly["Add_to_cart"].tolist(),"#8b72ff")),
        ("Returning Visitors",f"{returning_rate:.1%}","Returning session share",spark_svg(df.groupby("visit_month")["is_returning_visitor"].mean().reindex(range(1,13),fill_value=0).tolist(),"#a47bff",False)),
    ]
    metric_cols=st.columns(4,gap="medium")
    for col,(label,value,note,spark) in zip(metric_cols,metric_specs):
        with col:
            st.markdown(f"<div style='background:linear-gradient(145deg,#191e33,#111626);border:1px solid rgba(151,157,205,.25);border-radius:16px;padding:15px 16px 10px;min-height:145px;box-shadow:0 8px 24px rgba(0,0,0,.18)'><div style='display:flex;justify-content:space-between;align-items:center;color:#c4c6db;font-size:.76rem;font-weight:650'><span>{label}</span><span style='color:#777b9b'>•••</span></div><div style='font-family:Manrope,sans-serif;color:#faf9ff;font-size:1.65rem;font-weight:800;letter-spacing:-.05em;margin-top:7px'>{value}</div><div style='height:42px;margin-top:1px'>{spark}</div><div style='color:#9296b1;font-size:.66rem;margin-top:1px'>{note}</div></div>",unsafe_allow_html=True)
    month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    trend_col, source_col = st.columns([2.05, .95], gap="medium")
    with trend_col:
        with st.container(border=True):
            card_heading("Main Analytics Overview", "Monthly visitor activity across the purchase funnel")
            fig = go.Figure()
            series = [("Sessions",monthly["Sessions"].tolist(),"#7180ff"),("Add to cart",monthly["Add_to_cart"].tolist(),"#a36bff"),("Purchases",monthly["Purchases"].tolist(),"#c084fc")]
            for name, vals, color in series:
                fig.add_trace(go.Scatter(x=month_names,y=vals,name=name,mode='lines+markers',line=dict(color=color,width=2.6,shape='spline'),marker=dict(size=5,color=color,line=dict(color='#e7dcff',width=1)),fill='tozeroy' if name=="Sessions" else None,fillcolor='rgba(113,128,255,.09)',hovertemplate='%{x}<br>'+name+': %{y:,}<extra></extra>'))
            plot_layout(fig, height=310)
            fig.update_yaxes(rangemode='tozero')
            st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False,"responsive":True})
    with source_col:
        with st.container(border=True):
            card_heading("Top Traffic Sources", "Share of sessions")
            src = df["traffic_source"].fillna("Unknown").value_counts().head(5)
            pie = go.Figure(go.Pie(labels=src.index,values=src.values,hole=.66,sort=False,
                marker=dict(colors=["#6f7cff","#9b6cff","#c084fc","#7560d9","#4b55a8"],line=dict(color='#171a2a',width=2)),
                textinfo='none',hovertemplate='%{label}<br>%{percent}<extra></extra>'))
            pie.update_layout(height=220,paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',showlegend=False,margin=dict(l=0,r=0,t=8,b=0))
            st.plotly_chart(pie,use_container_width=True,config={"displayModeBar":False})
            for label,value in src.head(3).items():
                c1,c2=st.columns([4,1]); c1.markdown(f"<span style='color:#c8c9dd;font-size:.72rem'>● &nbsp;{label.replace('_',' ').title()}</span>",unsafe_allow_html=True); c2.markdown(f"<span style='color:#aeb0c7;font-size:.72rem'>{value/total:.0%}</span>",unsafe_allow_html=True)

    # Lower dashboard row mirrors the reference's table, compact bars and geo panel.
    lower1,lower2,lower3 = st.columns([1.18,.78,1.18],gap="medium")
    with lower1:
        with st.container(border=True):
            card_heading("Purchase Funnel", "Session volume by observed event")
            funnel = [("Browse sessions",total),("Added to cart",cart_sessions),("Checkout started",checkout_sessions),("Purchased",purchases)]
            for label,value in funnel:
                a,b=st.columns([2.2,1]); a.markdown(f"<div style='font-size:.75rem;color:#c8c9dc;padding:.28rem 0'>{label}</div>",unsafe_allow_html=True); b.markdown(f"<div style='font-size:.75rem;color:#f0edff;text-align:right;padding:.28rem 0'>{value:,}</div>",unsafe_allow_html=True)
                st.progress(value/total if total else 0)
    with lower2:
        with st.container(border=True):
            card_heading("Device Activity", "Sessions by device")
            devices=df["device_type"].fillna("Unknown").value_counts()
            bar=go.Figure(go.Bar(x=devices.index.str.title(),y=devices.values,marker=dict(color=["#7968f4","#a56bfa","#4d5bb7"]),hovertemplate='%{x}: %{y:,}<extra></extra>'))
            plot_layout(bar,height=220,showlegend=False); bar.update_layout(bargap=.48)
            st.plotly_chart(bar,use_container_width=True,config={"displayModeBar":False})
    with lower3:
        with st.container(border=True):
            card_heading("Visitor Locations", "Top regions in the dataset")
            regions=df["region"].fillna("Unknown").value_counts().head(6)
            loc=go.Figure(go.Bar(x=regions.values,y=regions.index,orientation='h',marker=dict(color=["#7769f5","#8469ed","#986df0","#a978f4","#765fce","#5e5bb0"]),hovertemplate='%{y}: %{x:,}<extra></extra>'))
            plot_layout(loc,height=220,showlegend=False); loc.update_layout(yaxis=dict(autorange='reversed',showgrid=False,tickfont=dict(size=9,color='#c4c5d8')),xaxis=dict(showgrid=True,gridcolor='rgba(151,157,205,.13)',tickfont=dict(size=8,color='#9296b1')),bargap=.42)
            st.plotly_chart(loc,use_container_width=True,config={"displayModeBar":False})

    with st.container(border=True):
        card_heading("Model Performance", "Held-out test metrics for each prediction stage")
        rows=[]
        for stage in P.STAGE_ORDER:
            test=metrics[stage]["test_metrics"]
            rows.append({"Prediction stage":P.STAGE_LABELS[stage],"Model":metrics[stage]["selected_model"],"ROC-AUC":test["roc_auc"],"PR-AUC":test["pr_auc"],"Precision":test["precision"],"Recall":test["recall"]})
        table=pd.DataFrame(rows)
        st.dataframe(table.style.format({c:"{:.3f}" for c in table.columns[2:]}),use_container_width=True,hide_index=True)
        st.caption(f"Training data: {INFO['n_rows']:,} sessions · Model trained: {INFO['trained_at_utc'][:10]} · Data is simulated, not live WooCommerce traffic.")

# ------------------------------------------------------------------ tab 1: single prediction
if active_page == "Predict one visitor":
    render_page_brand()
    st.selectbox("Load an example session", list(PRESETS), key="preset_choice", on_change=apply_preset)

    left, right = st.columns([3, 2], gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Visitor & traffic")
            c1, c2, c3 = st.columns(3)
            c1.selectbox("Traffic source", CATS["traffic_source"], key="traffic_source")
            c2.selectbox("Device", CATS["device_type"], key="device_type")
            c3.selectbox("Operating system", CATS["operating_system"], key="operating_system")
            c4, c5, c6 = st.columns(3)
            c4.selectbox("Browser", CATS["browser"], key="browser")
            c5.selectbox("Region", CATS["region"], key="region")
            c6.selectbox("Day of week", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
                         key="day_of_week")
            c7, c8, c9 = st.columns(3)
            c7.slider("Hour of day (Dhaka)", 0, 23, key="hour_of_day")
            c8.number_input("Visit number", 1, 100, key="visit_number", help="1 = first ever visit")
            c9.number_input("Days since last visit", 0, 365, key="days_since_last_visit",
                            disabled=st.session_state["visit_number"] <= 1)

        with st.container(border=True):
            st.subheader("Browsing behaviour")
            b1, b2, b3 = st.columns(3)
            b1.number_input("Product page views", 0, 500, key="product_page_views")
            b2.number_input("Category page views", 0, 200, key="category_page_views")
            b3.number_input("Info page views", 0, 100, key="informational_page_views")
            b4, b5, b6 = st.columns(3)
            b4.number_input("Unique products viewed", 0, 500, key="unique_product_views")
            b5.number_input("Time on product pages (s)", 0, 20000, key="product_page_duration_seconds")
            b6.number_input("Total browsing time (s)", 0, 40000, key="browse_duration_seconds")
            b7, b8 = st.columns(2)
            b7.slider("Max scroll depth (%)", 0, 100, key="scroll_depth_max_pct")
            b8.checkbox("Viewed the hero product", key="viewed_hero_product")

        with st.expander("Cart", expanded=st.session_state["add_to_cart_count"] > 0):
            k1, k2, k3 = st.columns(3)
            k1.number_input("Add-to-cart events", 0, 50, key="add_to_cart_count")
            k2.number_input("Remove-from-cart events", 0, 50, key="remove_from_cart_count")
            k3.number_input("Cart value (BDT)", 0, 200000, step=50, key="cart_value_bdt")
            st.caption(f"Items currently in cart: "
                       f"{max(st.session_state['add_to_cart_count'] - st.session_state['remove_from_cart_count'], 0)}")

        with st.expander("Checkout", expanded=st.session_state["checkout_started"]):
            h1, h2, h3 = st.columns(3)
            h1.checkbox("Checkout started", key="checkout_started")
            h2.slider("Checkout steps reached", 0, 3, key="checkout_step_count",
                      help="1 = checkout page, 2 = billing/shipping filled, 3 = payment method chosen")
            h3.number_input("Time in checkout (s)", 0, 5000, key="checkout_duration_seconds")

        submitted = st.button("Run purchase prediction", type="primary", use_container_width=True)
        if submitted:
            st.session_state["prediction_submitted"] = True

    with right:
        s = st.session_state
        session = {
            "traffic_source": s.traffic_source, "device_type": s.device_type,
            "operating_system": s.operating_system, "browser": s.browser, "region": s.region,
            "hour_of_day": s.hour_of_day, "day_of_week": s.day_of_week, "visit_number": s.visit_number,
            "days_since_last_visit": s.days_since_last_visit if s.visit_number > 1 else float("nan"),
            "product_page_views": s.product_page_views, "category_page_views": s.category_page_views,
            "informational_page_views": s.informational_page_views,
            "unique_product_views": s.unique_product_views, "viewed_hero_product": int(s.viewed_hero_product),
            "product_page_duration_seconds": s.product_page_duration_seconds,
            "browse_duration_seconds": s.browse_duration_seconds, "scroll_depth_max_pct": s.scroll_depth_max_pct,
            "add_to_cart_count": s.add_to_cart_count, "remove_from_cart_count": s.remove_from_cart_count,
            "cart_value_bdt": s.cart_value_bdt, "checkout_started": int(s.checkout_started),
            "checkout_step_count": s.checkout_step_count, "checkout_duration_seconds": s.checkout_duration_seconds,
        }
        st.subheader("Prediction")
        if not st.session_state.get("prediction_submitted", False):
            st.info("Enter the visitor session details, then select Run purchase prediction.")
        else:
            try:
                res = P.predict_session(session)
            except P.InputValidationError as exc:
                for msg in exc.problems:
                    st.error(msg)
                st.info("Fix the values on the left to see a prediction.")
            else:
                st.markdown(f"<span class='stage-pill'>{res['stage_label']}</span>", unsafe_allow_html=True)
                st.metric("Purchase probability", f"{res['purchase_probability']:.1%}")
                st.progress(min(res["purchase_probability"], 1.0))
                st.write(f"**{res['risk_band']}** - about **{res['lift_vs_average']:.1f}x** the average session "
                         f"({res['baseline_rate']:.1%} in the training data).")
                if res["stage"] == "stage3_checkout":
                    st.caption("Checkout-stage probability is calibrated on the simulated data (about 44% of "
                               "simulated checkout sessions end in a purchase).")
                elif res["stage"] == "stage1_browse":
                    st.caption("Before the cart there is little signal in the simulated data, so browsing-stage "
                               "probabilities stay low and close together.")
                st.caption(f"Model used: {res['model']}")
                with st.expander("Features sent to the model"):
                    st.dataframe(pd.Series(res["features_used"], name="value").astype(str), width="stretch")

# ------------------------------------------------------------------ tab 2: batch
if active_page == "Batch (CSV)":
    render_page_brand()
    st.subheader("Score many sessions from a CSV")
    st.write("Upload a CSV with one row per session. Columns follow `data/shishucanvas-dataset.csv`. "
             "Cart and checkout columns are optional (missing = 0). A `purchase` column, if present, is ignored.")
    sample_path = P.ROOT / "data" / "sample_sessions.csv"
    if sample_path.exists():
        st.download_button("Download a sample CSV", sample_path.read_bytes(), "sample_sessions.csv", "text/csv")
    up = st.file_uploader("CSV file", type="csv")
    process_batch = st.button("Process uploaded CSV", type="primary", use_container_width=True) if up is not None else False
    if up is not None and process_batch:
        raw = pd.read_csv(up)
        missing = P.check_batch_columns(raw)
        if missing:
            st.error("Missing required columns: " + ", ".join(missing))
        else:
            try:
                scored = P.predict_frame(raw)
            except P.InputValidationError as exc:
                st.error(str(exc))
            else:
                scored["stage"] = scored["stage"].map(P.STAGE_LABELS)
                show = [c for c in ["session_id", "stage", "purchase_probability", "risk_band", "lift_vs_average"]
                        if c in scored.columns]
                st.success(f"Scored {len(scored):,} sessions.")
                m1, m2, m3 = st.columns(3)
                m1.metric("Average probability", f"{scored['purchase_probability'].mean():.1%}")
                m2.metric("Highest probability", f"{scored['purchase_probability'].max():.1%}")
                m3.metric("Sessions rated High or above", f"{scored['risk_band'].isin(['High', 'Very high']).sum():,}")
                st.bar_chart(scored["stage"].value_counts(), horizontal=True)
                st.dataframe(scored[show].sort_values("purchase_probability", ascending=False),
                             width="stretch", hide_index=True)
                out = raw.copy()
                out["stage"] = scored["stage"].values
                out["purchase_probability"] = scored["purchase_probability"].values
                out["risk_band"] = scored["risk_band"].values
                st.download_button("Download results", out.to_csv(index=False).encode(),
                                   "scored_sessions.csv", "text/csv")

# ------------------------------------------------------------------ tab 3: performance
if active_page == "Model performance":
    render_page_brand()
    st.subheader("How well do the models work?")
    st.caption("All numbers come from a held-out 20% test split of the **simulated** dataset "
               "(4,000 sessions, 87 purchases). Models were chosen by 5-fold cross-validation on the training split only.")
    metrics = P.load_metrics()
    rows = []
    for s in P.STAGE_ORDER:
        m = metrics[s]["test_metrics"]
        rows.append({"Stage": P.STAGE_LABELS[s], "Model": metrics[s]["selected_model"], "ROC-AUC": m["roc_auc"],
                     "PR-AUC": m["pr_auc"], "Precision": m["precision"], "Recall": m["recall"],
                     "F1": m["f1"], "Brier": m["brier"]})
    table = pd.DataFrame(rows)
    st.dataframe(table.style.format({c: "{:.3f}" for c in table.columns[2:]}), width="stretch", hide_index=True)
    st.caption(f"Random guessing would give PR-AUC ≈ {P.baseline_rate():.3f}. Precision/recall use a 0.5 cut-off; "
               "with only 2.2% purchases the browsing model never reaches 0.5, so judge it by ROC-AUC/PR-AUC.")

    cols = st.columns(3)
    for col, s in zip(cols, P.STAGE_ORDER):
        cm = metrics[s]["test_metrics"]["confusion_matrix"]
        with col:
            st.markdown(f"**{P.STAGE_LABELS[s]}**")
            st.dataframe(pd.DataFrame(cm, index=["Actual: no purchase", "Actual: purchase"],
                                      columns=["Pred: no", "Pred: yes"]), width="stretch")

    cal = P.load_calibration_report()
    if cal:
        st.markdown("**Checkout-stage calibration**")
        st.write(f"The checkout model's raw scores averaged {cal['test_mean_raw']:.0%} on test checkout sessions, "
                 f"but only {cal['test_actual_purchase_rate']:.0%} actually bought. A small logistic calibrator "
                 f"(fitted on training data only) brings the average to {cal['test_mean_calibrated']:.0%} and lowers "
                 f"the Brier score from {cal['test_brier_raw']:.3f} to {cal['test_brier_calibrated']:.3f}.")
        st.caption("The table above shows the uncalibrated model as trained in Colab (precision/recall at 0.5).")

    st.markdown("**All candidate models (test set)**")
    comp = P.load_comparison()
    comp["stage"] = comp["stage"].map(P.STAGE_LABELS)
    keep = ["stage", "model", "cv_pr_auc", "roc_auc", "pr_auc", "precision", "recall", "f1", "brier"]
    st.dataframe(comp[keep].style.format({c: "{:.3f}" for c in keep[2:]}), width="stretch", hide_index=True)

# ------------------------------------------------------------------ tab 4: about
if active_page == "About & limits":
    render_page_brand()
    st.subheader("What this project is")
    st.write("A university machine-learning project that shows a complete purchase-prediction pipeline: "
             "data → training in Google Colab → saved models → this dashboard.")
    st.subheader("Important limits")
    st.markdown(
        """
- **The data is simulated.** Browsing behaviour, cart and checkout values were generated by a script that
  mimics a Bangladeshi baby-products store (mobile-heavy traffic, Meta ads, BDT prices). It is *not* recorded
  ShishuCanvas visitor data. Accuracy on it says nothing about accuracy on real visitors.
- **The "returning visitors buy more" pattern is an assumption** built into the simulation, not something learned from real customers.
- **Checkout is nearly the answer.** In the data a purchase can only happen after checkout, so the checkout-stage model scores very high. That is why three separate models are used.
- **Only the checkout-stage probability is calibrated.** Browsing and cart probabilities are the raw outputs of gradient-boosting models; treat them mainly as a ranking of sessions.
- To use this on the real site, collect real WooCommerce session events with the same columns (see `README.md`), then retrain with the Colab notebook.
        """
    )
    st.subheader("Features per stage")
    for s in P.STAGE_ORDER:
        cfg = INFO["stages"][s]
        with st.expander(f"{P.STAGE_LABELS[s]} - {len(cfg['numeric_features']) + len(cfg['categorical_features'])} features"):
            st.write(cfg["when_used"].capitalize())
            st.code(", ".join(cfg["numeric_features"] + cfg["categorical_features"]))