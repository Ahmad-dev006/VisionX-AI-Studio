import streamlit as st


def inject_global_styles():
    st.markdown(
        """
        <style>
        :root { --visionx-bg:#F5F7FB; --visionx-card:#FFFFFF; --visionx-primary:#2563EB; --visionx-secondary:#0EA5E9; --visionx-text:#172033; --visionx-muted:#64748B; --visionx-border:#E2E8F0; }
        html, body, [class*="css"] { font-family:"Segoe UI",Inter,Arial,sans-serif; }
        .stApp { background:#F5F7FB; color:#172033; }
        [data-testid="stHeader"] { background:rgba(245,247,251,.96); border-bottom:1px solid #E2E8F0; }
        [data-testid="stToolbar"] { color:#64748B; }
        [data-testid="stSidebar"] { background:#FFFFFF; border-right:1px solid #E2E8F0; box-shadow:2px 0 14px rgba(15,23,42,.025); }
        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap:.35rem; }
        [data-testid="stSidebarUserContent"] { padding-top:1.25rem; }
        .block-container { max-width:1180px; padding-top:2rem; padding-bottom:3rem; }

        .brand-mark { width:44px;height:44px;display:grid;place-items:center;margin:0 0 10px 4px;border-radius:12px;background:#2563EB;color:#FFFFFF;font-weight:800;letter-spacing:1px;box-shadow:0 8px 22px rgba(37,99,235,.18); }
        .brand-name { margin-left:4px;font-size:21px;line-height:1.1;font-weight:750;color:#172033; }
        .brand-subtitle { margin:4px 0 14px 4px;color:#64748B;font-size:13px;letter-spacing:.08em;text-transform:uppercase; }
        .sidebar-divider { height:1px;background:#E2E8F0;margin:8px 4px 14px; }

        [data-testid="stSidebar"] [role="radiogroup"] label { border-radius:9px;margin:3px 0;padding:8px 9px;color:#64748B;border:1px solid transparent; }
        [data-testid="stSidebar"] [role="radiogroup"] label:hover { background:#EFF6FF;color:#1E40AF; }
        [data-testid="stSidebar"] [role="radiogroup"] label[data-baseweb="radio"] div:first-child { display:none; }
        [data-testid="stSidebar"] [role="radiogroup"] label p { font-size:14px; }
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background:#EFF6FF;color:#1D4ED8;border-color:#BFDBFE;font-weight:650; }
        .sidebar-footer { position:fixed;bottom:24px;left:24px;color:#94A3B8;font-size:10px;letter-spacing:.12em; }
        .sidebar-footer span { color:#2563EB; }

        h1,h2,h3,h4,h5,h6,p,label,span { color:inherit; }
        h1,h2,h3 { color:#172033 !important; }
        .page-header { margin-bottom:20px; }
        .page-header h1 { margin:0 0 6px;font-size:34px;letter-spacing:-.03em; }
        .page-header p { margin:0;color:#64748B;font-size:15px; }

        [data-testid="stMetric"] { background:#FFFFFF;border:1px solid #E2E8F0;border-radius:14px;padding:16px 18px;box-shadow:0 3px 12px rgba(15,23,42,.035); }
        [data-testid="stMetricLabel"] { color:#64748B; }
        [data-testid="stMetricValue"] { color:#172033;font-size:26px; }

        .section-heading { margin:26px 0 12px;color:#475569;font-size:13px;font-weight:700;text-transform:uppercase;letter-spacing:.12em; }
        .overview-panel { background:#FFFFFF;border:1px solid #E2E8F0;border-radius:14px;padding:20px 22px;color:#64748B;line-height:1.7;box-shadow:0 3px 12px rgba(15,23,42,.035); }
        .overview-panel strong { color:#172033; }

        .module-card { min-height:154px;margin-bottom:14px;border-radius:14px;padding:18px 20px;border:1px solid #E2E8F0;background:#FFFFFF;box-shadow:0 3px 12px rgba(15,23,42,.035); }
        .active-card { background:#F8FBFF;border-color:#BFDBFE; }
        .future-card { background:#FFFFFF; }
        .module-top { display:flex;justify-content:space-between;align-items:center; }
        .module-index { color:#94A3B8;font-size:12px; }
        .status { font-size:10px;line-height:1;padding:7px 9px;border-radius:999px;text-transform:uppercase;letter-spacing:.08em; }
        .status.active { background:#DBEAFE;color:#1D4ED8;border:1px solid #BFDBFE; }
        .status.future { background:#F1F5F9;color:#64748B;border:1px solid #E2E8F0; }
        .module-card h3 { margin:16px 0 7px;font-size:17px;color:#172033; }
        .module-card p { margin:0;color:#64748B;line-height:1.55;font-size:13px; }

        [data-testid="stFileUploader"] { background:#FFFFFF;border:1px dashed #CBD5E1;border-radius:12px;padding:12px; }
        [data-testid="stFileUploaderDropzone"] { background:#FFFFFF;color:#64748B; }
        [data-testid="stFileUploader"] button { background:#2563EB;color:#FFFFFF;border:1px solid #2563EB;border-radius:8px; }

        .empty-state { min-height:330px;display:flex;flex-direction:column;align-items:center;justify-content:center;margin-top:18px;border:1px solid #E2E8F0;border-radius:14px;background:#FFFFFF;text-align:center;box-shadow:0 3px 12px rgba(15,23,42,.025); }
        .empty-icon { width:58px;height:58px;display:grid;place-items:center;border-radius:16px;margin-bottom:16px;background:#EFF6FF;border:1px solid #BFDBFE;color:#2563EB;font-size:22px;font-weight:700; }
        .empty-state h3 { margin:0 0 7px;font-size:17px; }
        .empty-state p { margin:0;color:#64748B;font-size:13px; }

        .panel-title { color:#475569;font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:.10em;margin:8px 0 12px; }
        [data-testid="stImage"] { border:1px solid #E2E8F0;border-radius:12px;overflow:hidden;background:#FFFFFF;box-shadow:0 3px 12px rgba(15,23,42,.035); }
        .property-row { display:flex;justify-content:space-between;gap:18px;border-bottom:1px solid #E2E8F0;padding:12px 2px; }
        .property-row span { color:#64748B; }
        .property-row strong { color:#172033;font-weight:650;text-align:right; }

        [data-testid="stAlert"] { border-radius:10px;border:1px solid #E2E8F0;background:#FFFFFF;color:#172033; }
        [data-testid="stExpander"] { border:1px solid #E2E8F0;border-radius:10px;background:#FFFFFF; }
        [data-testid="stTabs"] { border-bottom:1px solid #E2E8F0; }
        [data-baseweb="tab"] { color:#64748B; }
        [aria-selected="true"] { color:#2563EB !important;border-bottom-color:#2563EB !important; }
        [data-testid="stDataFrame"] { border:1px solid #E2E8F0;border-radius:10px;overflow:hidden;background:#FFFFFF; }
        [data-testid="stTable"] { border:1px solid #E2E8F0;border-radius:10px;overflow:hidden; }
        [data-testid="stTextInput"] input,[data-testid="stNumberInput"] input,[data-baseweb="select"]>div,[data-baseweb="input"]>div { background:#FFFFFF !important;color:#172033 !important;border-color:#CBD5E1 !important; }
        [data-testid="stButton"] button { background:#2563EB;color:#FFFFFF;border:1px solid #2563EB;border-radius:9px;box-shadow:none; }
        [data-testid="stButton"] button:hover { background:#1D4ED8;border-color:#1D4ED8;color:#FFFFFF; }
        [data-testid="stDownloadButton"] button { background:#FFFFFF;color:#2563EB;border:1px solid #BFDBFE;border-radius:9px; }
        [data-testid="stDownloadButton"] button:hover { background:#EFF6FF;color:#1D4ED8; }
        [data-testid="stSlider"] div[data-testid="stThumbValue"] { color:#2563EB; }
        [data-testid="stRadio"] label,[data-testid="stCheckbox"] label { color:#475569; }
        [data-testid="stCameraInput"] { background:#FFFFFF;border:1px solid #E2E8F0;border-radius:12px; }
        [data-testid="stAppViewContainer"] { background:#F5F7FB; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(title, subtitle):
    st.markdown(
        f"<div class='page-header'><h1>{title}</h1><p>{subtitle}</p></div>",
        unsafe_allow_html=True,
    )


def render_empty_state(title, description):
    st.markdown(
        f"<div class='empty-state'><div class='empty-icon'>IMG</div><h3>{title}</h3><p>{description}</p></div>",
        unsafe_allow_html=True,
    )
