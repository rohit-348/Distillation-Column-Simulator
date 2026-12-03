"""
PlantWatch & Cryo Demethanizer Flash Studio (Peng-Robinson Flash Model + Interactive Trend Explorer)
Built by Rohit Tiwaskar

Install:  python -m pip install "streamlit>=1.40" plotly pandas numpy scipy thermo matplotlib openpyxl
Run:      python -m streamlit run Flash_calc_app.py
"""
from __future__ import annotations

import html
import inspect
import io
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from scipy.optimize import least_squares
from thermo import CEOSGas, CEOSLiquid, ChemicalConstantsPackage, FlashVL, PRMIX

# --------------------------------------------------------------------------- #
# Page Configuration
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="PlantWatch & Flash Studio | Built by Rohit Tiwaskar",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --------------------------------------------------------------------------- #
# Constants & Styling
# --------------------------------------------------------------------------- #
AUTHOR_NAME = "Rohit Tiwaskar"

PALETTE = [
    "#5367FF",  # Indigo Blue
    "#00B386",  # Mint Teal
    "#F59E0B",  # Amber
    "#EC4899",  # Pink
    "#8B5CF6",  # Violet
    "#06B6D4",  # Cyan
    "#EF4444",  # Coral Red
    "#10B981",  # Emerald
]
SLATE = "#44475B"
GREY = "#7C7E8C"
BORDER = "#ECEDEF"
FAINT = "#F4F5F7"

FILL_MODES = ["Linear interpolation", "Forward fill", "None (show gaps)"]
CHART_TYPES = [
    "Line",
    "Smooth Line (Spline)",
    "Line with Markers",
    "Area (Filled)",
    "Scatter (Points Only)",
    "Step (Hold Last Value)",
    "Column / Bar",
]

COMP_IDS = [
    "methane", "ethane", "propane", "isobutane", "n-butane",
    "isopentane", "pentane", "hexane", "nitrogen", "carbon dioxide",
]
COMP_NAMES = ["C1", "C2", "C3", "iC4", "nC4", "iC5", "nC5", "C6+", "N2", "CO2"]
FIXED_SPLITS = np.array([np.nan, np.nan, np.nan, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0], dtype=float)
RETRY_STARTS = [(0.50, 0.98), (0.35, 0.96), (0.92, 0.999)]


def _stretch(fn) -> dict:
    """Full-width kwarg compatible with old and new Streamlit versions."""
    try:
        if "width" in inspect.signature(fn).parameters:
            return {"width": "stretch"}
    except (TypeError, ValueError):
        pass
    return {"use_container_width": True}


BTN_KW = _stretch(st.button)
PLOT_KW = _stretch(st.plotly_chart)
DF_KW = _stretch(st.dataframe)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, .stApp, .stApp p, .stApp label, .stApp button, .stApp input, .stApp textarea,
.stApp h1, .stApp h2, .stApp h3, .stApp [data-testid="stMarkdownContainer"] * {
  font-family: 'Inter', 'Roboto', -apple-system, 'Segoe UI', sans-serif !important;
}

/* Hide default Streamlit chrome */
[data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stHeader"],
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stAppDeployButton"] {
  display: none !important;
}

.block-container {
  padding: 0.65rem 1.35rem 1.4rem 1.35rem !important;
  max-width: 100% !important;
}

/* Modal Backdrop Blur Effect when any popup dialog opens */
div[data-testid="stDialog"] > div[role="dialog"] {
  border-radius: 16px !important;
  box-shadow: 0 24px 60px rgba(15, 23, 42, 0.28) !important;
  border: 1px solid #E2E5EC !important;
}
div[data-baseweb="modal"] > div:first-child {
  backdrop-filter: blur(7px) !important;
  -webkit-backdrop-filter: blur(7px) !important;
  background-color: rgba(15, 23, 42, 0.38) !important;
}

/* Brand & Author Signature */
.gw-brand-wrap {
  display: flex;
  flex-direction: column;
  justify-content: center;
  line-height: 1.1;
  min-height: 2.2rem;
}
.gw-brand {
  display: flex;
  align-items: center;
  gap: .45rem;
  font-weight: 700;
  font-size: 1.12rem;
  color: #44475B;
}
.gw-brand .dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: #5367FF;
  display: inline-block;
  flex-shrink: 0;
}
.gw-author {
  font-size: 0.68rem;
  font-weight: 500;
  color: #7C7E8C;
  padding-left: 0.95rem;
  margin-top: 1px;
  white-space: nowrap;
}
.gw-author b {
  color: #5367FF;
  font-weight: 600;
}

/* Top-Right Blue Oval/Pill Run & Results Buttons */
.top-pill-actions button {
  border-radius: 999px !important;
  padding: 0.32rem 1.15rem !important;
  font-weight: 700 !important;
  font-size: 0.84rem !important;
  letter-spacing: 0.01em !important;
  min-height: 2.3rem !important;
  box-shadow: 0 4px 12px rgba(83, 103, 255, 0.22) !important;
}

/* Compact Tile Cards */
.lbt-tile-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 0.35rem;
}
.lbt-tile-title {
  font-size: 0.9rem;
  font-weight: 700;
  color: #44475B;
}
.lbt-tile-badge {
  font-size: 0.7rem;
  font-weight: 600;
  padding: 2px 8px;
  border-radius: 999px;
  background: #EEF0FF;
  color: #5367FF;
}
.lbt-tile-badge.ok {
  background: #E6F8F3;
  color: #009973;
}
.lbt-tile-body {
  font-size: 0.79rem;
  color: #5A5D6E;
  line-height: 1.45;
  min-height: 3.1rem;
  margin-bottom: 0.45rem;
}
.lbt-tile-body b {
  color: #44475B;
}

/* Game-Style Live Loading HUD */
.lbt-hud-box {
  border: 1px solid #DCE1FF;
  background: linear-gradient(135deg, #F8F9FF 0%, #FFFFFF 100%);
  border-radius: 14px;
  padding: 14px 18px;
  margin: 0.6rem 0;
  box-shadow: 0 6px 20px rgba(83, 103, 255, 0.08);
}
.lbt-hud-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 8px;
}
.lbt-hud-stage {
  font-size: 0.86rem;
  font-weight: 700;
  color: #5367FF;
  display: flex;
  align-items: center;
  gap: 8px;
}
.lbt-hud-eta {
  font-size: 0.82rem;
  font-weight: 600;
  color: #44475B;
  background: #EEF0FF;
  padding: 3px 10px;
  border-radius: 999px;
}
.lbt-hud-bar-bg {
  width: 100%;
  height: 11px;
  background: #EAECF4;
  border-radius: 999px;
  overflow: hidden;
  margin-bottom: 8px;
}
.lbt-hud-bar-fill {
  height: 100%;
  background: linear-gradient(90deg, #5367FF 0%, #00B386 100%);
  border-radius: 999px;
  transition: width 0.15s ease-out;
}
.lbt-hud-comment {
  font-size: 0.78rem;
  color: #5A5D6E;
  display: flex;
  justify-content: space-between;
}
.lbt-hud-comment b {
  color: #44475B;
}

/* Google-Style Clean Search Bar */
div[data-testid="stMultiSelect"] div[data-baseweb="select"] > div {
  border-radius: 10px !important;
  background: #F4F5F7 !important;
  border: 1px solid transparent !important;
  min-height: 2.35rem !important;
  transition: all 0.15s ease;
}
div[data-testid="stMultiSelect"] div[data-baseweb="select"] > div:focus-within {
  background: #fff !important;
  border-color: #5367FF !important;
  box-shadow: 0 0 0 2px rgba(83, 103, 255, 0.12) !important;
}
.pw-clean-search div[data-testid="stMultiSelect"] span[data-baseweb="tag"],
.pw-clean-search div[data-testid="stMultiSelect"] [aria-label="Clear all"] {
  display: none !important;
}
.pw-clean-search div[data-testid="stMultiSelect"] input {
  width: 100% !important;
  min-width: 180px !important;
  color: #44475B !important;
  font-size: 0.85rem !important;
}

/* Buttons & Popovers */
.stApp .stButton > button,
.stApp [data-testid="stPopover"] > button {
  border-radius:10px; border:1px solid #ECEDEF; background:#fff; color:#44475B;
  font-weight:600; padding:.3rem .75rem; font-size:.82rem; min-height:2.25rem;
}
.stApp .stButton > button:hover,
.stApp [data-testid="stPopover"] > button:hover {
  border-color:#5367FF; color:#5367FF; background:#F8F9FF;
}
.stApp button[data-testid="stBaseButton-primary"] {
  background:#5367FF !important; color:#fff !important; border-color:#5367FF !important;
}

/* Active Trends Legend Strip */
.gw-legend-strip {
  display:flex; flex-wrap:wrap; align-items:center; gap:.55rem;
  margin: .2rem 0 .25rem 0; min-height: 1.95rem;
}
.gw-leg-item {
  display:inline-flex; align-items:center; gap:.45rem;
  border:1px solid #ECEDEF; background:#FAFAFB; border-radius:8px;
  padding: 3px 10px; font-size:.8rem; color:#44475B;
}
.gw-leg-dot { width:9px; height:9px; border-radius:50%; display:inline-block; flex-shrink:0; }
.gw-leg-name { font-weight:600; color:#44475B; }
.gw-leg-stat { color:#7C7E8C; font-size:.76rem; }
.gw-leg-stat b { color:#44475B; font-weight:600; }
.gw-window-badge {
  margin-left:auto; font-size:.78rem; color:#7C7E8C;
}

/* Right Collapsible Drawer Styling */
.gw-pane-title {
  font-size:.9rem; font-weight:700; color:#44475B;
  margin-bottom:.3rem; padding-bottom:.2rem; border-bottom:1px solid #ECEDEF;
}
.gw-grid-pane { display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:.35rem; margin-top:.35rem; }
.gw-card { border:1px solid #ECEDEF; border-radius:8px; padding:6px 9px; background:#fff; }
.gw-label { font-size:.69rem; color:#7C7E8C; margin-bottom:.08rem; }
.gw-value { font-size:.95rem; font-weight:600; color:#44475B; line-height:1.15; }
.gw-sub { font-size:.67rem; color:#7C7E8C; margin-top:.1rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.gw-sub b { color:#44475B; font-weight:600; }

/* Compact Operating Range Bar */
.gw-range-box { border:1px solid #ECEDEF; border-radius:8px; padding:7px 10px; margin-top:.35rem; background:#fff; }
.gw-range-row { display:flex; align-items:flex-end; gap:.65rem; }
.gw-range-end { min-width:60px; }
.gw-range-end.right { text-align:right; }
.gw-range-end .gw-value { font-size:.86rem; }
.gw-range-mid { position:relative; flex:1; height:2.1rem; }
.gw-track { position:absolute; left:0; right:0; bottom:.35rem; height:4px; border-radius:4px;
  background:linear-gradient(90deg, rgba(83,103,255,.25), rgba(83,103,255,.65)); }
.gw-pointer { position:absolute; top:0; transform:translateX(-50%); display:flex; flex-direction:column; align-items:center; }
.gw-bubble { font-size:.68rem; font-weight:600; color:#44475B; background:#fff; border:1px solid #ECEDEF;
  border-radius:5px; padding:0px 5px; white-space:nowrap; }
.gw-tri { width:0; height:0; border-left:4px solid transparent; border-right:4px solid transparent; border-top:5px solid #5367FF; margin-top:1px; }
</style>
"""

PERSISTENT_SEARCH_JS = """
<script>
(function() {
  const doc = window.parent.document;
  const win = window.parent;
  const STORE_KEY = "pw_active_search_text";

  function setNativeValue(el, value) {
    const valueSetter = Object.getOwnPropertyDescriptor(el, 'value')?.set;
    const prototype = Object.getPrototypeOf(el);
    const prototypeValueSetter = Object.getPrototypeOf(prototype)?.value?.set || Object.getOwnPropertyDescriptor(prototype, 'value')?.set;
    if (prototypeValueSetter && valueSetter !== prototypeValueSetter) {
      prototypeValueSetter.call(el, value);
    } else if (valueSetter) {
      valueSetter.call(el, value);
    } else {
      el.value = value;
    }
    el.dispatchEvent(new Event('input', { bubbles: true }));
  }

  function attachSearchPersistence() {
    const msInput = doc.querySelector('.pw-clean-search div[data-testid="stMultiSelect"] input');
    if (!msInput) return;

    if (!msInput.dataset.pwBound) {
      msInput.dataset.pwBound = "1";
      msInput.addEventListener('input', function(e) {
        win.sessionStorage.setItem(STORE_KEY, e.target.value);
      });
      msInput.addEventListener('keydown', function(e) {
        if (e.key === 'Backspace' || e.key === 'Delete') {
          setTimeout(() => win.sessionStorage.setItem(STORE_KEY, msInput.value), 0);
        } else if (e.key === 'Escape') {
          win.sessionStorage.setItem(STORE_KEY, "");
        }
      });
    }

    const saved = win.sessionStorage.getItem(STORE_KEY) || "";
    if (saved && msInput.value !== saved) {
      setTimeout(() => {
        const inp = doc.querySelector('.pw-clean-search div[data-testid="stMultiSelect"] input');
        if (inp && inp.value !== saved) {
          inp.focus();
          setNativeValue(inp, saved);
        }
      }, 60);
    }
  }

  attachSearchPersistence();
  const observer = new MutationObserver(() => attachSearchPersistence());
  observer.observe(doc.body, { childList: true, subtree: true });
})();
</script>
"""


# --------------------------------------------------------------------------- #
# Formatting & Shared Utilities
# --------------------------------------------------------------------------- #
def fmt(v, d: int = 2) -> str:
    if v is None or (isinstance(v, (float, np.floating)) and (np.isnan(v) or np.isinf(v))):
        return "—"
    a = abs(float(v))
    if a == 0 or a >= 1:
        return f"{v:,.{d}f}"
    if a >= 0.01:
        return f"{v:,.4f}"
    return f"{v:.3e}"


def fmt_ts(t) -> str:
    return pd.Timestamp(t).strftime("%d %b %Y, %H:%M")


def fmt_ts_short(t) -> str:
    return pd.Timestamp(t).strftime("%d %b %H:%M")


def esc(x) -> str:
    return html.escape(str(x))


def rgba(hex_color: str, a: float) -> str:
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{a})"


def safe_display_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == "object":
            out[col] = out[col].apply(lambda x: "" if (x is None or (isinstance(x, float) and np.isnan(x))) else str(x))
    return out


def render_hud_html(stage_text: str, pct: int, eta_text: str, left_comment: str, right_comment: str) -> str:
    pct_clamped = max(0, min(100, int(pct)))
    return (
        f'<div class="lbt-hud-box">'
        f'<div class="lbt-hud-top">'
        f'<div class="lbt-hud-stage">🔥 {esc(stage_text)}</div>'
        f'<div class="lbt-hud-eta">{pct_clamped}% · {esc(eta_text)}</div>'
        f'</div>'
        f'<div class="lbt-hud-bar-bg"><div class="lbt-hud-bar-fill" style="width:{pct_clamped}%"></div></div>'
        f'<div class="lbt-hud-comment"><span>{left_comment}</span><span>{right_comment}</span></div>'
        f'</div>'
    )


# --------------------------------------------------------------------------- #
# PENG-ROBINSON THERMODYNAMIC FLASH SOLVER (MULTI-CORE + SINGLE-PROCESS FALLBACK)
# --------------------------------------------------------------------------- #
_worker_flasher = None


def _build_flasher() -> FlashVL:
    const, props = ChemicalConstantsPackage.from_IDs(COMP_IDS)
    kw = dict(Pcs=const.Pcs, Tcs=const.Tcs, omegas=const.omegas)
    gas = CEOSGas(PRMIX, eos_kwargs=kw, HeatCapacityGases=props.HeatCapacityGases)
    liq = CEOSLiquid(PRMIX, eos_kwargs=kw, HeatCapacityGases=props.HeatCapacityGases)
    return FlashVL(const, props, liquid=liq, gas=gas)


def _init_worker() -> None:
    global _worker_flasher
    _worker_flasher = _build_flasher()


def degF_to_K(t_f: float) -> float:
    return (t_f - 32.0) * 5.0 / 9.0 + 273.15


def psig_to_Pa(p: float, p_atm_psi: float) -> float:
    return (p + p_atm_psi) * 6894.757


def _split_streams(F: np.ndarray, r2: float, r3: float, c1_c2_ratio: float):
    r = FIXED_SPLITS.copy()
    r[1], r[2] = r2, r3
    ngl = r * F
    ngl[0] = min(c1_c2_ratio * ngl[1], 0.99 * F[0])
    return ngl, F - ngl


def _solve_single(
    flasher: FlashVL,
    F: np.ndarray,
    T_bot: float,
    P_bot: float,
    T_top: float,
    P_top: float,
    x0: tuple[float, float],
    c1_c2_ratio: float,
    r2_lim: tuple[float, float],
    r3_lim: tuple[float, float],
):
    def resid(p):
        ngl, res = _split_streams(F, p[0], p[1], c1_c2_ratio)
        Tb = flasher.flash(zs=(ngl / ngl.sum()).tolist(), P=P_bot, VF=0).T
        Tt = flasher.flash(zs=(res / res.sum()).tolist(), P=P_top, VF=1).T
        return [Tb - T_bot, Tt - T_top]

    lo = [r2_lim[0], r3_lim[0]]
    hi = [r2_lim[1], r3_lim[1]]
    x0_clipped = tuple(np.clip(x0, lo, hi))
    sol = least_squares(resid, x0_clipped, bounds=(lo, hi), ftol=1e-6, xtol=1e-6, gtol=1e-6)
    ngl, res = _split_streams(F, sol.x[0], sol.x[1], c1_c2_ratio)
    return sol.x, ngl, res, sol.fun


def _solve_best(
    flasher: FlashVL,
    F: np.ndarray,
    T_bot: float,
    P_bot: float,
    T_top: float,
    P_top: float,
    x0_default: tuple[float, float],
    c1_c2_ratio: float,
    r2_lim: tuple[float, float],
    r3_lim: tuple[float, float],
    err_tol_k: float,
):
    starts = [x0_default] + RETRY_STARTS
    best = None
    for x0 in starts:
        try:
            out = _solve_single(flasher, F, T_bot, P_bot, T_top, P_top, x0, c1_c2_ratio, r2_lim, r3_lim)
        except Exception:  # noqa: BLE001
            continue
        if best is None or np.max(np.abs(out[3])) < np.max(np.abs(best[3])):
            best = out
        if np.max(np.abs(best[3])) <= err_tol_k:
            break
    return best


def _solve_row_worker(task: tuple) -> dict:
    """Top-level picklable worker executed across CPU cores."""
    (
        i, ts_col_name, ts_val, feed_col_name, feed_val,
        mol_pct, t_bot_f, p_bot_g, t_top_f, p_top_g, cfg,
    ) = task

    out: dict = {}
    if ts_col_name is not None:
        out[ts_col_name] = ts_val
    out["row"] = i

    if (
        np.isnan(feed_val)
        or feed_val <= 0
        or np.isnan(mol_pct).any()
        or np.isnan([t_bot_f, p_bot_g, t_top_f, p_top_g]).any()
    ):
        out["status"] = "SKIPPED: missing or invalid input"
        return out

    if mol_pct.sum() <= 0:
        out["status"] = "SKIPPED: zero composition sum"
        return out

    c1_c2_ratio = float(cfg["c1_c2_ratio"])
    r2_lim = (float(cfg["r2_min"]), float(cfg["r2_max"]))
    r3_lim = (float(cfg["r3_min"]), float(cfg["r3_max"]))
    x0_default = (float(cfg["x0_r2"]), float(cfg["x0_r3"]))
    err_tol_k = float(cfg["err_tol_f"]) * 5.0 / 9.0
    p_atm_psi = float(cfg["p_atm_psi"])

    F = feed_val * mol_pct / mol_pct.sum()
    T_bot = degF_to_K(t_bot_f)
    P_bot = psig_to_Pa(p_bot_g, p_atm_psi)
    T_top = degF_to_K(t_top_f)
    P_top = psig_to_Pa(p_top_g, p_atm_psi)

    out[feed_col_name] = feed_val
    out["mol_pct_sum"] = float(mol_pct.sum())

    flasher = _worker_flasher if _worker_flasher is not None else _build_flasher()
    best = _solve_best(
        flasher, F, T_bot, P_bot, T_top, P_top,
        x0_default, c1_c2_ratio, r2_lim, r3_lim, err_tol_k,
    )
    if best is None:
        out["status"] = "FAILED: flash/solver error"
        return out

    (r2, r3), ngl, res, err = best

    flags = []
    if max(abs(err[0]), abs(err[1])) > err_tol_k:
        flags.append("HIGH_T_RESIDUAL")
    tol = 1e-3
    if r2 <= r2_lim[0] + tol or r2 >= r2_lim[1] - tol:
        flags.append("C2_AT_BOUND")
    if r3 <= r3_lim[0] + tol or r3 >= r3_lim[1] - tol:
        flags.append("C3_AT_BOUND")

    out.update({
        "C1_rec_pct": 100.0 * ngl[0] / F[0],
        "C2_rec_pct": r2 * 100.0,
        "C3_rec_pct": r3 * 100.0,
        "NGL_C1_C2_ratio": ngl[0] / ngl[1],
        "NGL_MMSCFD_eq": ngl.sum(),
        "Residue_MMSCFD": res.sum(),
        "NGL_pct_of_feed": 100.0 * ngl.sum() / F.sum(),
        "err_bot_K": err[0],
        "err_top_K": err[1],
        "err_bot_F": err[0] * 9.0 / 5.0,
        "err_top_F": err[1] * 9.0 / 5.0,
        "balance_check": ngl.sum() + res.sum() - F.sum(),
        "status": "OK" if not flags else ";".join(flags),
    })
    for n, a in zip(COMP_NAMES, ngl):
        out[f"NGL_{n}"] = a
    for n, b in zip(COMP_NAMES, res):
        out[f"RES_{n}"] = b
    for n, a in zip(COMP_NAMES, ngl):
        out[f"NGL_mol%_{n}"] = 100.0 * a / ngl.sum()
    for n, b in zip(COMP_NAMES, res):
        out[f"RES_mol%_{n}"] = 100.0 * b / res.sum()
    return out


def build_status_summary_df(final_df: pd.DataFrame) -> pd.DataFrame:
    if "status" not in final_df.columns or final_df.empty:
        return pd.DataFrame()
    total = len(final_df)
    vc = final_df["status"].fillna("UNKNOWN").astype(str).value_counts().reset_index()
    vc.columns = ["Solver Status / Flag", "Row Count"]
    vc["Share (%)"] = (vc["Row Count"] / total * 100.0).round(1)
    return vc


def make_template_excel_bytes() -> bytes:
    cols = ["Timestamp", "feed_MMSCFD"] + COMP_NAMES + ["T_bot_F", "P_bot_psig", "T_top_F", "P_top_psig"]
    sample_row = [
        pd.Timestamp("2026-01-01 00:00:00"),
        215.0,
        84.5, 8.2, 4.1, 0.8, 1.1, 0.3, 0.3, 0.2, 0.3, 0.2,
        185.0, 265.0, -108.0, 255.0,
    ]
    df_tmpl = pd.DataFrame([sample_row], columns=cols)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df_tmpl.to_excel(writer, index=False, sheet_name="clean_data")
    buf.seek(0)
    return buf.getvalue()


def generate_flash_excel_bytes(final_df: pd.DataFrame, status_summary_df: pd.DataFrame, cfg_df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        final_df.to_excel(writer, index=False, sheet_name="Flash_Results")
        if not status_summary_df.empty:
            status_summary_df.to_excel(writer, index=False, sheet_name="Status_Summary")
        cfg_df.to_excel(writer, index=False, sheet_name="Solver_Config")
    buf.seek(0)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# Inferred / Calculated Column Engine
# --------------------------------------------------------------------------- #
def apply_inferred_column(
    df: pd.DataFrame,
    new_col_name: str,
    mode: str,
    col_a: str | None = None,
    op: str | None = None,
    use_constant: bool = False,
    col_b: str | None = None,
    const_val: float = 0.0,
    formula_str: str = "",
    decimals: int = 4,
) -> tuple[pd.DataFrame, str | None]:
    name = new_col_name.strip()
    if not name:
        return df, "Please enter a name for the new inferred column."

    out = df.copy()
    try:
        if mode == "Quick Arithmetic (Col A  op  Col B)":
            if not col_a or col_a not in out.columns:
                return df, "Please select a valid Column A."
            s_a = pd.to_numeric(out[col_a], errors="coerce")

            if use_constant:
                s_b = float(const_val)
            else:
                if not col_b or col_b not in out.columns:
                    return df, "Please select a valid Column B."
                s_b = pd.to_numeric(out[col_b], errors="coerce")

            if op == "+ (Sum)":
                res = s_a + s_b
            elif op == "- (Difference)":
                res = s_a - s_b
            elif op == "* (Multiply)":
                res = s_a * s_b
            elif op == "/ (Divide)":
                denom = s_b.replace(0, np.nan) if isinstance(s_b, pd.Series) else (np.nan if s_b == 0 else s_b)
                res = s_a / denom
            elif op == "% Difference ((A - B) / B * 100)":
                denom = s_b.replace(0, np.nan) if isinstance(s_b, pd.Series) else (np.nan if s_b == 0 else s_b)
                res = ((s_a - s_b) / denom) * 100.0
            elif op == "Average ((A + B) / 2)":
                res = (s_a + s_b) / 2.0
            else:
                return df, f"Unsupported operator: {op}"

            out[name] = res.round(int(decimals))
            return out, None

        else:
            expr = formula_str.strip()
            if not expr:
                return df, "Please enter a formula expression."

            env: dict[str, object] = {"np": np, "abs": np.abs, "sqrt": np.sqrt, "log": np.log, "exp": np.exp}
            sorted_cols = sorted(out.columns, key=len, reverse=True)
            tokenized_expr = expr
            for idx, c in enumerate(sorted_cols):
                token = f"__col_{idx}__"
                if c in tokenized_expr:
                    tokenized_expr = tokenized_expr.replace(c, token)
                    env[token] = pd.to_numeric(out[c], errors="coerce")

            res = eval(tokenized_expr, {"__builtins__": {}}, env)  # noqa: S307
            if isinstance(res, pd.Series):
                out[name] = res.round(int(decimals))
            else:
                out[name] = round(float(res), int(decimals))
            return out, None

    except Exception as exc:  # noqa: BLE001
        return df, f"Could not compute '{name}': {exc}"


def render_inferred_column_builder(df: pd.DataFrame, state_key: str, key_prefix: str) -> pd.DataFrame:
    numeric_candidates = []
    for c in df.columns:
        if c in ("Timestamp", "status"):
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().sum() >= 1:
            numeric_candidates.append(c)

    if not numeric_candidates:
        return df

    with st.expander("🧮 Add Inferred / Calculated Column (Sum, Difference, Ratio, Formula)", expanded=False):
        b1, b2, b3 = st.columns([1.6, 1.8, 0.7])
        new_col_name = b1.text_input(
            "New Column Name",
            placeholder="e.g., Total_NGL_Recovery or Delta_T",
            key=f"{key_prefix}_new_name",
        )
        calc_mode = b2.selectbox(
            "Calculation Mode",
            ["Quick Arithmetic (Col A  op  Col B)", "Custom Formula Expression"],
            key=f"{key_prefix}_calc_mode",
        )
        dec_places = b3.number_input(
            "Decimals",
            min_value=0,
            max_value=8,
            value=4,
            step=1,
            key=f"{key_prefix}_dec",
        )

        if calc_mode == "Quick Arithmetic (Col A  op  Col B)":
            q1, q2, q3, q4 = st.columns([2.0, 1.5, 2.0, 1.0], vertical_alignment="bottom")
            col_a = q1.selectbox("Column A", options=numeric_candidates, key=f"{key_prefix}_col_a")
            op = q2.selectbox(
                "Operation",
                [
                    "+ (Sum)",
                    "- (Difference)",
                    "* (Multiply)",
                    "/ (Divide)",
                    "% Difference ((A - B) / B * 100)",
                    "Average ((A + B) / 2)",
                ],
                key=f"{key_prefix}_op",
            )
            use_const = q4.checkbox("Use constant", value=False, key=f"{key_prefix}_use_const")
            if use_const:
                const_val = q3.number_input("Constant Value", value=1.0, format="%.4f", key=f"{key_prefix}_const_val")
                col_b = None
            else:
                default_b = 1 if len(numeric_candidates) > 1 else 0
                col_b = q3.selectbox("Column B", options=numeric_candidates, index=default_b, key=f"{key_prefix}_col_b")
                const_val = 0.0
            formula_str = ""
        else:
            st.caption(
                "Type any expression using exact column names (e.g. "
                f"`{numeric_candidates[0]} + {numeric_candidates[min(1, len(numeric_candidates)-1)]}` "
                "or `(NGL_MMSCFD_eq / feed_MMSCFD) * 100`)."
            )
            formula_str = st.text_input(
                "Formula Expression",
                placeholder=f"{numeric_candidates[0]} + {numeric_candidates[min(1, len(numeric_candidates)-1)]}",
                key=f"{key_prefix}_formula",
            )
            col_a, op, use_const, col_b, const_val = None, None, False, None, 0.0

        add_c1, _ = st.columns([1.4, 3.0], vertical_alignment="center")
        if add_c1.button("➕ Add Column to Sheet", key=f"{key_prefix}_add_btn", type="primary", **BTN_KW):
            updated_df, err = apply_inferred_column(
                df=df,
                new_col_name=new_col_name,
                mode=calc_mode,
                col_a=col_a,
                op=op,
                use_constant=use_const,
                col_b=col_b,
                const_val=const_val,
                formula_str=formula_str,
                decimals=int(dec_places),
            )
            if err:
                st.error(f"❌ {err}")
            else:
                st.session_state[state_key] = updated_df
                if "flash_cfg_df" in st.session_state:
                    st_sum = build_status_summary_df(updated_df)
                    st.session_state["flash_excel_bytes"] = generate_flash_excel_bytes(
                        updated_df, st_sum, st.session_state["flash_cfg_df"]
                    )
                st.success(f"✅ Added column **{new_col_name.strip()}**!")
                st.rerun()

    return st.session_state[state_key]


# --------------------------------------------------------------------------- #
# CORE PLANTWATCH TREND EXPLORER FUNCTIONS
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def sample_raw() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    end = pd.Timestamp.now().floor("30min")
    idx = pd.date_range(end=end, periods=48 * 400, freq="30min")
    n = len(idx)
    t = np.arange(n)

    specs = [
        ("FT-101 Feed Flow", 420.0, 35.0, 18.0, 3.0, 0.05),
        ("TI-203 Reactor Temp", 182.0, -9.0, 2.5, 0.35, 0.04),
        ("PT-305 Header Pressure", 12.4, 0.9, 0.25, 0.05, 0.06),
        ("LI-410 Tank Level", 58.0, -6.0, 7.0, 0.9, 0.03),
        ("AI-512 Outlet pH", 7.1, 0.35, 0.12, 0.03, 0.08),
        ("VT-620 Vibration", 2.4, 1.3, 0.2, 0.08, 0.05),
        ("PWR-701 Power kW", 640.0, -45.0, 40.0, 6.0, 0.05),
        ("CT-808 Cooling Water Temp", 31.0, 2.4, 3.2, 0.3, 0.05),
    ]
    data = {"Timestamp": idx}
    for k, (name, base, drift, amp, sigma, theta) in enumerate(specs):
        eps = rng.normal(0, sigma, n)
        ou = np.zeros(n)
        for i in range(1, n):
            ou[i] = ou[i - 1] * (1 - theta) + eps[i]
        vals = (
            base
            + drift * t / n
            + amp * np.sin(2 * np.pi * t / 48 + k)
            + 0.4 * amp * np.sin(2 * np.pi * t / (48 * 7))
            + ou
        )
        for pos in rng.integers(500, n - 100, 6):
            width = int(rng.integers(6, 30))
            vals[pos:pos + width] += rng.choice([-1, 1]) * sigma * rng.uniform(6, 14)
        if "Level" in name:
            vals = np.clip(vals, 2, 98)
        s = pd.Series(vals)
        s[rng.random(n) < 0.004] = np.nan
        if k == 1:
            s.iloc[n - 600:n - 588] = np.nan
        data[name] = s.round(3).values
    return pd.DataFrame(data)


@st.cache_data(show_spinner=False)
def list_sheets(file_bytes: bytes) -> list[str]:
    return pd.ExcelFile(io.BytesIO(file_bytes)).sheet_names


@st.cache_data(show_spinner="Reading file…")
def read_table(file_bytes: bytes, filename: str, sheet: str | int | None) -> pd.DataFrame:
    bio = io.BytesIO(file_bytes)
    if filename.lower().endswith((".xlsx", ".xlsm", ".xls")):
        df = pd.read_excel(bio, sheet_name=sheet if sheet is not None else 0)
    else:
        try:
            df = pd.read_csv(bio, low_memory=False)
        except Exception:
            try:
                df = pd.read_csv(io.BytesIO(file_bytes), sep=None, engine="python")
            except UnicodeDecodeError:
                df = pd.read_csv(io.BytesIO(file_bytes), low_memory=False, encoding="latin-1")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def detect_ts(raw: pd.DataFrame) -> str:
    for c in raw.columns:
        if pd.api.types.is_datetime64_any_dtype(raw[c]):
            return c
    for c in raw.columns:
        if any(h in str(c).lower() for h in ("timestamp", "datetime", "date", "time")):
            return c
    for c in raw.columns:
        if raw[c].dtype == object:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p = pd.to_datetime(raw[c].head(50), errors="coerce")
            if p.notna().mean() > 0.9:
                return c
    return raw.columns[0]


def parse_ts(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        ts = s
    elif pd.api.types.is_numeric_dtype(s):
        med = s.dropna().median() if s.notna().any() else 0
        if 20000 < med < 80000:
            ts = pd.to_datetime(s, unit="D", origin="1899-12-30", errors="coerce")
        else:
            ts = pd.to_datetime(s, errors="coerce")
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ts = pd.to_datetime(s, errors="coerce")
            if ts.isna().mean() > 0.2:
                try:
                    ts2 = pd.to_datetime(s, errors="coerce", format="mixed")
                    if ts2.isna().sum() < ts.isna().sum():
                        ts = ts2
                except (ValueError, TypeError):
                    pass
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_localize(None)
    return ts


@st.cache_data(show_spinner="Preparing trend data…")
def prepare_trends_df(raw: pd.DataFrame, ts_col: str, fill_mode: str) -> pd.DataFrame:
    ts = parse_ts(raw[ts_col])
    nums = {}
    for c in raw.columns:
        if c in (ts_col, "status"):
            continue
        col = raw[c]
        if pd.api.types.is_datetime64_any_dtype(col) or pd.api.types.is_bool_dtype(col):
            continue
        num = pd.to_numeric(col, errors="coerce")
        if num.notna().sum() >= 2:
            nums[c] = num.astype(float)
    if not nums:
        return pd.DataFrame()
    out = pd.DataFrame(nums)
    out.index = pd.DatetimeIndex(ts)
    out = out[~out.index.isna()]
    if out.empty:
        return out
    out = out.groupby(level=0).mean().sort_index()
    if fill_mode.startswith("Linear"):
        out = out.interpolate(method="time", limit_direction="both")
    elif fill_mode.startswith("Forward"):
        out = out.ffill().bfill()
    return out


def downsample(s: pd.Series, max_pts: int = 15000) -> pd.Series:
    n = len(s)
    if n <= max_pts:
        return s
    keep = [np.linspace(0, n - 1, max_pts).astype(int)]
    if s.notna().any():
        keep.append(np.array([int(np.nanargmin(s.values)), int(np.nanargmax(s.values))]))
    return s.iloc[np.unique(np.concatenate(keep))]


def _scatter_style(chart_type: str, color: str, n_pts: int) -> dict:
    mk_size = 6 if n_pts <= 150 else (4.5 if n_pts <= 600 else 3.2)
    if chart_type == "Smooth Line (Spline)":
        return dict(mode="lines", line=dict(color=color, width=2.2, shape="spline", smoothing=0.85))
    if chart_type == "Line with Markers":
        return dict(
            mode="lines+markers",
            line=dict(color=color, width=1.8),
            marker=dict(size=mk_size, color=color, line=dict(color="#fff", width=0.8)),
        )
    if chart_type == "Area (Filled)":
        return dict(
            mode="lines",
            line=dict(color=color, width=2.0),
            fill="tozeroy",
            fillcolor=rgba(color, 0.16),
        )
    if chart_type == "Scatter (Points Only)":
        return dict(
            mode="markers",
            marker=dict(size=mk_size + 1.2, color=color, opacity=0.85),
        )
    if chart_type == "Step (Hold Last Value)":
        return dict(mode="lines", line=dict(color=color, width=2.0, shape="hv"))
    return dict(mode="lines", line=dict(color=color, width=2.1))


def build_multi_figure(
    df: pd.DataFrame,
    selected_tags: list[str],
    show_mean: bool,
    separate_axes: bool,
    chart_type: str,
    chart_height: int,
) -> go.Figure:
    fig = go.Figure()
    n_tags = len(selected_tags)
    is_bar = chart_type == "Column / Bar"
    max_pts = 500 if is_bar else 15000

    if separate_axes and n_tags > 1:
        axis_step = 0.058
        x_start = min(0.45, (n_tags - 1) * axis_step)
    else:
        axis_step = 0.0
        x_start = 0.0

    end_ts = df.index[-1]
    start_ts = max(df.index[0], end_ts - pd.Timedelta(days=30))
    extra_yaxes: dict[str, dict] = {}

    if n_tags == 1:
        tag = selected_tags[0]
        color = PALETTE[0]
        s_plot = df[tag]
        s = s_plot.dropna()
        if len(s) >= 2:
            y_min, y_max = float(s.min()), float(s.max())
            pad = (y_max - y_min) * 0.12 or abs(y_max) * 0.05 or 1.0
            lo = min(0.0, y_min - pad) if is_bar else (y_min - pad)
            hi = y_max + pad
            sp = downsample(s_plot, max_pts=max_pts)
            safe = tag.replace("<", "‹").replace(">", "›")

            if is_bar:
                fig.add_trace(go.Bar(
                    x=sp.index, y=sp.values, name=tag,
                    marker_color=rgba(color, 0.85),
                    hovertemplate=f"%{{y:,.2f}}<extra>{safe}</extra>",
                    showlegend=True,
                ))
            elif chart_type == "Line":
                fig.add_trace(go.Scatter(
                    x=sp.index, y=np.full(len(sp), lo), mode="lines",
                    line=dict(width=0), hoverinfo="skip", showlegend=False
                ))
                main_kwargs = dict(
                    x=sp.index, y=sp.values, mode="lines", name=tag,
                    line=dict(color=color, width=2.2),
                    hovertemplate=f"%{{y:,.2f}}<extra>{safe}</extra>",
                    fill="tonexty", showlegend=True,
                )
                try:
                    fig.add_trace(go.Scatter(
                        **main_kwargs,
                        fillgradient=dict(
                            type="vertical", start=lo, stop=y_max,
                            colorscale=[[0, rgba(color, 0.0)], [1, rgba(color, 0.22)]]
                        ),
                    ))
                except (ValueError, TypeError):
                    fig.add_trace(go.Scatter(**main_kwargs, fillcolor=rgba(color, 0.08)))
            else:
                style_kw = _scatter_style(chart_type, color, len(sp))
                if chart_type == "Area (Filled)":
                    fig.add_trace(go.Scatter(
                        x=sp.index, y=np.full(len(sp), lo), mode="lines",
                        line=dict(width=0), hoverinfo="skip", showlegend=False
                    ))
                    style_kw["fill"] = "tonexty"
                fig.add_trace(go.Scatter(
                    x=sp.index, y=sp.values, name=tag,
                    hovertemplate=f"%{{y:,.2f}}<extra>{safe}</extra>",
                    showlegend=True,
                    **style_kw,
                ))

            if not is_bar:
                fig.add_trace(go.Scatter(
                    x=[s.index[-1]], y=[s.iloc[-1]], mode="markers", hoverinfo="skip",
                    marker=dict(size=7, color=color, line=dict(color="#fff", width=2)),
                    cliponaxis=False, showlegend=False
                ))

            if show_mean:
                m_val = float(s.mean())
                fig.add_hline(
                    y=m_val, line_dash="dash", line_color="#9A9CA8", line_width=1.2,
                    annotation_text=f"Mean: {fmt(m_val)}",
                    annotation_position="top right",
                    annotation_font=dict(size=11, color=GREY),
                )
            y_axis_cfg = dict(
                range=[lo, hi], side="left", showgrid=True, gridcolor=FAINT, gridwidth=1,
                zeroline=False, showline=True, linecolor=rgba(color, 0.45), linewidth=1.5,
                fixedrange=False, tickfont=dict(color=color, size=11)
            )
        else:
            y_axis_cfg = dict(side="left", showgrid=True, gridcolor=FAINT)
    else:
        for idx, tag in enumerate(selected_tags):
            color = PALETTE[idx % len(PALETTE)]
            s_plot = df[tag]
            s = s_plot.dropna()
            if len(s) < 2:
                continue
            sp = downsample(s_plot, max_pts=max_pts)
            safe = tag.replace("<", "‹").replace(">", "›")

            y_min, y_max = float(s.min()), float(s.max())
            pad = (y_max - y_min) * 0.10 or abs(y_max) * 0.05 or 1.0
            lo = min(0.0, y_min - pad) if is_bar else (y_min - pad)
            hi = y_max + pad

            use_sep = separate_axes and idx > 0
            yaxis_id = f"y{idx + 1}" if use_sep else "y"
            yref_id = f"y{idx + 1}" if use_sep else "y"

            if is_bar:
                bar_kwargs = dict(
                    x=sp.index, y=sp.values, name=tag,
                    marker_color=rgba(color, 0.82),
                    hovertemplate=f"%{{y:,.2f}}<extra>{safe}</extra>",
                    showlegend=True,
                )
                if use_sep:
                    bar_kwargs["yaxis"] = yaxis_id
                fig.add_trace(go.Bar(**bar_kwargs))
            else:
                style_kw = _scatter_style(chart_type, color, len(sp))
                trace_kwargs = dict(
                    x=sp.index, y=sp.values, name=tag,
                    hovertemplate=f"%{{y:,.2f}}<extra>{safe}</extra>",
                    showlegend=True,
                    **style_kw,
                )
                if use_sep:
                    trace_kwargs["yaxis"] = yaxis_id
                fig.add_trace(go.Scatter(**trace_kwargs))

                mk_kwargs = dict(
                    x=[s.index[-1]], y=[s.iloc[-1]], mode="markers", hoverinfo="skip",
                    marker=dict(size=6, color=color, line=dict(color="#fff", width=1.5)),
                    cliponaxis=False, showlegend=False,
                )
                if use_sep:
                    mk_kwargs["yaxis"] = yaxis_id
                fig.add_trace(go.Scatter(**mk_kwargs))

            if show_mean:
                m_val = float(s.mean())
                fig.add_hline(
                    y=m_val, yref=yref_id,
                    line_dash="dot", line_color=rgba(color, 0.55), line_width=1.1
                )

            if use_sep:
                ax_pos = max(0.0, x_start - idx * axis_step)
                extra_yaxes[f"yaxis{idx + 1}"] = dict(
                    overlaying="y",
                    side="left",
                    anchor="free",
                    position=ax_pos,
                    range=[lo, hi],
                    showgrid=False,
                    zeroline=False,
                    showline=True,
                    linecolor=rgba(color, 0.55),
                    linewidth=1.5,
                    fixedrange=False,
                    tickfont=dict(color=color, size=10.5),
                )

        first_color = PALETTE[0] if separate_axes else SLATE
        y_axis_cfg = dict(
            side="left",
            showgrid=True,
            gridcolor=FAINT,
            gridwidth=1,
            zeroline=False,
            showline=True,
            linecolor=rgba(first_color, 0.55) if separate_axes else "#DCDEE4",
            linewidth=1.5 if separate_axes else 1.2,
            fixedrange=False,
            tickfont=dict(color=first_color, size=11),
            title=dict(text="Shared Y-Axis", font=dict(size=11, color=GREY)) if not separate_axes else None,
        )
        if separate_axes:
            s0 = df[selected_tags[0]].dropna()
            if len(s0) >= 2:
                y0_min, y0_max = float(s0.min()), float(s0.max())
                pad0 = (y0_max - y0_min) * 0.10 or abs(y0_max) * 0.05 or 1.0
                lo0 = min(0.0, y0_min - pad0) if is_bar else (y0_min - pad0)
                y_axis_cfg["range"] = [lo0, y0_max + pad0]

    layout = dict(
        height=chart_height,
        margin=dict(l=12, r=12, t=38, b=16),
        paper_bgcolor="#fff",
        plot_bgcolor="#fff",
        barmode="group",
        hovermode="x unified",
        spikedistance=-1,
        hoverdistance=-1,
        dragmode="zoom",
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.08,
            xanchor="left",
            x=x_start,
            bgcolor="rgba(255,255,255,0.85)",
            font=dict(size=12, color=SLATE),
            itemclick="toggle",
            itemdoubleclick="toggleothers",
        ),
        font=dict(family="Inter, Roboto, sans-serif", color=GREY, size=12),
        hoverlabel=dict(bgcolor="#fff", bordercolor=BORDER, font=dict(color=SLATE, size=12)),
        xaxis=dict(
            domain=[x_start, 1.0],
            range=[start_ts, end_ts],
            type="date",
            visible=True,
            showticklabels=True,
            showgrid=True,
            gridcolor="#F8F9FA",
            gridwidth=1,
            zeroline=False,
            showline=True,
            linecolor="#DCDEE4",
            linewidth=1.2,
            ticks="outside",
            ticklen=4,
            tickcolor="#DCDEE4",
            fixedrange=False,
            showspikes=True,
            spikemode="across",
            spikesnap="cursor",
            spikethickness=1,
            spikedash="dot",
            spikecolor="#B5B7C0",
            hoverformat="%d %b %Y, %H:%M",
            tickfont=dict(color="#5A5D6E", size=11),
            automargin=True,
            rangeselector=dict(
                bgcolor="#F4F5F7",
                activecolor="#5367FF",
                bordercolor="#ECEDEF",
                borderwidth=1,
                font=dict(size=11, color=SLATE),
                x=x_start,
                y=1.01,
                xanchor="left",
                yanchor="bottom",
                buttons=[
                    dict(count=1, label="1D", step="day", stepmode="backward"),
                    dict(count=7, label="1W", step="day", stepmode="backward"),
                    dict(count=1, label="1M", step="month", stepmode="backward"),
                    dict(count=3, label="3M", step="month", stepmode="backward"),
                    dict(count=6, label="6M", step="month", stepmode="backward"),
                    dict(count=1, label="1Y", step="year", stepmode="backward"),
                    dict(step="all", label="ALL"),
                ],
            ),
            rangeslider=dict(
                visible=True,
                thickness=0.08,
                bgcolor="#F8F9FB",
                bordercolor="#ECEDEF",
                borderwidth=1,
            ),
        ),
        yaxis=y_axis_cfg,
        **extra_yaxes,
    )

    fig.update_layout(**layout)
    return fig


def stat_card(label: str, value: str, sub: str = "") -> str:
    return (
        f'<div class="gw-card"><div class="gw-label">{label}</div>'
        f'<div class="gw-value">{value}</div><div class="gw-sub">{sub}</div></div>'
    )


def range_bar(low: float, high: float, cur: float, color: str) -> str:
    pos = 50.0 if high == low else (cur - low) / (high - low) * 100
    pos = min(max(pos, 4.0), 96.0)
    return (
        '<div class="gw-range-box"><div class="gw-range-row">'
        f'<div class="gw-range-end"><div class="gw-label">Dataset Min</div><div class="gw-value">{fmt(low)}</div></div>'
        '<div class="gw-range-mid">'
        f'<div class="gw-pointer" style="left:{pos:.1f}%"><span class="gw-bubble">Latest: {fmt(cur)}</span>'
        f'<span class="gw-tri" style="border-top-color:{color}"></span></div>'
        '<div class="gw-track"></div></div>'
        f'<div class="gw-range-end right"><div class="gw-label">Dataset Max</div><div class="gw-value">{fmt(high)}</div></div>'
        '</div></div>'
    )


# --------------------------------------------------------------------------- #
# WORKSPACE 1: PLANTWATCH FULL-CANVAS TREND EXPLORER
# --------------------------------------------------------------------------- #
def _pw_remove_tag(tag: str) -> None:
    cur = [t for t in st.session_state.get("pw_selected_tags", []) if t != tag]
    if cur:
        st.session_state["pw_selected_tags"] = cur


def _pw_on_merge_toggle() -> None:
    merged = st.session_state.get("pw_merge_y_axes_quick", False)
    st.session_state["pw_separate_axes"] = not merged


def _pw_on_separate_toggle() -> None:
    sep = st.session_state.get("pw_separate_axes", True)
    st.session_state["pw_merge_y_axes_quick"] = not sep


def _pw_handle_upload(up_file) -> None:
    if up_file is None:
        return
    file_sig = (up_file.name, up_file.size)
    if st.session_state.get("pw_last_uploaded_sig") == file_sig:
        return
    st.session_state["pw_last_uploaded_sig"] = file_sig
    st.session_state["pw_uploaded_bytes"] = up_file.getvalue()
    st.session_state["pw_uploaded_name"] = up_file.name
    st.session_state.pop("pw_linked_df", None)
    st.session_state.pop("pw_linked_src", None)
    if up_file.name.lower().endswith((".xlsx", ".xlsm")):
        sheets = list_sheets(up_file.getvalue())
        st.session_state["pw_active_sheet"] = sheets[0]
    else:
        st.session_state["pw_active_sheet"] = None
    st.session_state.pop("pw_selected_tags", None)
    st.session_state.pop("pw_inspect_tag", None)
    st.rerun()


def render_plantwatch_workspace() -> None:
    if "pw_drawer_open" not in st.session_state:
        st.session_state["pw_drawer_open"] = False
    if "pw_separate_axes" not in st.session_state:
        st.session_state["pw_separate_axes"] = True
    if "pw_merge_y_axes_quick" not in st.session_state:
        st.session_state["pw_merge_y_axes_quick"] = not st.session_state["pw_separate_axes"]

    linked_df = st.session_state.get("pw_linked_df")
    up_bytes = st.session_state.get("pw_uploaded_bytes")
    up_name = st.session_state.get("pw_uploaded_name")
    sheet = st.session_state.get("pw_active_sheet")

    try:
        if linked_df is not None:
            raw = linked_df.copy()
            src = st.session_state.get("pw_linked_src", "Flash Model Dataset")
        elif up_bytes is not None and up_name:
            raw = read_table(up_bytes, up_name, sheet)
            src = up_name
        else:
            raw, src = sample_raw(), "Built-in sample data"
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read file: {exc}")
        return

    cols = list(raw.columns)
    default_ts = detect_ts(raw)
    ts_col = st.session_state.get("pw_ts_col") if st.session_state.get("pw_ts_col") in cols else default_ts
    fill_mode = st.session_state.get("pw_fill_mode", FILL_MODES[0])

    df = prepare_trends_df(raw, ts_col, fill_mode)
    if df.empty or len(df) < 2:
        st.session_state["pw_drawer_open"] = True
        st.error("No usable numeric tags found (needs at least 2 timestamps). Click **📂 Data Source** or open **☰ Parameters**.")

    tags = list(df.columns) if not df.empty else []

    if "pw_selected_tags" in st.session_state:
        valid_sel = [t for t in st.session_state["pw_selected_tags"] if t in tags]
        st.session_state["pw_selected_tags"] = valid_sel if valid_sel else ([tags[0]] if tags else [])
    elif tags:
        st.session_state["pw_selected_tags"] = [tags[0]]

    c_search_drop, c_up, c_menu = st.columns([4.8, 1.0, 1.1], vertical_alignment="center")
    with c_search_drop:
        st.markdown('<div class="pw-clean-search">', unsafe_allow_html=True)
        selected_tags = st.multiselect(
            "Search trends",
            options=tags,
            key="pw_selected_tags",
            placeholder="🔍 Search trends (e.g., NGL_C2, RES_C1, C2_rec_pct, err_top_F, Inferred)...",
            label_visibility="collapsed",
        )
        st.markdown("</div>", unsafe_allow_html=True)

    if not selected_tags and tags:
        selected_tags = [tags[0]]
        st.session_state["pw_selected_tags"] = selected_tags

    components.html(PERSISTENT_SEARCH_JS, height=0, width=0)

    with c_up.popover("📂 Data Source", **BTN_KW):
        flash_sources = []
        if "flash_final_df" in st.session_state:
            flash_sources.append("Flash Results (Calculated Splits)")
        if "flash_raw_df" in st.session_state:
            flash_sources.append("Flash Input Data")

        if flash_sources:
            picked_src = st.selectbox("Load from Flash Session", ["— Keep current —"] + flash_sources, key="pw_flash_src_pick")
            if picked_src != "— Keep current —":
                if picked_src == "Flash Results (Calculated Splits)":
                    st.session_state["pw_linked_df"] = st.session_state["flash_final_df"].copy()
                elif picked_src == "Flash Input Data":
                    st.session_state["pw_linked_df"] = st.session_state["flash_raw_df"].copy()
                st.session_state["pw_linked_src"] = picked_src
                st.session_state.pop("pw_selected_tags", None)
                st.rerun()
            st.divider()

        up_top = st.file_uploader("Upload Excel (.xlsx) or CSV", type=["xlsx", "xlsm", "csv"], key="pw_uploader_top")
        _pw_handle_upload(up_top)
        if linked_df is None and up_bytes is not None and up_name and up_name.lower().endswith((".xlsx", ".xlsm")):
            sheets_top = list_sheets(up_bytes)
            if len(sheets_top) > 1:
                st.selectbox("Select Sheet", sheets_top, key="pw_active_sheet")
        st.caption(f"Active: **{src}** ({len(raw):,} rows)")

    drawer_open = st.session_state.get("pw_drawer_open", False)
    if c_menu.button(
        "✕ Close" if drawer_open else "☰ Parameters",
        key="pw_toggle_drawer_btn",
        type="primary" if drawer_open else "secondary",
        **BTN_KW,
    ):
        st.session_state["pw_drawer_open"] = not drawer_open
        st.rerun()

    if df.empty or len(df) < 2:
        return

    if linked_df is not None:
        raw = render_inferred_column_builder(raw, state_key="pw_linked_df", key_prefix="pw_linked")
        df = prepare_trends_df(raw, ts_col, fill_mode)
        tags = list(df.columns)

    show_mean = st.session_state.get("pw_show_mean", True)
    separate_axes = st.session_state.get("pw_separate_axes", True)
    chart_type = st.session_state.get("pw_chart_type", CHART_TYPES[0])

    if drawer_open:
        chart_pane, drawer_pane = st.columns([2.15, 1.0], gap="large", vertical_alignment="top")
    else:
        chart_pane = st.container()
        drawer_pane = None

    if drawer_open and drawer_pane is not None:
        with drawer_pane:
            with st.expander("📂 Timestamp & Missing Value Settings", expanded=False):
                sc1, sc2 = st.columns(2)
                sc1.selectbox("Timestamp col", cols, index=cols.index(ts_col), key="pw_ts_col")
                sc2.selectbox("Missing values", FILL_MODES, key="pw_fill_mode")
                st.caption(f"**{src}** · {len(raw):,} rows")

            st.markdown('<div class="gw-pane-title">Chart Style, Axes & Statistics</div>', unsafe_allow_html=True)

            ct_col, ins_col = st.columns(2)
            chart_type = ct_col.selectbox("Trend Type", CHART_TYPES, key="pw_chart_type", label_visibility="collapsed")
            inspect_tag = (
                ins_col.selectbox("Inspect tag", selected_tags, key="pw_inspect_tag", label_visibility="collapsed")
                if len(selected_tags) > 1 else selected_tags[0]
            )

            t_ax, t_mn = st.columns(2)
            separate_axes = t_ax.toggle("Separate Y-axes", key="pw_separate_axes", on_change=_pw_on_separate_toggle)
            show_mean = t_mn.toggle("Show mean lines", value=show_mean, key="pw_show_mean")

            idx_color = PALETTE[selected_tags.index(inspect_tag) % len(PALETTE)]
            s_stat = df[inspect_tag].dropna()
            if len(s_stat) >= 2:
                end_val = float(s_stat.iloc[-1])
                mean_val = float(s_stat.mean())
                mn_val = float(s_stat.min())
                mx_val = float(s_stat.max())
                n = len(s_stat)
                q25, q75 = float(s_stat.quantile(0.25)), float(s_stat.quantile(0.75))
                std = float(s_stat.std(ddof=1))
                var = float(s_stat.var(ddof=1))

                st.markdown(range_bar(mn_val, mx_val, end_val, idx_color), unsafe_allow_html=True)
                cards = [
                    stat_card("Mean (Average)", fmt(mean_val), "Arithmetic average"),
                    stat_card("Median", fmt(s_stat.median()), "50th percentile"),
                    stat_card("Dataset Min", fmt(mn_val), f"{fmt_ts_short(s_stat.idxmin())}"),
                    stat_card("Dataset Max", fmt(mx_val), f"{fmt_ts_short(s_stat.idxmax())}"),
                    stat_card("Std Deviation (σ)", fmt(std), "Sample (n − 1)"),
                    stat_card("Variance (σ²)", fmt(var), "Sample (n − 1)"),
                    stat_card("Range (Max − Min)", fmt(mx_val - mn_val), f"IQR <b>{fmt(q75 - q25)}</b>"),
                    stat_card("95th Percentile", fmt(s_stat.quantile(0.95)), f"Samples (N) <b>{n:,}</b>"),
                ]
                st.markdown(f'<div class="gw-grid-pane">{"".join(cards)}</div>', unsafe_allow_html=True)

    with chart_pane:
        badges = []
        for idx, t in enumerate(selected_tags):
            color = PALETTE[idx % len(PALETTE)]
            st_ser = df[t].dropna()
            if len(st_ser) >= 1:
                last_v = fmt(float(st_ser.iloc[-1]))
                avg_v = fmt(float(st_ser.mean()))
                badges.append(
                    f'<div class="gw-leg-item">'
                    f'<span class="gw-leg-dot" style="background:{color}"></span>'
                    f'<span class="gw-leg-name">{esc(t)}</span>'
                    f'<span class="gw-leg-stat">Latest <b>{last_v}</b> · Mean <b>{avg_v}</b></span>'
                    f'</div>'
                )
        axis_mode_label = "Shared Y-Axis" if (len(selected_tags) > 1 and not separate_axes) else "Multi Y-Axes"
        window_info = (
            f"{chart_type} · {axis_mode_label if len(selected_tags) > 1 else 'Single Y-Axis'} · "
            f"{fmt_ts(df.index[0])} → {fmt_ts(df.index[-1])}"
        )
        legend_html = (
            f'<div class="gw-legend-strip">{"".join(badges)}'
            f'<span class="gw-window-badge">{window_info}</span></div>'
        )

        if len(selected_tags) > 1:
            leg_col, merge_col = st.columns([5.6, 1.15], vertical_alignment="center")
            leg_col.markdown(legend_html, unsafe_allow_html=True)
            merge_col.toggle(
                "Merge Y-axes",
                key="pw_merge_y_axes_quick",
                on_change=_pw_on_merge_toggle,
                help="Combine all selected trends onto one shared Y-axis scale.",
            )
            separate_axes = not st.session_state.get("pw_merge_y_axes_quick", False)

            rem_cols = st.columns(min(len(selected_tags), 8))
            for idx, t in enumerate(selected_tags):
                rem_cols[idx % 8].button(
                    f"✕ {t}",
                    key=f"pw_rem_chip_{t}",
                    on_click=_pw_remove_tag,
                    args=(t,),
                    help=f"Remove {t} from chart",
                    **BTN_KW,
                )
        else:
            st.markdown(legend_html, unsafe_allow_html=True)

        fig = build_multi_figure(
            df,
            selected_tags,
            show_mean=show_mean,
            separate_axes=separate_axes,
            chart_type=chart_type,
            chart_height=500,
        )
        st.plotly_chart(
            fig,
            key="pw_main_chart",
            config={
                "displayModeBar": "hover",
                "scrollZoom": True,
                "displaylogo": False,
                "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"],
            },
            **PLOT_KW,
        )


# --------------------------------------------------------------------------- #
# MODAL POPUPS & FLASH CONFIGURATION HELPERS
# --------------------------------------------------------------------------- #
def _default_flash_solver_cfg() -> dict:
    return {
        "c1_c2_ratio": 0.015,
        "r2_min": 0.30,
        "r2_max": 0.999,
        "r3_min": 0.90,
        "r3_max": 0.999,
        "x0_r2": 0.85,
        "x0_r3": 0.99,
        "err_tol_f": 0.05,
        "p_atm_psi": 14.696,
        "use_parallel": True,
        "n_workers": min(4, os.cpu_count() or 2),
    }


def _auto_map_columns(cols: list[str]) -> dict:
    def _find(target: str, fallback_idx: int = 0) -> str:
        for c in cols:
            if c.lower() == target.lower():
                return c
        for c in cols:
            if target.lower() in c.lower():
                return c
        return cols[min(fallback_idx, len(cols) - 1)]

    mapping = {
        "ts": _find("Timestamp", 0),
        "feed": _find("feed_MMSCFD", 1),
        "t_bot": _find("T_bot_F", 2),
        "p_bot": _find("P_bot_psig", 3),
        "t_top": _find("T_top_F", 4),
        "p_top": _find("P_top_psig", 5),
    }
    for comp in COMP_NAMES:
        mapping[f"comp_{comp}"] = _find(comp, 0)
    return mapping


def _clear_flash_results() -> None:
    st.session_state.pop("flash_final_df", None)
    st.session_state.pop("flash_status_df", None)
    st.session_state.pop("flash_cfg_df", None)
    st.session_state.pop("flash_excel_bytes", None)
    st.session_state.pop("flash_metrics", None)
    st.session_state["flash_results_revealed"] = False


@st.dialog("📥 Upload Input Excel or CSV Workbook", width="large")
def modal_flash_upload() -> None:
    st.caption("Upload an Excel (`.xlsx`, `.xlsm`, `.xls`) or `.csv` dataset containing feed rate, composition (`C1`–`CO2`), and tower T/P tags.")

    up_file = st.file_uploader(
        "Choose Input File",
        type=["xlsx", "xlsm", "xls", "csv"],
        key="modal_flash_uploader",
    )

    selected_sheet: str | int | None = 0
    if up_file is not None and up_file.name.lower().endswith((".xlsx", ".xlsm", ".xls")):
        sheets = list_sheets(up_file.getvalue())
        default_idx = sheets.index("clean_data") if "clean_data" in sheets else 0
        selected_sheet = st.selectbox("Select Excel Sheet", options=sheets, index=default_idx, key="modal_flash_sheet_sel")

    if up_file is not None:
        file_sig = (up_file.name, up_file.size, selected_sheet)
        if st.session_state.get("flash_last_file_sig") != file_sig:
            try:
                raw_df = read_table(up_file.getvalue(), up_file.name, selected_sheet)
                cols = list(raw_df.columns)
                st.session_state["flash_last_file_sig"] = file_sig
                st.session_state["flash_filename"] = up_file.name
                st.session_state["flash_sheet"] = selected_sheet if isinstance(selected_sheet, str) else "Sheet 1"
                st.session_state["flash_raw_df"] = raw_df
                st.session_state["flash_col_map"] = _auto_map_columns(cols)
                st.session_state.setdefault("flash_solver_cfg", _default_flash_solver_cfg())
                _clear_flash_results()
            except Exception as exc:  # noqa: BLE001
                st.error(f"❌ Could not read file: {exc}")

    if "flash_raw_df" in st.session_state and st.session_state.get("flash_filename"):
        df_loaded = st.session_state["flash_raw_df"]
        st.success(
            f"Loaded **{st.session_state['flash_filename']}** "
            f"({len(df_loaded):,} rows, {len(df_loaded.columns)} columns)."
        )

    c_ok, c_tmpl = st.columns([1.4, 1.2], vertical_alignment="center")
    if c_ok.button("OK", type="primary", key="flash_upload_ok_btn", **BTN_KW):
        st.rerun()

    c_tmpl.download_button(
        label="📄 Download Sample Template (.xlsx)",
        data=make_template_excel_bytes(),
        file_name="Flash_Input_Template.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key="flash_dl_tmpl_btn",
        **BTN_KW,
    )


@st.dialog("1️⃣ Input Column Mapping (Feed, T/P & Components)", width="large")
def modal_flash_col_mapping() -> None:
    raw_df = st.session_state["flash_raw_df"]
    cols = list(raw_df.columns)
    cmap = dict(st.session_state["flash_col_map"])

    def _idx(col_name: str) -> int:
        return cols.index(col_name) if col_name in cols else 0

    st.markdown("**Process & Tower Operating Tags**")
    p1, p2, p3 = st.columns(3)
    cmap["ts"] = p1.selectbox("Timestamp Column", options=["(None)"] + cols, index=(cols.index(cmap["ts"]) + 1) if cmap.get("ts") in cols else 0)
    cmap["feed"] = p2.selectbox("Feed Flow (MMSCFD)", options=cols, index=_idx(cmap["feed"]))
    cmap["t_bot"] = p3.selectbox("Bottom Temp (°F)", options=cols, index=_idx(cmap["t_bot"]))

    p4, p5, p6 = st.columns(3)
    cmap["p_bot"] = p4.selectbox("Bottom Pressure (psig)", options=cols, index=_idx(cmap["p_bot"]))
    cmap["t_top"] = p5.selectbox("Top Temp (°F)", options=cols, index=_idx(cmap["t_top"]))
    cmap["p_top"] = p6.selectbox("Top Pressure (psig)", options=cols, index=_idx(cmap["p_top"]))

    st.markdown("**Feed Composition Mole % Columns (C1 – CO2)**")
    comp_row1 = st.columns(5)
    for idx, comp in enumerate(COMP_NAMES[:5]):
        key_c = f"comp_{comp}"
        cmap[key_c] = comp_row1[idx].selectbox(comp, options=cols, index=_idx(cmap[key_c]), key=f"map_sel_{comp}")

    comp_row2 = st.columns(5)
    for idx, comp in enumerate(COMP_NAMES[5:]):
        key_c = f"comp_{comp}"
        cmap[key_c] = comp_row2[idx].selectbox(comp, options=cols, index=_idx(cmap[key_c]), key=f"map_sel_{comp}")

    if st.button("OK — Save Column Mapping", type="primary", key="save_col_map_btn", **BTN_KW):
        if cmap["ts"] == "(None)":
            cmap["ts"] = None
        st.session_state["flash_col_map"] = cmap
        st.rerun()


@st.dialog("2️⃣ Peng-Robinson Thermodynamic & Solver Settings", width="large")
def modal_flash_solver_settings() -> None:
    scfg = dict(st.session_state["flash_solver_cfg"])

    st.markdown("**Product Spec & Recovery Bounds**")
    s1, s2, s3 = st.columns(3)
    scfg["c1_c2_ratio"] = s1.number_input(
        "Target NGL C1/C2 Molar Ratio",
        min_value=0.0001,
        max_value=0.5000,
        value=float(scfg["c1_c2_ratio"]),
        step=0.001,
        format="%.4f",
        help="0.015 = 1.5% Y-grade demethanizer bottom spec.",
    )
    scfg["r2_min"] = s2.number_input("C2 Recovery Min", min_value=0.01, max_value=0.99, value=float(scfg["r2_min"]), step=0.05, format="%.3f")
    scfg["r2_max"] = s3.number_input("C2 Recovery Max", min_value=0.05, max_value=0.9999, value=float(scfg["r2_max"]), step=0.01, format="%.3f")

    s4, s5, s6 = st.columns(3)
    scfg["r3_min"] = s4.number_input("C3 Recovery Min", min_value=0.05, max_value=0.99, value=float(scfg["r3_min"]), step=0.05, format="%.3f")
    scfg["r3_max"] = s5.number_input("C3 Recovery Max", min_value=0.10, max_value=0.9999, value=float(scfg["r3_max"]), step=0.005, format="%.3f")
    scfg["err_tol_f"] = s6.number_input("Temp Residual Tol (°F)", min_value=0.001, max_value=10.0, value=float(scfg["err_tol_f"]), step=0.01, format="%.3f")

    st.markdown("**Initial Guess, Pressure Reference & Parallel Workers**")
    g1, g2, g3, g4 = st.columns(4)
    scfg["x0_r2"] = g1.number_input("Initial Guess r2", min_value=0.05, max_value=0.99, value=float(scfg["x0_r2"]), step=0.05, format="%.2f")
    scfg["x0_r3"] = g2.number_input("Initial Guess r3", min_value=0.05, max_value=0.999, value=float(scfg["x0_r3"]), step=0.01, format="%.2f")
    scfg["p_atm_psi"] = g3.number_input("Atm Offset (psi)", min_value=0.0, max_value=20.0, value=float(scfg["p_atm_psi"]), step=0.1, format="%.3f", help="Set to 0.0 if pressures are already in psia.")
    max_cpus = max(1, os.cpu_count() or 4)
    scfg["n_workers"] = g4.number_input("CPU Workers", min_value=1, max_value=max_cpus, value=min(int(scfg["n_workers"]), max_cpus), step=1)

    if st.button("OK — Apply Solver Settings", type="primary", key="save_solver_cfg_btn", **BTN_KW):
        st.session_state["flash_solver_cfg"] = scfg
        st.rerun()


@st.dialog("🔥 Peng-Robinson Flash Calculation Completed", width="large")
def modal_flash_result_ready() -> None:
    metrics = st.session_state.get("flash_metrics", {})
    total_rows = metrics.get("total_rows", 0)
    ok_rows = metrics.get("ok_rows", 0)
    flagged_rows = total_rows - ok_rows
    ok_rate = round((ok_rows / total_rows) * 100, 1) if total_rows > 0 else 0.0
    elapsed = metrics.get("elapsed_sec", 0.0)

    st.success(
        f"Flash split solved in **{elapsed:.2f}s**! **{ok_rows:,} / {total_rows:,}** rows converged cleanly "
        f"(**{ok_rate}%** OK, **{flagged_rows:,}** flagged/skipped)."
    )

    c_open, c_dl, c_close = st.columns([1.2, 1.4, 0.9], vertical_alignment="center")
    if c_open.button("📊 Open Result", type="primary", key="flash_dlg_open_btn", **BTN_KW):
        st.session_state["flash_results_revealed"] = True
        st.rerun()

    if "flash_excel_bytes" in st.session_state:
        c_dl.download_button(
            label="⬇️ Download Result (.xlsx)",
            data=st.session_state["flash_excel_bytes"],
            file_name="Demethanizer_Flash_Results.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="flash_dlg_dl_btn",
            **BTN_KW,
        )

    if c_close.button("✕ Close", key="flash_dlg_close_btn", **BTN_KW):
        st.rerun()


# --------------------------------------------------------------------------- #
# WORKSPACE 2: PENG-ROBINSON FLASH CALCULATOR STUDIO (TILE DASHBOARD)
# --------------------------------------------------------------------------- #
def render_flash_workspace(run_clicked: bool = False) -> None:
    has_data = "flash_raw_df" in st.session_state

    # ---- Top Row: 3 Compact Tiles (Upload | Column Mapping | Solver Settings) ---- #
    t_col1, t_col2, t_col3 = st.columns(3, gap="medium")

    # Tile 1: Upload Input Workbook
    with t_col1:
        with st.container(border=True):
            if has_data:
                fname = esc(st.session_state.get("flash_filename", "Input.xlsx"))
                sheet_lbl = esc(st.session_state.get("flash_sheet", "Sheet 1"))
                r_len = len(st.session_state["flash_raw_df"])
                c_len = len(st.session_state["flash_raw_df"].columns)
                st.markdown(
                    f'<div class="lbt-tile-header">'
                    f'<span class="lbt-tile-title">📥 Input Dataset</span>'
                    f'<span class="lbt-tile-badge ok">Loaded</span>'
                    f'</div>'
                    f'<div class="lbt-tile-body">'
                    f'File: <b>{fname}</b> ({sheet_lbl})<br>'
                    f'Rows: <b>{r_len:,}</b> &nbsp;·&nbsp; Columns: <b>{c_len}</b>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="lbt-tile-header">'
                    '<span class="lbt-tile-title">📥 Input Dataset</span>'
                    '<span class="lbt-tile-badge">Step 1</span>'
                    '</div>'
                    '<div class="lbt-tile-body">'
                    'No file uploaded yet.<br>Click below to upload <b>.xlsx / .csv</b> or grab a template.'
                    '</div>',
                    unsafe_allow_html=True,
                )
            if st.button("📂 Upload / Template", key="open_flash_upload_modal", type="primary" if not has_data else "secondary", **BTN_KW):
                modal_flash_upload()

    # Tile 2: Column Mapping
    with t_col2:
        with st.container(border=True):
            if has_data:
                cmap = st.session_state["flash_col_map"]
                feed_c = esc(cmap.get("feed", ""))
                tb_c = esc(cmap.get("t_bot", ""))
                tt_c = esc(cmap.get("t_top", ""))
                st.markdown(
                    f'<div class="lbt-tile-header">'
                    f'<span class="lbt-tile-title">1️⃣ Column Mapping</span>'
                    f'<span class="lbt-tile-badge ok">16 Tags Mapped</span>'
                    f'</div>'
                    f'<div class="lbt-tile-body">'
                    f'Feed: <b>{feed_c}</b> &nbsp;·&nbsp; C1–CO2: <b>Mapped</b><br>'
                    f'Tower T: <b>{tb_c}</b> / <b>{tt_c}</b>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="lbt-tile-header">'
                    '<span class="lbt-tile-title">1️⃣ Column Mapping</span>'
                    '<span class="lbt-tile-badge">Locked</span>'
                    '</div>'
                    '<div class="lbt-tile-body">'
                    'Map Timestamp, Feed, T_bot, P_bot, T_top, P_top, and C1–CO2.<br><i>Upload dataset first.</i>'
                    '</div>',
                    unsafe_allow_html=True,
                )
            if st.button("🧭 Edit Column Mapping", key="open_flash_map_modal", disabled=not has_data, **BTN_KW):
                modal_flash_col_mapping()

    # Tile 3: Thermodynamic & Solver Settings
    with t_col3:
        with st.container(border=True):
            if has_data:
                scfg = st.session_state["flash_solver_cfg"]
                ratio_v = scfg["c1_c2_ratio"]
                tol_v = scfg["err_tol_f"]
                wk_v = scfg["n_workers"]
                st.markdown(
                    f'<div class="lbt-tile-header">'
                    f'<span class="lbt-tile-title">2️⃣ PR Flash &amp; Solver</span>'
                    f'<span class="lbt-tile-badge ok">{wk_v} Cores</span>'
                    f'</div>'
                    f'<div class="lbt-tile-body">'
                    f'NGL C1/C2 Spec: <b>{ratio_v:.4f}</b> &nbsp;·&nbsp; Tol: <b>±{tol_v}°F</b><br>'
                    f'C2 Bounds: <b>[{scfg["r2_min"]}–{scfg["r2_max"]}]</b> &nbsp;·&nbsp; C3: <b>[{scfg["r3_min"]}–{scfg["r3_max"]}]</b>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="lbt-tile-header">'
                    '<span class="lbt-tile-title">2️⃣ PR Flash &amp; Solver</span>'
                    '<span class="lbt-tile-badge">Locked</span>'
                    '</div>'
                    '<div class="lbt-tile-body">'
                    'Configure Peng-Robinson recovery bounds, C1/C2 spec, and CPU workers.<br><i>Upload dataset first.</i>'
                    '</div>',
                    unsafe_allow_html=True,
                )
            if st.button("⚙️ Edit Solver Settings", key="open_flash_solver_modal", disabled=not has_data, **BTN_KW):
                modal_flash_solver_settings()

    if not has_data:
        return

    # ---- Game-Style Live Execution Progress HUD (Triggered by Top-Right Run Button) ---- #
    hud_placeholder = st.empty()

    if run_clicked:
        try:
            t_start = time.perf_counter()
            raw_df = st.session_state["flash_raw_df"].copy()
            cmap = st.session_state["flash_col_map"]
            scfg = st.session_state["flash_solver_cfg"]

            # Stage 1: Validate & Extract NumPy Arrays
            hud_placeholder.markdown(
                render_hud_html(
                    stage_text="Stage 1 / 3 — Preparing Feed & Tower Operating Arrays",
                    pct=5,
                    eta_text="Initializing Peng-Robinson EOS...",
                    left_comment=f"Validating <b>{len(raw_df):,}</b> rows across 10 components (C1–CO2)",
                    right_comment=f"Workers: <b>{scfg['n_workers']} CPU core(s)</b>",
                ),
                unsafe_allow_html=True,
            )

            comp_cols = [cmap[f"comp_{c}"] for c in COMP_NAMES]
            num_cols = [cmap["feed"]] + comp_cols + [cmap["t_bot"], cmap["p_bot"], cmap["t_top"], cmap["p_top"]]
            num_df = raw_df[num_cols].apply(pd.to_numeric, errors="coerce")

            feeds = num_df[cmap["feed"]].to_numpy(dtype=float)
            mols = num_df[comp_cols].to_numpy(dtype=float)
            tbots = num_df[cmap["t_bot"]].to_numpy(dtype=float)
            pbots = num_df[cmap["p_bot"]].to_numpy(dtype=float)
            ttops = num_df[cmap["t_top"]].to_numpy(dtype=float)
            ptops = num_df[cmap["p_top"]].to_numpy(dtype=float)

            ts_col = cmap.get("ts")
            ts_vals = raw_df[ts_col].tolist() if (ts_col and ts_col in raw_df.columns) else [None] * len(raw_df)
            total_rows = len(raw_df)

            tasks = [
                (
                    i, ts_col, ts_vals[i], cmap["feed"], feeds[i],
                    mols[i], tbots[i], pbots[i], ttops[i], ptops[i], scfg,
                )
                for i in range(total_rows)
            ]

            # Stage 2: Parallel / Sequential Row-by-Row Flash Solving with Live HUD
            rows_out = []
            ok_so_far = 0
            flagged_so_far = 0
            update_step = max(1, total_rows // 50)
            n_workers = int(scfg.get("n_workers", 1))

            def _update_hud(idx_done: int, ts_item):
                elapsed = max(0.01, time.perf_counter() - t_start)
                rate = idx_done / elapsed
                rem_sec = (total_rows - idx_done) / rate if rate > 0 else 0.0
                eta_str = f"~{rem_sec:.1f}s remaining ({rate:.1f} rows/s)" if rem_sec >= 0.3 else f"Almost done ({rate:.1f} rows/s)"
                pct = 8 + int((idx_done / max(1, total_rows)) * 84)
                ts_lbl = str(ts_item)[:16] if (ts_item is not None and pd.notnull(ts_item)) else f"Row {idx_done}"
                hud_placeholder.markdown(
                    render_hud_html(
                        stage_text=f"Stage 2 / 3 — Solving Peng-Robinson Flash Split (Row {idx_done:,} of {total_rows:,})",
                        pct=pct,
                        eta_text=eta_str,
                        left_comment=f"Processing Timestamp: <b>{esc(ts_lbl)}</b>",
                        right_comment=f"OK: <b>{ok_so_far:,}</b> &nbsp;|&nbsp; Flagged/Skipped: <b>{flagged_so_far:,}</b>",
                    ),
                    unsafe_allow_html=True,
                )

            if n_workers > 1 and total_rows >= 4:
                try:
                    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as pool:
                        for idx, out in enumerate(pool.map(_solve_row_worker, tasks, chunksize=8), start=1):
                            rows_out.append(out)
                            if out.get("status") == "OK":
                                ok_so_far += 1
                            else:
                                flagged_so_far += 1
                            if idx == 1 or idx == total_rows or (idx % update_step == 0):
                                _update_hud(idx, ts_vals[idx - 1])
                except Exception:  # Fallback cleanly if environment blocks multiprocessing
                    _init_worker()
                    for idx, task in enumerate(tasks, start=1):
                        out = _solve_row_worker(task)
                        rows_out.append(out)
                        if out.get("status") == "OK":
                            ok_so_far += 1
                        else:
                            flagged_so_far += 1
                        if idx == 1 or idx == total_rows or (idx % update_step == 0):
                            _update_hud(idx, ts_vals[idx - 1])
            else:
                _init_worker()
                for idx, task in enumerate(tasks, start=1):
                    out = _solve_row_worker(task)
                    rows_out.append(out)
                    if out.get("status") == "OK":
                        ok_so_far += 1
                    else:
                        flagged_so_far += 1
                    if idx == 1 or idx == total_rows or (idx % update_step == 0):
                        _update_hud(idx, ts_vals[idx - 1])

            # Stage 3: Merge Input Columns + Export Workbook
            hud_placeholder.markdown(
                render_hud_html(
                    stage_text="Stage 3 / 3 — Merging Input Columns & Packaging Excel Report",
                    pct=96,
                    eta_text="Finalizing...",
                    left_comment="Combining original input columns with NGL / Residue flash outputs",
                    right_comment="Building 3-sheet Excel workbook",
                ),
                unsafe_allow_html=True,
            )

            calc_df = pd.DataFrame(rows_out)
            input_df = raw_df.reset_index(drop=True)
            extra_calc_cols = [c for c in calc_df.columns if c not in input_df.columns]
            final_df = pd.concat([input_df, calc_df[extra_calc_cols]], axis=1)

            status_summary_df = build_status_summary_df(final_df)
            cfg_df = pd.DataFrame([{"Parameter": k, "Value": str(v)} for k, v in scfg.items()])
            excel_bytes = generate_flash_excel_bytes(final_df, status_summary_df, cfg_df)

            total_elapsed = time.perf_counter() - t_start
            hud_placeholder.empty()

            st.session_state["flash_final_df"] = final_df
            st.session_state["flash_status_df"] = status_summary_df
            st.session_state["flash_cfg_df"] = cfg_df
            st.session_state["flash_excel_bytes"] = excel_bytes
            st.session_state["flash_results_revealed"] = False
            st.session_state["flash_metrics"] = {
                "total_rows": total_rows,
                "ok_rows": ok_so_far,
                "flagged_rows": flagged_so_far,
                "elapsed_sec": round(total_elapsed, 2),
                "mean_c2_rec": round(float(pd.to_numeric(final_df.get("C2_rec_pct"), errors="coerce").mean()), 2)
                if "C2_rec_pct" in final_df.columns else 0.0,
                "mean_c3_rec": round(float(pd.to_numeric(final_df.get("C3_rec_pct"), errors="coerce").mean()), 2)
                if "C3_rec_pct" in final_df.columns else 0.0,
            }
            st.session_state["trigger_flash_modal"] = True
            st.rerun()

        except Exception as exc:  # noqa: BLE001
            hud_placeholder.empty()
            st.exception(exc)

    if st.session_state.pop("trigger_flash_modal", False):
        modal_flash_result_ready()

    # ---- Main Page Summary (ONLY KPI Metrics + Solver Status Summary) ---- #
    if "flash_final_df" in st.session_state and st.session_state["flash_final_df"] is not None:
        final_df = st.session_state["flash_final_df"]
        status_summary_df = build_status_summary_df(final_df)
        metrics = st.session_state["flash_metrics"]

        st.divider()
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Rows Evaluated", f"{metrics['total_rows']:,}")
        m2.metric("Converged (OK)", f"{metrics['ok_rows']:,}")
        m3.metric("Flagged / Skipped", f"{metrics['flagged_rows']:,}")
        m4.metric("Avg C2 Recovery", f"{metrics['mean_c2_rec']:.2f}%")
        m5.metric("Avg C3 Recovery", f"{metrics['mean_c3_rec']:.2f}%")

        if not status_summary_df.empty:
            with st.container(border=True):
                st.markdown("#### 🚨 Solver Convergence & Flag Summary")
                st.caption("Breakdown of Peng-Robinson flash convergence status across all processed rows:")
                st.dataframe(safe_display_df(status_summary_df), hide_index=True, **DF_KW)

        # ---- Full Results View (Rendered ONLY after user clicks 'Open Result') ---- #
        if st.session_state.get("flash_results_revealed", False):
            st.divider()
            res_head_l, res_head_r = st.columns([4.5, 1.0], vertical_alignment="center")
            res_head_l.subheader("📊 Demethanizer Flash Split Results & Trend Explorer")
            if res_head_r.button("✕ Close Results", key="hide_flash_results_btn", **BTN_KW):
                st.session_state["flash_results_revealed"] = False
                st.rerun()

            dl_xlsx, dl_csv, pw_jump = st.columns([2.2, 1.8, 1.4], vertical_alignment="center")
            dl_xlsx.download_button(
                label="⬇️ Download Excel Report (.xlsx — 3 Sheets)",
                data=st.session_state["flash_excel_bytes"],
                file_name="Demethanizer_Flash_Results.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
                **BTN_KW,
            )
            dl_csv.download_button(
                label="⬇️ Download CSV (.csv)",
                data=final_df.to_csv(index=False).encode("utf-8"),
                file_name="Demethanizer_Flash_Results.csv",
                mime="text/csv",
                **BTN_KW,
            )
            if pw_jump.button("📈 Open in Full PlantWatch", **BTN_KW):
                st.session_state["pw_linked_df"] = final_df.copy()
                st.session_state["pw_linked_src"] = "Demethanizer Flash Results"
                st.session_state["active_workspace"] = "📈 PlantWatch Trend Explorer"
                st.session_state.pop("pw_selected_tags", None)
                st.rerun()

            final_df = render_inferred_column_builder(
                final_df,
                state_key="flash_final_df",
                key_prefix="flash_res",
            )

            flagged_only = final_df[final_df["status"].astype(str) != "OK"] if "status" in final_df.columns else pd.DataFrame()

            tab_res, tab_status, tab_flagged, tab_trend, tab_cfg = st.tabs([
                "📋 Flash_Results (All Input + Output Columns)",
                "🚨 Status_Summary (Excel Sheet)",
                f"🔍 Flagged / Skipped Rows ({len(flagged_only)})",
                "📈 PlantWatch Trend Explorer",
                "⚙️ Solver_Config (Excel Sheet)",
            ])

            with tab_res:
                st.dataframe(safe_display_df(final_df), height=460, **DF_KW)

            with tab_status:
                st.dataframe(safe_display_df(status_summary_df), hide_index=True, **DF_KW)

            with tab_flagged:
                if flagged_only.empty:
                    st.success("🎉 100% of rows converged with status OK!")
                else:
                    st.dataframe(safe_display_df(flagged_only), height=420, **DF_KW)

            with tab_trend:
                ts_col = st.session_state["flash_col_map"].get("ts") or detect_ts(final_df)
                trend_df = prepare_trends_df(final_df, ts_col, FILL_MODES[2])
                if trend_df.empty or len(trend_df) < 2:
                    st.info("At least 2 timestamp rows with numeric values are required to render interactive trends.")
                else:
                    trend_tags = list(trend_df.columns)
                    default_pair = [c for c in ["C2_rec_pct", "C3_rec_pct"] if c in trend_tags]
                    if not default_pair:
                        default_pair = [trend_tags[0]]

                    t_c1, t_c2, t_c3, t_c4 = st.columns([3.4, 1.2, 1.0, 1.0], vertical_alignment="center")
                    chosen_trends = t_c1.multiselect(
                        "Select Flash columns to trend (Recoveries, NGL/Residue Flows, Mole %, Residuals, or Inferred Columns)",
                        options=trend_tags,
                        default=default_pair,
                        key="flash_embedded_trend_tags",
                    )
                    f_chart_type = t_c2.selectbox("Chart Style", CHART_TYPES, key="flash_emb_chart_type", label_visibility="collapsed")
                    f_merge_y = t_c3.toggle("Merge Y-axes", value=False, key="flash_emb_merge_y")
                    f_show_mean = t_c4.toggle("Mean lines", value=True, key="flash_emb_show_mean")

                    if chosen_trends:
                        f_fig = build_multi_figure(
                            trend_df,
                            chosen_trends,
                            show_mean=f_show_mean,
                            separate_axes=not f_merge_y,
                            chart_type=f_chart_type,
                            chart_height=460,
                        )
                        st.plotly_chart(
                            f_fig,
                            key="flash_embedded_plotly",
                            config={
                                "displayModeBar": "hover",
                                "scrollZoom": True,
                                "displaylogo": False,
                                "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"],
                            },
                            **PLOT_KW,
                        )

            with tab_cfg:
                st.dataframe(safe_display_df(st.session_state["flash_cfg_df"]), hide_index=True, **DF_KW)


# --------------------------------------------------------------------------- #
# MAIN ENTRYPOINT & UNIFIED NAVIGATION HEADER
# --------------------------------------------------------------------------- #
def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)

    if "active_workspace" not in st.session_state:
        st.session_state["active_workspace"] = "🔥 Demethanizer Flash Studio"

    has_data = "flash_raw_df" in st.session_state
    has_results = "flash_final_df" in st.session_state and st.session_state["flash_final_df"] is not None

    h_brand, h_nav, h_actions = st.columns([1.7, 3.2, 1.4], vertical_alignment="center")
    h_brand.markdown(
        f'<div class="gw-brand-wrap">'
        f'<div class="gw-brand"><span class="dot"></span>PlantWatch & Flash Studio</div>'
        f'<div class="gw-author">by <b>{esc(AUTHOR_NAME)}</b></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    workspace = h_nav.radio(
        "Workspace",
        options=["🔥 Demethanizer Flash Studio", "📈 PlantWatch Trend Explorer"],
        key="active_workspace",
        horizontal=True,
        label_visibility="collapsed",
    )

    run_clicked = False
    if workspace == "🔥 Demethanizer Flash Studio":
        with h_actions:
            st.markdown('<div class="top-pill-actions">', unsafe_allow_html=True)
            if has_results:
                act_c1, act_c2 = st.columns(2, gap="small")
                run_clicked = act_c1.button(
                    "▶ Run",
                    key="top_flash_run_btn",
                    type="primary",
                    disabled=not has_data,
                    **BTN_KW,
                )
                if act_c2.button("📊 Results", key="top_flash_results_btn", **BTN_KW):
                    modal_flash_result_ready()
            else:
                _, act_right = st.columns([0.8, 1.2])
                run_clicked = act_right.button(
                    "▶ Run",
                    key="top_flash_run_btn",
                    type="primary",
                    disabled=not has_data,
                    **BTN_KW,
                )
            st.markdown("</div>", unsafe_allow_html=True)

        render_flash_workspace(run_clicked=run_clicked)
    else:
        render_plantwatch_workspace()


if __name__ == "__main__":
    main()
