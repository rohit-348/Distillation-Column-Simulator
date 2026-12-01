import io
import os
import time
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from thermo import ChemicalConstantsPackage, PRMIX, CEOSLiquid, CEOSGas, FlashVL

st.set_page_config(page_title="Cryo Demethanizer Recovery Calculator", page_icon="❄️", layout="wide")

IDS = ['methane', 'ethane', 'propane', 'isobutane', 'n-butane',
       'isopentane', 'pentane', 'hexane', 'nitrogen', 'carbon dioxide']
NAMES = ['C1', 'C2', 'C3', 'iC4', 'nC4', 'iC5', 'nC5', 'C6+', 'N2', 'CO2']
FIXED_SPLITS = np.array([np.nan, np.nan, np.nan, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0], dtype=float)

@st.cache_resource
def get_flasher():
    const, props = ChemicalConstantsPackage.from_IDs(IDS)
    kw = dict(Pcs=const.Pcs, Tcs=const.Tcs, omegas=const.omegas)
    gas = CEOSGas(PRMIX, eos_kwargs=kw, HeatCapacityGases=props.HeatCapacityGases)
    liq = CEOSLiquid(PRMIX, eos_kwargs=kw, HeatCapacityGases=props.HeatCapacityGases)
    return FlashVL(const, props, liquid=liq, gas=gas)

flasher = get_flasher()

def degF_to_K(t_f):
    return (t_f - 32.0) * 5.0 / 9.0 + 273.15

def psig_to_Pa(p, p_atm):
    return (p + p_atm) * 6894.757

def split_streams(F, r2, r3, c1_c2_ratio):
    r = FIXED_SPLITS.copy()
    r[1], r[2] = r2, r3
    ngl = r * F
    ngl[0] = min(c1_c2_ratio * ngl[1], 0.99 * F[0])
    return ngl, F - ngl

def solve_point(F, T_bot, P_bot, T_top, P_top, cfg, status_cb=None):
    eval_n = {"count": 0}
    lo = [cfg["r2_min"], cfg["r3_min"]]
    hi = [cfg["r2_max"], cfg["r3_max"]]
    tol_k = cfg["err_tol_f"] * 5.0 / 9.0

    def resid(p):
        eval_n["count"] += 1
        if status_cb is not None and eval_n["count"] <= 6:
            status_cb(f"Solver Eval #{eval_n['count']}: Testing C2 Rec = {p[0]*100:.2f}%, C3 Rec = {p[1]*100:.2f}%...")
        ngl, res = split_streams(F, p[0], p[1], cfg["c1_c2_ratio"])
        Tb = flasher.flash(zs=(ngl / ngl.sum()).tolist(), P=P_bot, VF=0).T
        Tt = flasher.flash(zs=(res / res.sum()).tolist(), P=P_top, VF=1).T
        return [Tb - T_bot, Tt - T_top]

    best = None
    for idx, x0 in enumerate([(0.85, 0.99), (0.50, 0.98), (0.35, 0.96), (0.92, 0.999)], start=1):
        if status_cb is not None:
            status_cb(f"Optimization Trial #{idx}: Starting from C2={x0[0]*100:.0f}%, C3={x0[1]*100:.0f}%...")
        try:
            x0_clip = tuple(np.clip(x0, lo, hi))
            sol = least_squares(resid, x0_clip, bounds=(lo, hi), ftol=1e-6, xtol=1e-6, gtol=1e-6)
            ngl, res = split_streams(F, sol.x[0], sol.x[1], cfg["c1_c2_ratio"])
            cand = (sol.x, ngl, res, sol.fun)
        except Exception:
            continue
        if best is None or np.max(np.abs(cand[3])) < np.max(np.abs(best[3])):
            best = cand
        if np.max(np.abs(best[3])) <= tol_k:
            break
    return best

st.title("❄️ Cryogenic Demethanizer Recovery Calculator (Peng-Robinson Flash)")

with st.sidebar:
    st.header("⚙️ Solver & Physical Parameters")
    c1_c2_ratio = st.number_input("Bottom NGL C1/C2 Ratio Spec", value=0.015, step=0.001, format="%.4f")
    r2_min = st.number_input("Min C2 Recovery Bound", value=0.30, min_value=0.01, max_value=0.95, step=0.05)
    r3_min = st.number_input("Min C3 Recovery Bound", value=0.90, min_value=0.50, max_value=0.99, step=0.02)
    err_tol_f = st.number_input("Temp Residual Tolerance (°F)", value=0.05, min_value=0.01, max_value=2.0, step=0.05)
    p_atm = st.number_input("Atmospheric Pressure (psi)", value=14.696, step=0.1)

cfg = {
    "c1_c2_ratio": float(c1_c2_ratio),
    "r2_min": float(r2_min), "r2_max": 0.999,
    "r3_min": float(r3_min), "r3_max": 0.999,
    "err_tol_f": float(err_tol_f), "p_atm": float(p_atm),
}

tab_single, tab_batch = st.tabs(["🎛️ Single-Point Calculator", "📂 Batch File Runner (.xlsx / .csv)"])

# =========================================================================
# TAB 1: SINGLE-POINT CALCULATOR (WITH FULL STREAM COMPOSITIONS & DIAGNOSTICS)
# =========================================================================
with tab_single:
    c1, c2, c3, c4, c5 = st.columns(5)
    sp_feed = c1.number_input("Feed Flow (MMSCFD)", value=185.0, step=5.0)
    sp_ttop = c2.number_input("Top Temp (°F)", value=-106.5, step=0.5)
    sp_tbot = c3.number_input("Bottom Temp (°F)", value=67.0, step=0.5)
    sp_ptop = c4.number_input("Top Pressure (psig)", value=254.0, step=1.0)
    sp_pbot = c5.number_input("Bottom Pressure (psig)", value=259.0, step=1.0)

    st.markdown("**Inlet Gas Composition (mol%)**")
    comp_cols = st.columns(10)
    defaults = [79.40, 13.30, 4.30, 0.62, 1.15, 0.25, 0.24, 0.15, 0.40, 0.19]
    sp_comps = np.array([comp_cols[i].number_input(n, value=defaults[i], format="%.3f", key=f"c_{n}") for i, n in enumerate(NAMES)])

    if st.button("🚀 Calculate C2 & C3 Recovery", type="primary"):
        t0 = time.perf_counter()
        with st.status("Running Peng-Robinson Two-Flash Solver...", expanded=True) as status_box:
            live = st.empty()
            def cb(msg):
                live.markdown(f"`[{time.perf_counter()-t0:.2f}s]` {msg}")
            F = sp_feed * sp_comps / sp_comps.sum()
            best = solve_point(F, degF_to_K(sp_tbot), psig_to_Pa(sp_pbot, p_atm), degF_to_K(sp_ttop), psig_to_Pa(sp_ptop, p_atm), cfg, cb)
            if best:
                status_box.update(label=f"✅ Solved in {time.perf_counter()-t0:.2f}s", state="complete", expanded=False)
                st.session_state["sp_best"] = (best, F)
            else:
                status_box.update(label="❌ Solver failed.", state="error")

    if "sp_best" in st.session_state:
        ((r2, r3), ngl, res, err), F = st.session_state["sp_best"]
        st.divider()

        # Primary KPI Metrics
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("C2 Recovery", f"{r2*100:.2f}%")
        m2.metric("C3 Recovery", f"{r3*100:.2f}%")
        m3.metric("NGL C1/C2 Ratio", f"{ngl[0]/ngl[1]:.4f}")
        m4.metric("NGL Flow", f"{ngl.sum():.2f} MMSCFD")
        m5.metric("Residue Flow", f"{res.sum():.2f} MMSCFD")

        # Secondary Diagnostics Row
        d1, d2, d3, d4, d5 = st.columns(5)
        d1.metric("C1 Recovery to NGL", f"{100.0 * ngl[0] / F[0]:.4f}%")
        d2.metric("NGL Yield (% of Feed)", f"{100.0 * ngl.sum() / F.sum():.2f}%")
        d3.metric("Bottom Temp Error", f"{err[0] * 9.0 / 5.0:+.4f} °F")
        d4.metric("Top Temp Error", f"{err[1] * 9.0 / 5.0:+.4f} °F")
        d5.metric("Mass Balance Check", f"{ngl.sum() + res.sum() - F.sum():.2e}")

        st.divider()

        # Detailed Component Stream Table + Bar Chart
        col_tbl, col_plt = st.columns([1.45, 1.0], gap="large")

        with col_tbl:
            st.subheader("📋 Product Stream Compositions & Component Flows")
            stream_df = pd.DataFrame({
                "Component": NAMES,
                "Feed_Flow (MMSCFD)": np.round(F, 4),
                "Feed (mol%)": np.round(100.0 * F / F.sum(), 3),
                "NGL_Flow (MMSCFD)": np.round(ngl, 4),
                "NGL (mol%)": np.round(100.0 * ngl / ngl.sum(), 3),
                "Residue_Flow (MMSCFD)": np.round(res, 4),
                "Residue (mol%)": np.round(100.0 * res / res.sum(), 3),
                "NGL_Recovery (%)": np.round(100.0 * ngl / np.maximum(F, 1e-12), 2),
            })
            st.dataframe(stream_df, use_container_width=True, height=390, hide_index=True)

            # Single-row download button for this operating point
            sp_buf = io.BytesIO()
            with pd.ExcelWriter(sp_buf, engine="openpyxl") as w:
                stream_df.to_excel(w, index=False, sheet_name="Single_Point_Streams")
            sp_buf.seek(0)
            st.download_button(
                label="⬇️ Download Single-Point Stream Table (.xlsx)",
                data=sp_buf,
                file_name="Single_Point_Demethanizer_Streams.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

        with col_plt:
            st.subheader("📊 Product Composition Comparison")
            fig, ax = plt.subplots(figsize=(6.2, 4.6))
            x = np.arange(len(NAMES))
            w = 0.38
            ax.bar(x - w/2, 100.0 * ngl / ngl.sum(), width=w, label="NGL Product (mol%)", color="#0f766e")
            ax.bar(x + w/2, 100.0 * res / res.sum(), width=w, label="Residue Gas (mol%)", color="#3b82f6")
            ax.set_xticks(x)
            ax.set_xticklabels(NAMES)
            ax.set_ylabel("Mole Percent (mol%)")
            ax.set_title("NGL vs. Residue Gas Composition")
            ax.grid(axis="y", alpha=0.3)
            ax.legend()
            plt.tight_layout()
            st.pyplot(fig)

# =========================================================================
# TAB 2: BATCH FILE RUNNER (.xlsx / .csv)
# =========================================================================
with tab_batch:
    up = st.file_uploader("Upload Input File (.xlsx or .csv)", type=["xlsx", "xls", "csv"])
    if up is not None:
        ext = os.path.splitext(up.name)[1].lower()
        if ext in (".xlsx", ".xls"):
            xls = pd.ExcelFile(up)
            sh = st.selectbox("Select Sheet", xls.sheet_names)
            df = pd.read_excel(up, sheet_name=sh)
        else:
            df = pd.read_csv(up)
        df.columns = [str(c).strip() for c in df.columns]

        if st.button("▶ Run Batch Calculation", type="primary", use_container_width=True):
            t0 = time.perf_counter()
            bar = st.progress(0.0, text="Starting batch calculation...")
            rows = []
            ts_col = next((c for c in df.columns if c.lower() == "timestamp"), None)
            req = ["feed_MMSCFD"] + NAMES + ["T_bot_F", "P_bot_psig", "T_top_F", "P_top_psig"]
            num_df = df[req].apply(pd.to_numeric, errors="coerce")

            for i in range(len(df)):
                out = {ts_col: df[ts_col].iloc[i]} if ts_col else {}
                out["row"] = i
                vals = num_df.iloc[i]
                if vals.isna().any() or vals["feed_MMSCFD"] <= 0 or vals[NAMES].sum() <= 0:
                    out["status"] = "SKIPPED: missing/invalid input"
                else:
                    mol = vals[NAMES].to_numpy(dtype=float)
                    F = float(vals["feed_MMSCFD"]) * mol / mol.sum()
                    best = solve_point(
                        F, degF_to_K(vals["T_bot_F"]), psig_to_Pa(vals["P_bot_psig"], p_atm),
                        degF_to_K(vals["T_top_F"]), psig_to_Pa(vals["P_top_psig"], p_atm), cfg
                    )
                    if best is None:
                        out["status"] = "FAILED"
                    else:
                        (r2, r3), ngl, res, err = best
                        out.update({
                            "feed_MMSCFD": float(vals["feed_MMSCFD"]),
                            "C1_rec_pct": 100.0 * ngl[0] / F[0],
                            "C2_rec_pct": r2 * 100.0,
                            "C3_rec_pct": r3 * 100.0,
                            "NGL_C1_C2_ratio": ngl[0] / ngl[1],
                            "NGL_MMSCFD_eq": ngl.sum(),
                            "Residue_MMSCFD": res.sum(),
                            "NGL_pct_of_feed": 100.0 * ngl.sum() / F.sum(),
                            "err_bot_F": err[0] * 9.0 / 5.0,
                            "err_top_F": err[1] * 9.0 / 5.0,
                            "balance_check": ngl.sum() + res.sum() - F.sum(),
                            "status": "OK" if max(abs(err[0]), abs(err[1])) <= (err_tol_f * 5.0 / 9.0) else "HIGH_T_RESIDUAL",
                        })
                        for n, a, b in zip(NAMES, ngl, res):
                            out[f"NGL_{n}"] = a
                        for n, a, b in zip(NAMES, ngl, res):
                            out[f"RES_{n}"] = b
                        for n, a in zip(NAMES, ngl):
                            out[f"NGL_mol%_{n}"] = 100.0 * a / ngl.sum()
                        for n, b in zip(NAMES, res):
                            out[f"RES_mol%_{n}"] = 100.0 * b / res.sum()
                rows.append(out)
                if (i + 1) % max(1, len(df) // 100) == 0 or (i + 1) == len(df):
                    el = time.perf_counter() - t0
                    pct = (i + 1) / len(df)
                    bar.progress(pct, text=f"Row {i+1}/{len(df)} ({pct*100:.1f}%) — {el:.1f}s elapsed")

            res_df = pd.DataFrame(rows)
            st.session_state["batch_out"] = res_df
            st.success(f"Done in {time.perf_counter() - t0:.1f}s!")

    if "batch_out" in st.session_state:
        res_df = st.session_state["batch_out"]
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as w:
            res_df.to_excel(w, index=False, sheet_name="Results")
        buf.seek(0)
        st.download_button("⬇️ Download Results (.xlsx)", buf, "Cryo2_Flash_Results.xlsx", type="primary")
        st.dataframe(res_df, use_container_width=True)
