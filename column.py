import io
import os
import time
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import least_squares
from thermo import ChemicalConstantsPackage, PRMIX, CEOSLiquid, CEOSGas, FlashVL

# =========================================================================
# PAGE CONFIGURATION
# =========================================================================
st.set_page_config(
    page_title="Cryo Demethanizer Column Simulator",
    page_icon="❄️",
    layout="wide",
)

# =========================================================================
# THERMODYNAMIC CONSTANTS & WORKER ENGINE
# =========================================================================
INPUT_NAMES = ["C1", "C2", "C3", "iC4", "nC4", "iC5", "nC5", "C6+", "N2", "CO2"]
THERMO_IDS = [
    "methane", "ethane", "propane", "isobutane", "n-butane",
    "isopentane", "pentane", "hexane", "heptane", "octane",
    "nitrogen", "carbon dioxide",
]

DEFAULT_BIPS = [
    {"Comp_1": "methane", "Comp_2": "carbon dioxide", "k_ij": 0.0919},
    {"Comp_1": "ethane", "Comp_2": "carbon dioxide", "k_ij": 0.1322},
    {"Comp_1": "propane", "Comp_2": "carbon dioxide", "k_ij": 0.1241},
    {"Comp_1": "isobutane", "Comp_2": "carbon dioxide", "k_ij": 0.1200},
    {"Comp_1": "n-butane", "Comp_2": "carbon dioxide", "k_ij": 0.1333},
    {"Comp_1": "methane", "Comp_2": "nitrogen", "k_ij": 0.0311},
    {"Comp_1": "ethane", "Comp_2": "nitrogen", "k_ij": 0.0515},
    {"Comp_1": "propane", "Comp_2": "nitrogen", "k_ij": 0.0852},
    {"Comp_1": "isobutane", "Comp_2": "nitrogen", "k_ij": 0.1033},
    {"Comp_1": "n-butane", "Comp_2": "nitrogen", "k_ij": 0.0800},
    {"Comp_1": "nitrogen", "Comp_2": "carbon dioxide", "k_ij": -0.0170},
    {"Comp_1": "methane", "Comp_2": "hexane", "k_ij": 0.0422},
    {"Comp_1": "methane", "Comp_2": "heptane", "k_ij": 0.0352},
    {"Comp_1": "methane", "Comp_2": "octane", "k_ij": 0.0496},
]


def build_kij_matrix(ids_list, bip_df):
    n = len(ids_list)
    kij = [[0.0] * n for _ in range(n)]
    idx_map = {name: idx for idx, name in enumerate(ids_list)}
    for _, row in bip_df.iterrows():
        c1 = str(row.get("Comp_1", "")).strip().lower()
        c2 = str(row.get("Comp_2", "")).strip().lower()
        val = pd.to_numeric(row.get("k_ij", 0.0), errors="coerce")
        if c1 in idx_map and c2 in idx_map and pd.notnull(val):
            i, j = idx_map[c1], idx_map[c2]
            kij[i][j] = float(val)
            kij[j][i] = float(val)
    return kij


@st.cache_resource
def get_thermo_models(kij_tuple):
    """Cache Peng-Robinson EOS objects across reruns for instant execution."""
    kijs = [list(r) for r in kij_tuple]
    const, props = ChemicalConstantsPackage.from_IDs(THERMO_IDS)
    kw = dict(Pcs=const.Pcs, Tcs=const.Tcs, omegas=const.omegas, kijs=kijs)
    eos_gas = CEOSGas(PRMIX, eos_kwargs=kw, HeatCapacityGases=props.HeatCapacityGases)
    eos_liq = CEOSLiquid(PRMIX, eos_kwargs=kw, HeatCapacityGases=props.HeatCapacityGases)
    flasher = FlashVL(const, props, liquid=eos_liq, gas=eos_gas)
    return eos_gas, eos_liq, flasher


def degF_to_K(t_f):
    return (t_f - 32.0) * 5.0 / 9.0 + 273.15


def K_to_degF(t_k):
    return (t_k - 273.15) * 9.0 / 5.0 + 32.0


def psig_to_Pa(p, p_atm):
    return (p + p_atm) * 6894.757


def expand_feed_12(feed_mmscfd, mol_pct_10, c6_split):
    z10 = mol_pct_10 / mol_pct_10.sum()
    z12 = np.zeros(12, dtype=float)
    z12[0:7] = z10[0:7]
    c6p = z10[7]
    z12[7] = c6p * c6_split[0]
    z12[8] = c6p * c6_split[1]
    z12[9] = c6p * c6_split[2]
    z12[10] = z10[8]
    z12[11] = z10[9]
    return feed_mmscfd * z12


def solve_thomas(a, b, c, d):
    n = len(d)
    ac, bc, cc, dc = a.copy(), b.copy(), c.copy(), d.copy()
    for i in range(1, n):
        w = ac[i] / bc[i - 1]
        bc[i] -= w * cc[i - 1]
        dc[i] -= w * dc[i - 1]
    x = np.zeros_like(dc)
    x[-1] = dc[-1] / bc[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (dc[i] - cc[i] * x[i + 1]) / bc[i]
    return x


def simulate_column(F_total, P_top, P_bot, T_top_spec, T_bot_spec, boilup_ratio, top_cond_frac, cfg, models):
    eos_gas, eos_liq, flasher = models
    N = cfg["n_stages"]
    n_comp = len(F_total)
    P_stages = np.linspace(P_top, P_bot, N)

    f_stage = np.zeros((N, n_comp), dtype=float)
    f_idx = int(np.clip(cfg["feed_stage"] - 1, 0, N - 1))
    reflux_flow = cfg["top_reflux_split"] * F_total
    main_flow = (1.0 - cfg["top_reflux_split"]) * F_total
    f_stage[0] += reflux_flow
    f_stage[f_idx] += main_flow

    T = np.linspace(T_top_spec, T_bot_spec, N)
    F_sum = F_total.sum()
    B_est = 0.15 * F_sum
    V_boil = boilup_ratio * B_est
    L = np.full(N, max(reflux_flow.sum() + 0.15 * F_sum, 0.20 * F_sum))
    V = np.full(N, max(F_sum - B_est + V_boil, 0.50 * F_sum))
    L[-1] = B_est
    V[-1] = V_boil

    z_feed = F_total / F_sum
    x = np.tile(z_feed, (N, 1))
    y = np.tile(z_feed, (N, 1))
    eff = cfg["stage_eff"]

    for _ in range(cfg["max_mesh_iter"]):
        T_old = T.copy()
        K = np.zeros((N, n_comp), dtype=float)
        for j in range(N):
            xs = np.maximum(x[j], 1e-15)
            xs /= xs.sum()
            ys = np.maximum(y[j], 1e-15)
            ys /= ys.sum()
            phi_l = np.array(eos_liq.to(T=T[j], P=P_stages[j], zs=xs.tolist()).phis(), dtype=float)
            phi_v = np.array(eos_gas.to(T=T[j], P=P_stages[j], zs=ys.tolist()).phis(), dtype=float)
            K_eq = np.clip(phi_l / np.maximum(phi_v, 1e-15), 1e-8, 1e6)
            K[j] = np.maximum(1.0 + eff * (K_eq - 1.0), 1e-8) if eff < 0.999 else K_eq

        l_mat = np.zeros((N, n_comp), dtype=float)
        for i in range(n_comp):
            a = np.zeros(N)
            b = np.zeros(N)
            c = np.zeros(N)
            d = -f_stage[:, i]
            for j in range(N):
                if j > 0:
                    a[j] = L[j - 1]
                b[j] = -(L[j] + V[j] * K[j, i])
                if j < N - 1:
                    c[j] = V[j + 1] * K[j + 1, i]
            l_mat[:, i] = np.maximum(solve_thomas(a, b, c, d), 1e-14)

        L = l_mat.sum(axis=1)
        x = l_mat / L[:, None]
        v_mat = l_mat * K
        V = np.maximum(v_mat.sum(axis=1), 1e-10)
        y = v_mat / V[:, None]

        B_curr = L[-1]
        V[-1] = boilup_ratio * B_curr
        for j in range(N - 2, -1, -1):
            feed_below = f_stage[j + 1:].sum()
            L[j] = max(V[j + 1] + B_curr - feed_below, 1e-6)
            if j > 0:
                feed_from_j = f_stage[j:].sum()
                V[j] = max(L[j - 1] + feed_from_j - B_curr, 1e-6)

        V_top_net = max(F_sum - B_curr, 1e-6)
        V[0] = V_top_net + top_cond_frac * V[0]

        for j in range(N):
            try:
                T[j] = flasher.flash(zs=x[j].tolist(), P=P_stages[j], VF=0).T
            except Exception:
                pass

        if np.max(np.abs(T - T_old)) < 0.02:
            break

    ngl_12 = l_mat[-1]
    res_12 = np.maximum(F_total - ngl_12, 1e-14)
    return T[-1], T[0], ngl_12, res_12, T


def solve_single_point(feed_val, mol_pct_10, t_bot_f, p_bot_g, t_top_f, p_top_g, cfg, models):
    F_12 = expand_feed_12(feed_val, mol_pct_10, cfg["c6_split"])
    T_bot_spec = degF_to_K(t_bot_f)
    T_top_spec = degF_to_K(t_top_f)
    P_bot = psig_to_Pa(p_bot_g, cfg["p_atm"])
    P_top = psig_to_Pa(p_top_g, cfg["p_atm"])

    def resid(params):
        Tb_c, Tt_c, _, _, _ = simulate_column(
            F_12, P_top, P_bot, T_top_spec, T_bot_spec, params[0], params[1], cfg, models
        )
        return [Tb_c - T_bot_spec, Tt_c - T_top_spec]

    best_sol = None
    tol_k = cfg["err_tol_f"] * 5.0 / 9.0
    for x0 in [(1.2, 0.15), (0.6, 0.25), (2.2, 0.08)]:
        try:
            sol = least_squares(resid, x0, bounds=([0.05, 0.0], [8.00, 0.85]), ftol=1e-5, xtol=1e-5, gtol=1e-5, max_nfev=25)
        except Exception:
            continue
        if best_sol is None or np.max(np.abs(sol.fun)) < np.max(np.abs(best_sol.fun)):
            best_sol = sol
        if np.max(np.abs(best_sol.fun)) <= tol_k:
            break

    if best_sol is None:
        return None

    Tb_c, Tt_c, ngl_12, res_12, T_prof = simulate_column(
        F_12, P_top, P_bot, T_top_spec, T_bot_spec, best_sol.x[0], best_sol.x[1], cfg, models
    )

    def collapse_10(arr12):
        arr10 = np.zeros(10, dtype=float)
        arr10[0:7] = arr12[0:7]
        arr10[7] = arr12[7] + arr12[8] + arr12[9]
        arr10[8] = arr12[10]
        arr10[9] = arr12[11]
        return arr10

    F_10 = collapse_10(F_12)
    ngl_10 = collapse_10(ngl_12)
    res_10 = collapse_10(res_12)
    err_bot_F = K_to_degF(Tb_c) - t_bot_f
    err_top_F = K_to_degF(Tt_c) - t_top_f

    return {
        "C1_rec_pct": 100.0 * ngl_10[0] / F_10[0],
        "C2_rec_pct": 100.0 * ngl_10[1] / F_10[1],
        "C3_rec_pct": 100.0 * ngl_10[2] / F_10[2],
        "CO2_rec_pct": 100.0 * ngl_10[9] / max(F_10[9], 1e-12),
        "NGL_C1_C2_ratio": ngl_10[0] / max(ngl_10[1], 1e-12),
        "Boilup_Ratio_V_B": best_sol.x[0],
        "Top_Cond_Frac": best_sol.x[1],
        "NGL_MMSCFD": ngl_10.sum(),
        "Residue_MMSCFD": res_10.sum(),
        "NGL_Yield_pct": 100.0 * ngl_10.sum() / F_10.sum(),
        "err_bot_F": err_bot_F,
        "err_top_F": err_top_F,
        "status": "OK" if max(abs(err_bot_F), abs(err_top_F)) <= cfg["err_tol_f"] else "HIGH_T_RESIDUAL",
        "ngl_10": ngl_10,
        "res_10": res_10,
        "T_profile_F": [K_to_degF(tk) for tk in T_prof],
    }


def generate_template_bytes():
    sample_row = {
        "Timestamp": "2026-01-01 00:00:00",
        "feed_MMSCFD": 185.0,
        "C1": 79.40, "C2": 13.30, "C3": 4.30,
        "iC4": 0.62, "nC4": 1.15, "iC5": 0.25, "nC5": 0.24, "C6+": 0.15,
        "N2": 0.40, "CO2": 0.19,
        "T_bot_F": 67.0, "P_bot_psig": 259.0,
        "T_top_F": -106.5, "P_top_psig": 254.0,
    }
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame([sample_row]).to_excel(writer, index=False, sheet_name="clean_data")
    buf.seek(0)
    return buf


# =========================================================================
# STREAMLIT UI LAYOUT
# =========================================================================
st.title("❄️ Cryogenic Demethanizer Rigorous Column Simulator")
st.markdown(
    "Stage-by-stage **Peng-Robinson MESH Distillation Solver** with customizable tray count, "
    "feed stage, Murphree efficiency, $C_{6+}$ heavy-end split, and Binary Interaction Parameters ($k_{ij}$)."
)

# --- SIDEBAR: COLUMN GEOMETRY & THERMODYNAMICS ---
with st.sidebar:
    st.header("🗼 Column Geometry")
    c_s1, c_s2 = st.columns(2)
    with c_s1:
        n_stages = st.number_input("Total Stages", min_value=4, max_value=50, value=16, step=1)
    with c_s2:
        feed_stage = st.number_input("Feed Stage", min_value=1, max_value=int(n_stages), value=min(4, int(n_stages)), step=1)

    top_reflux_split = st.slider("Top Cold Reflux Split (GSP)", min_value=0.0, max_value=0.50, value=0.22, step=0.01)
    stage_eff = st.slider("Stage Efficiency Factor", min_value=0.40, max_value=1.00, value=0.85, step=0.01)

    st.divider()
    st.header("🧪 C6+ Heavy-End Split")
    c6_frac = st.number_input("n-Hexane (C6) Fraction", min_value=0.0, max_value=1.0, value=0.60, step=0.05)
    c7_frac = st.number_input("n-Heptane (C7) Fraction", min_value=0.0, max_value=1.0, value=0.30, step=0.05)
    c8_frac = st.number_input("n-Octane (C8) Fraction", min_value=0.0, max_value=1.0, value=0.10, step=0.05)
    c6_sum = c6_frac + c7_frac + c8_frac
    if abs(c6_sum - 1.0) > 1e-3:
        st.warning(f"C6+ fractions sum to {c6_sum:.2f} (will be normalized to 1.0).")
    c6_split = (c6_frac / max(c6_sum, 1e-9), c7_frac / max(c6_sum, 1e-9), c8_frac / max(c6_sum, 1e-9))

    st.divider()
    st.header("⚙️ Solver & Pressure Basis")
    p_atm = st.number_input("Atmospheric Pressure (psi)", value=14.696, step=0.1, help="Set to 0.0 if input pressures are already psia.")
    err_tol_f = st.number_input("Temp Match Tolerance (°F)", min_value=0.05, max_value=2.0, value=0.25, step=0.05)
    max_mesh_iter = st.number_input("Max MESH Iterations", min_value=10, max_value=100, value=35, step=5)

    with st.expander("🔗 Binary Interaction Parameters (k_ij)"):
        st.caption("Edit Peng-Robinson k_ij values below:")
        bip_df = st.data_editor(
            pd.DataFrame(DEFAULT_BIPS),
            num_rows="dynamic",
            use_container_width=True,
            key="bip_editor",
        )

kij_matrix = build_kij_matrix(THERMO_IDS, bip_df)
kij_tuple = tuple(tuple(r) for r in kij_matrix)
models = get_thermo_models(kij_tuple)

sim_cfg = {
    "n_stages": int(n_stages),
    "feed_stage": int(feed_stage),
    "top_reflux_split": float(top_reflux_split),
    "stage_eff": float(stage_eff),
    "c6_split": c6_split,
    "p_atm": float(p_atm),
    "err_tol_f": float(err_tol_f),
    "max_mesh_iter": int(max_mesh_iter),
}

# =========================================================================
# MAIN TABS: BATCH FILE RUNNER vs SINGLE-POINT SIMULATOR
# =========================================================================
tab_batch, tab_single = st.tabs(["📂 Batch Excel / CSV Simulation", "🎛️ Single-Point Interactive Simulator"])

# -------------------------------------------------------------------------
# TAB 1: BATCH FILE SIMULATION
# -------------------------------------------------------------------------
with tab_batch:
    col_up, col_tpl = st.columns([3, 1])
    with col_up:
        uploaded_file = st.file_uploader("Upload Plant Operating Data (.xlsx or .csv)", type=["xlsx", "xls", "csv"])
    with col_tpl:
        st.markdown("<div style='padding-top: 28px;'></div>", unsafe_allow_html=True)
        st.download_button(
            label="📥 Download Input Template (.xlsx)",
            data=generate_template_bytes(),
            file_name="Cryo_Demethanizer_Input_Template.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

    if uploaded_file is not None:
        ext = os.path.splitext(uploaded_file.name)[1].lower()
        if ext in (".xlsx", ".xls"):
            xls = pd.ExcelFile(uploaded_file)
            sheet_name = st.selectbox("Select Excel Sheet", options=xls.sheet_names, index=0)
            df_in = pd.read_excel(uploaded_file, sheet_name=sheet_name)
        else:
            df_in = pd.read_csv(uploaded_file)

        df_in.columns = [str(c).strip() for c in df_in.columns]
        st.caption(f"Loaded **{len(df_in):,} rows** and **{len(df_in.columns)} columns**.")

        # Column mapping expander (auto-detects standard column names)
        cols = list(df_in.columns)
        def_idx = lambda name: cols.index(name) if name in cols else 0

        with st.expander("🧭 Column Header Mapping (Auto-Detected)", expanded=False):
            m1, m2, m3, m4, m5 = st.columns(5)
            col_feed = m1.selectbox("Feed Flow", cols, index=def_idx("feed_MMSCFD"))
            col_tbot = m2.selectbox("Bottom Temp (°F)", cols, index=def_idx("T_bot_F"))
            col_pbot = m3.selectbox("Bottom Press (psig)", cols, index=def_idx("P_bot_psig"))
            col_ttop = m4.selectbox("Top Temp (°F)", cols, index=def_idx("T_top_F"))
            col_ptop = m5.selectbox("Top Press (psig)", cols, index=def_idx("P_top_psig"))

        missing_comps = [c for c in INPUT_NAMES if c not in cols]
        if missing_comps:
            st.error(f"Missing required gas composition columns: {missing_comps}")
        else:
            max_rows_to_run = st.number_input(
                "Number of Rows to Simulate (set smaller for a fast test run, or full length)",
                min_value=1,
                max_value=len(df_in),
                value=min(len(df_in), 200),
                step=50,
            )

            if st.button("▶ Run Tray-by-Tray Column Simulation", type="primary", use_container_width=True):
                df_sub = df_in.iloc[: int(max_rows_to_run)].copy()
                ts_col = next((c for c in df_sub.columns if c.lower() == "timestamp"), None)

                progress_bar = st.progress(0.0, text="Initializing Peng-Robinson MESH solver...")
                t_start = time.perf_counter()
                results_list = []

                for i, row in df_sub.iterrows():
                    out = {}
                    if ts_col is not None:
                        out[ts_col] = row[ts_col]
                    out["row"] = i

                    vals = pd.to_numeric(row[[col_feed] + INPUT_NAMES + [col_tbot, col_pbot, col_ttop, col_ptop]], errors="coerce")
                    if vals.isna().any() or vals[col_feed] <= 0 or vals[INPUT_NAMES].sum() <= 0:
                        out["status"] = "SKIPPED: missing/invalid input"
                        results_list.append(out)
                    else:
                        res = solve_single_point(
                            float(vals[col_feed]),
                            vals[INPUT_NAMES].to_numpy(dtype=float),
                            float(vals[col_tbot]),
                            float(vals[col_pbot]),
                            float(vals[col_ttop]),
                            float(vals[col_ptop]),
                            sim_cfg,
                            models,
                        )
                        if res is None:
                            out["status"] = "FAILED: solver error"
                        else:
                            out[col_feed] = float(vals[col_feed])
                            for k in [
                                "C1_rec_pct", "C2_rec_pct", "C3_rec_pct", "CO2_rec_pct",
                                "NGL_C1_C2_ratio", "Boilup_Ratio_V_B", "Top_Cond_Frac",
                                "NGL_MMSCFD", "Residue_MMSCFD", "NGL_Yield_pct",
                                "err_bot_F", "err_top_F", "status",
                            ]:
                                out[k] = res[k]
                            for idx_c, cname in enumerate(INPUT_NAMES):
                                out[f"NGL_{cname}"] = res["ngl_10"][idx_c]
                                out[f"RES_{cname}"] = res["res_10"][idx_c]
                        results_list.append(out)

                    done = len(results_list)
                    if done % max(1, len(df_sub) // 50) == 0 or done == len(df_sub):
                        elapsed = time.perf_counter() - t_start
                        pct = done / len(df_sub)
                        progress_bar.progress(pct, text=f"Simulated {done} / {len(df_sub)} rows ({pct*100:.1f}%) — {elapsed:.1f}s elapsed")

                res_df = pd.DataFrame(results_list)
                st.session_state["batch_res_df"] = res_df
                st.success(f"Completed {len(res_df)} rows in {time.perf_counter() - t_start:.1f}s!")

    if "batch_res_df" in st.session_state:
        res_df = st.session_state["batch_res_df"]
        ok_df = res_df[res_df["status"] == "OK"]

        st.divider()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Converged Rows (OK)", f"{len(ok_df)} / {len(res_df)}")
        k2.metric("Mean C2 Recovery", f"{ok_df['C2_rec_pct'].mean():.2f}%" if not ok_df.empty else "N/A")
        k3.metric("Mean C3 Recovery", f"{ok_df['C3_rec_pct'].mean():.2f}%" if not ok_df.empty else "N/A")
        k4.metric("Mean NGL C1/C2 Ratio", f"{ok_df['NGL_C1_C2_ratio'].mean():.4f}" if not ok_df.empty else "N/A")

        out_buf = io.BytesIO()
        with pd.ExcelWriter(out_buf, engine="openpyxl") as writer:
            res_df.to_excel(writer, index=False, sheet_name="Simulation_Results")
        out_buf.seek(0)

        st.download_button(
            label="⬇️ Download Full Simulation Results (.xlsx)",
            data=out_buf,
            file_name="Cryo_Demethanizer_Simulation_Results.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
        )

        t_tbl, t_plt = st.tabs(["📊 Results Table", "📈 Recovery Trend Plot"])
        with t_tbl:
            st.dataframe(res_df, use_container_width=True, height=420)
        with t_plt:
            if not ok_df.empty:
                fig, ax = plt.subplots(figsize=(10, 4.2))
                ax.plot(ok_df.index, ok_df["C2_rec_pct"], label="C2 Recovery (%)", color="#0f766e", linewidth=1.8)
                ax.plot(ok_df.index, ok_df["C3_rec_pct"], label="C3 Recovery (%)", color="#1d4ed8", linewidth=1.8)
                ax.set_xlabel("Row Index")
                ax.set_ylabel("Recovery (%)")
                ax.set_title("Simulated Ethane (C2) & Propane (C3) Recoveries")
                ax.grid(True, alpha=0.3)
                ax.legend()
                st.pyplot(fig)

# -------------------------------------------------------------------------
# TAB 2: SINGLE-POINT INTERACTIVE SIMULATOR
# -------------------------------------------------------------------------
with tab_single:
    st.subheader("Interactive Column Operating Point Tester")
    s1, s2, s3, s4, s5 = st.columns(5)
    sp_feed = s1.number_input("Feed Flow (MMSCFD)", value=185.0, step=5.0)
    sp_ttop = s2.number_input("Top Temp (°F)", value=-106.5, step=0.5)
    sp_tbot = s3.number_input("Bottom Temp (°F)", value=67.0, step=0.5)
    sp_ptop = s4.number_input("Top Pressure (psig)", value=254.0, step=1.0)
    sp_pbot = s5.number_input("Bottom Pressure (psig)", value=259.0, step=1.0)

    st.markdown("**Inlet Gas Composition (mol%)**")
    comp_cols = st.columns(10)
    default_comps = [79.40, 13.30, 4.30, 0.62, 1.15, 0.25, 0.24, 0.15, 0.40, 0.19]
    sp_comps = []
    for idx_c, cname in enumerate(INPUT_NAMES):
        val = comp_cols[idx_c].number_input(cname, value=default_comps[idx_c], format="%.3f", key=f"sp_{cname}")
        sp_comps.append(val)

    if st.button("🚀 Simulate Single Operating Point", type="primary"):
        with st.spinner("Solving stage-by-stage MESH balances..."):
            sp_res = solve_single_point(
                sp_feed, np.array(sp_comps, dtype=float), sp_tbot, sp_pbot, sp_ttop, sp_ptop, sim_cfg, models
            )

        if sp_res is None:
            st.error("Solver did not converge at these operating specs. Try adjusting temperatures or stage count.")
        else:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("C2 Recovery", f"{sp_res['C2_rec_pct']:.2f}%")
            m2.metric("C3 Recovery", f"{sp_res['C3_rec_pct']:.2f}%")
            m3.metric("NGL C1/C2 Ratio", f"{sp_res['NGL_C1_C2_ratio']:.4f}")
            m4.metric("NGL Flow", f"{sp_res['NGL_MMSCFD']:.2f} MMSCFD")
            m5.metric("Residue Flow", f"{sp_res['Residue_MMSCFD']:.2f} MMSCFD")

            c_left, c_right = st.columns(2)
            with c_left:
                fig_t, ax_t = plt.subplots(figsize=(6, 4))
                stages = np.arange(1, len(sp_res["T_profile_F"]) + 1)
                ax_t.plot(sp_res["T_profile_F"], stages, marker="o", color="#0f766e", linewidth=2)
                ax_t.invert_yaxis()
                ax_t.set_xlabel("Stage Temperature (°F)")
                ax_t.set_ylabel("Tray / Stage Number (1 = Top)")
                ax_t.set_title("Column Temperature Profile")
                ax_t.grid(True, alpha=0.3)
                st.pyplot(fig_t)

            with c_right:
                stream_df = pd.DataFrame({
                    "Component": INPUT_NAMES,
                    "NGL_Flow_MMSCFD": np.round(sp_res["ngl_10"], 4),
                    "NGL_mol%": np.round(100.0 * sp_res["ngl_10"] / sp_res["NGL_MMSCFD"], 3),
                    "Residue_Flow_MMSCFD": np.round(sp_res["res_10"], 4),
                    "Residue_mol%": np.round(100.0 * sp_res["res_10"] / sp_res["Residue_MMSCFD"], 3),
                })
                st.dataframe(stream_df, use_container_width=True, height=340)
