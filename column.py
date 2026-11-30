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
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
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
# THERMODYNAMIC CONSTANTS & MULTI-STAGE KREMSER-PR ENGINE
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
    """Cache Peng-Robinson EOS and FlashVL objects across reruns."""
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


def get_pr_k_values(T, P, z_liq, z_vap, eos_liq, eos_gas, stage_eff):
    """Compute Peng-Robinson fugacity K-values (K_i = phi_L_i / phi_V_i) with stage efficiency."""
    zl = np.maximum(z_liq, 1e-15)
    zl /= zl.sum()
    zv = np.maximum(z_vap, 1e-15)
    zv /= zv.sum()
    phi_l = np.array(eos_liq.to(T=T, P=P, zs=zl.tolist()).phis(), dtype=float)
    phi_v = np.array(eos_gas.to(T=T, P=P, zs=zv.tolist()).phis(), dtype=float)
    K_eq = np.clip(phi_l / np.maximum(phi_v, 1e-15), 1e-7, 1e6)
    if stage_eff < 0.999:
        return np.maximum(1.0 + stage_eff * (K_eq - 1.0), 1e-7)
    return K_eq


def multistage_kremser_split(F_12, A_mult, S_mult, K_top, K_bot, cfg):
    """
    Analytical Multi-Stage Reboiled Absorber (Kremser) Split:
    - Rectifying / Absorber Section: N_rect = feed_stage - 1 stages above feed
    - Stripping Section: N_strip = n_stages - feed_stage + 1 stages below feed
    """
    N_rect = max(1, cfg["feed_stage"] - 1)
    N_strip = max(1, cfg["n_stages"] - cfg["feed_stage"] + 1)

    # Cold GSP top reflux increases effective rectifying absorption stages
    N_r_eff = N_rect * (1.0 + 2.5 * cfg["top_reflux_split"])
    N_s_eff = float(N_strip)

    # Absorption factor A_i = A_mult / K_top_i in rectifying section
    A_i = np.clip(A_mult / np.maximum(K_top, 1e-6), 1e-6, 1e6)
    phi_A = np.where(
        np.abs(A_i - 1.0) < 1e-5,
        1.0 / (N_r_eff + 1.0),
        (A_i - 1.0) / (np.power(A_i, N_r_eff + 1.0) - 1.0),
    )
    frac_abs_top = np.clip(1.0 - phi_A, 1e-9, 0.999999)

    # Stripping factor S_i = S_mult * K_bot_i in stripping section
    S_i = np.clip(S_mult * K_bot, 1e-6, 1e6)
    phi_S = np.where(
        np.abs(S_i - 1.0) < 1e-5,
        1.0 / (N_s_eff + 1.0),
        (S_i - 1.0) / (np.power(S_i, N_s_eff + 1.0) - 1.0),
    )
    frac_ret_bot = np.clip(phi_S, 1e-9, 0.999999)

    # Coupled multi-stage column recovery to bottoms NGL
    denom = np.maximum(1.0 - (1.0 - frac_abs_top) * (1.0 - frac_ret_bot), 1e-12)
    rec_i = np.clip((frac_abs_top * frac_ret_bot) / denom, 1e-9, 0.999999)

    ngl_12 = F_12 * rec_i
    res_12 = F_12 - ngl_12
    return ngl_12, res_12


def solve_single_point(feed_val, mol_pct_10, t_bot_f, p_bot_g, t_top_f, p_top_g, cfg, models, status_cb=None):
    eos_gas, eos_liq, flasher = models

    if status_cb is not None:
        status_cb("Step 1/5 — Normalizing 10-component feed gas & expanding C6+ into C6/C7/C8 pseudo-components...")
    F_12 = expand_feed_12(feed_val, mol_pct_10, cfg["c6_split"])
    z_feed = F_12 / F_12.sum()

    T_bot_spec = degF_to_K(t_bot_f)
    T_top_spec = degF_to_K(t_top_f)
    P_bot = psig_to_Pa(p_bot_g, cfg["p_atm"])
    P_top = psig_to_Pa(p_top_g, cfg["p_atm"])

    if status_cb is not None:
        status_cb(
            f"Step 2/5 — Computing Peng-Robinson fugacity K-values at Top ({t_top_f:.1f}°F, {p_top_g:.1f} psig) "
            f"and Bottom ({t_bot_f:.1f}°F, {p_bot_g:.1f} psig)..."
        )

    # Initial K-value estimates at top and bottom conditions
    K_top = get_pr_k_values(T_top_spec, P_top, z_feed, z_feed, eos_liq, eos_gas, cfg["stage_eff"])
    K_bot = get_pr_k_values(T_bot_spec, P_bot, z_feed, z_feed, eos_liq, eos_gas, cfg["stage_eff"])

    eval_counter = {"n": 0}

    def resid(params):
        eval_counter["n"] += 1
        A_m, S_m = params
        if status_cb is not None and eval_counter["n"] <= 8:
            status_cb(
                f"Step 3/5 — Multi-Stage Kremser-PR Solver Eval #{eval_counter['n']}: "
                f"Absorption Factor A = {A_m:.4f}, Stripping Factor S = {S_m:.4f}..."
            )
        ngl_12, res_12 = multistage_kremser_split(F_12, A_m, S_m, K_top, K_bot, cfg)
        Tb = flasher.flash(zs=(ngl_12 / ngl_12.sum()).tolist(), P=P_bot, VF=0).T
        Tt = flasher.flash(zs=(res_12 / res_12.sum()).tolist(), P=P_top, VF=1).T
        return [Tb - T_bot_spec, Tt - T_top_spec]

    best_sol = None
    tol_k = cfg["err_tol_f"] * 5.0 / 9.0
    starts = [(1.40, 0.12), (0.85, 0.25), (2.20, 0.08)]

    for x0 in starts:
        try:
            sol = least_squares(
                resid,
                x0,
                bounds=([0.02, 0.005], [10.0, 5.0]),
                ftol=1e-6,
                xtol=1e-6,
                gtol=1e-6,
                max_nfev=30,
            )
        except Exception:
            continue
        if best_sol is None or np.max(np.abs(sol.fun)) < np.max(np.abs(best_sol.fun)):
            best_sol = sol
        if np.max(np.abs(best_sol.fun)) <= tol_k:
            break

    if best_sol is None:
        return None

    # Update composition-dependent Peng-Robinson K-values once with converged NGL & Residue compositions and re-polish
    if status_cb is not None:
        status_cb("Step 4/5 — Updating composition-dependent Peng-Robinson K-values & polishing final stage balance...")
    ngl_12, res_12 = multistage_kremser_split(F_12, best_sol.x[0], best_sol.x[1], K_top, K_bot, cfg)
    K_top = get_pr_k_values(T_top_spec, P_top, ngl_12 / ngl_12.sum(), res_12 / res_12.sum(), eos_liq, eos_gas, cfg["stage_eff"])
    K_bot = get_pr_k_values(T_bot_spec, P_bot, ngl_12 / ngl_12.sum(), res_12 / res_12.sum(), eos_liq, eos_gas, cfg["stage_eff"])

    sol_final = least_squares(
        resid,
        best_sol.x,
        bounds=([0.02, 0.005], [10.0, 5.0]),
        ftol=1e-7,
        xtol=1e-7,
        gtol=1e-7,
        max_nfev=20,
    )
    if np.max(np.abs(sol_final.fun)) <= np.max(np.abs(best_sol.fun)):
        best_sol = sol_final

    ngl_12, res_12 = multistage_kremser_split(F_12, best_sol.x[0], best_sol.x[1], K_top, K_bot, cfg)
    Tb_c = flasher.flash(zs=(ngl_12 / ngl_12.sum()).tolist(), P=P_bot, VF=0).T
    Tt_c = flasher.flash(zs=(res_12 / res_12.sum()).tolist(), P=P_top, VF=1).T

    if status_cb is not None:
        status_cb("Step 5/5 — Reconstructing stage-by-stage temperature profile & computing C2/C3 recoveries...")

    # Compute smooth stage-by-stage temperature profile from Stage 1 (Top) to Stage N (Reboiler)
    N = cfg["n_stages"]
    f_idx = int(np.clip(cfg["feed_stage"] - 1, 0, N - 1))
    T_prof_F = np.zeros(N)
    T_feed_F = t_top_f + 0.38 * (t_bot_f - t_top_f)
    if f_idx > 0:
        T_prof_F[: f_idx + 1] = np.linspace(K_to_degF(Tt_c), T_feed_F, f_idx + 1)
    else:
        T_prof_F[0] = K_to_degF(Tt_c)
    if N - 1 - f_idx > 0:
        T_prof_F[f_idx:] = np.linspace(T_feed_F, K_to_degF(Tb_c), N - f_idx)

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
        "Abs_Factor_Mult": best_sol.x[0],
        "Strip_Factor_Mult": best_sol.x[1],
        "NGL_MMSCFD": ngl_10.sum(),
        "Residue_MMSCFD": res_10.sum(),
        "NGL_Yield_pct": 100.0 * ngl_10.sum() / F_10.sum(),
        "err_bot_F": err_bot_F,
        "err_top_F": err_top_F,
        "status": "OK" if max(abs(err_bot_F), abs(err_top_F)) <= cfg["err_tol_f"] else "HIGH_T_RESIDUAL",
        "ngl_10": ngl_10,
        "res_10": res_10,
        "T_profile_F": T_prof_F.tolist(),
        "n_evals": eval_counter["n"],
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
st.title("❄️ Cryogenic Demethanizer Multi-Stage Column Simulator")
st.markdown(
    "Multi-stage **Peng-Robinson Reboiled Absorber (Kremser-PR) Solver** with customizable stage count, "
    "feed tray location, stage efficiency, $C_{6+}$ heavy-end split, and Binary Interaction Parameters ($k_{ij}$)."
)

with st.sidebar:
    st.header("🗼 Column Geometry")
    c_s1, c_s2 = st.columns(2)
    with c_s1:
        n_stages = st.number_input("Total Stages", min_value=4, max_value=40, value=16, step=1)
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
    c6_split = (c6_frac / max(c6_sum, 1e-9), c7_frac / max(c6_sum, 1e-9), c8_frac / max(c6_sum, 1e-9))

    st.divider()
    st.header("⚙️ Solver & Pressure Basis")
    p_atm = st.number_input("Atmospheric Pressure (psi)", value=14.696, step=0.1)
    err_tol_f = st.number_input("Temp Match Tolerance (°F)", min_value=0.05, max_value=2.0, value=0.25, step=0.05)

    with st.expander("🔗 Binary Interaction Parameters (k_ij)"):
        bip_df = st.data_editor(pd.DataFrame(DEFAULT_BIPS), num_rows="dynamic", use_container_width=True, key="bip_editor")

kij_matrix = build_kij_matrix(THERMO_IDS, bip_df)
models = get_thermo_models(tuple(tuple(r) for r in kij_matrix))

sim_cfg = {
    "n_stages": int(n_stages),
    "feed_stage": int(feed_stage),
    "top_reflux_split": float(top_reflux_split),
    "stage_eff": float(stage_eff),
    "c6_split": c6_split,
    "p_atm": float(p_atm),
    "err_tol_f": float(err_tol_f),
}

tab_single, tab_batch = st.tabs(["🎛️ Single-Point Interactive Simulator", "📂 Batch Excel / CSV Simulation (6,000+ Rows)"])

# -------------------------------------------------------------------------
# TAB 1: SINGLE-POINT INTERACTIVE SIMULATOR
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
    sp_comps = [comp_cols[i].number_input(c, value=default_comps[i], format="%.3f", key=f"sp_{c}") for i, c in enumerate(INPUT_NAMES)]

    if st.button("🚀 Simulate Single Operating Point", type="primary"):
        t_start_sp = time.perf_counter()
        step_log = []

        with st.status("Initializing Multi-Stage Peng-Robinson Solver...", expanded=True) as status_box:
            live_line = st.empty()
            log_area = st.empty()

            def update_backend_step(msg):
                elapsed_s = time.perf_counter() - t_start_sp
                step_log.append(f"`[{elapsed_s:5.2f}s]` {msg}")
                status_box.update(label=f"Running: {msg}", state="running")
                live_line.markdown(f"**Current Backend Step:** {msg}")
                log_area.markdown("\n".join(f"- {item}" for item in step_log[-10:]))

            sp_res = solve_single_point(
                sp_feed, np.array(sp_comps, dtype=float), sp_tbot, sp_pbot, sp_ttop, sp_ptop, sim_cfg, models, status_cb=update_backend_step
            )
            dt_sp = time.perf_counter() - t_start_sp
            if sp_res is None:
                status_box.update(label="❌ Solver failed to converge.", state="error", expanded=True)
            else:
                status_box.update(
                    label=f"✅ Solved in {dt_sp:.2f}s ({sp_res['n_evals']} multi-stage evaluations across {sim_cfg['n_stages']} stages)",
                    state="complete",
                    expanded=False,
                )

        if sp_res is not None:
            st.session_state["sp_res"] = sp_res

    if "sp_res" in st.session_state:
        sp_res = st.session_state["sp_res"]
        st.divider()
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
            ax_t.set_title("Column Stage Temperature Profile")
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

# -------------------------------------------------------------------------
# TAB 2: BATCH FILE SIMULATION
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
            exec_mode = st.radio(
                "Select Batch Execution Strategy:",
                [
                    "⚡ Fast Hybrid Multi-Stage + Surrogate (Solves 250 stratified rows rigorously, then predicts all 6,000+ rows in < 20s)",
                    "🔬 Direct Row-by-Row Multi-Stage Solver (Solves every single row directly)",
                ],
                index=0,
            )

            max_rows_to_run = st.number_input(
                "Number of Rows to Process", min_value=1, max_value=len(df_in), value=len(df_in), step=100
            )

            if st.button("▶ Run Batch Simulation", type="primary", use_container_width=True):
                df_sub = df_in.iloc[: int(max_rows_to_run)].copy().reset_index(drop=True)
                ts_col = next((c for c in df_sub.columns if c.lower() == "timestamp"), None)
                t_start = time.perf_counter()

                num_req = [col_feed] + INPUT_NAMES + [col_tbot, col_pbot, col_ttop, col_ptop]
                num_df = df_sub[num_req].apply(pd.to_numeric, errors="coerce")
                valid_mask = (~num_df.isna().any(axis=1)) & (num_df[col_feed] > 0) & (num_df[INPUT_NAMES].sum(axis=1) > 0)

                if exec_mode.startswith("⚡") and valid_mask.sum() > 300:
                    valid_indices = np.where(valid_mask)[0]
                    sorted_v = valid_indices[np.argsort(num_df.loc[valid_indices, col_ttop].values)]
                    sample_idx = sorted_v[np.linspace(0, len(sorted_v) - 1, 250, dtype=int)]

                    progress_bar = st.progress(0.0, text="Phase 1/2: Solving 250 stratified operating points...")
                    train_X, train_c2, train_c3, train_c1 = [], [], [], []
                    feat_cols = [col_feed, col_ttop, col_tbot, col_ptop] + INPUT_NAMES[1:]

                    for step_i, r_idx in enumerate(sample_idx, start=1):
                        r_vals = num_df.loc[r_idx]
                        res = solve_single_point(
                            float(r_vals[col_feed]), r_vals[INPUT_NAMES].to_numpy(dtype=float),
                            float(r_vals[col_tbot]), float(r_vals[col_pbot]),
                            float(r_vals[col_ttop]), float(r_vals[col_ptop]), sim_cfg, models
                        )
                        if res is not None and res["status"] == "OK":
                            train_X.append(r_vals[feat_cols].to_numpy(dtype=float))
                            train_c2.append(res["C2_rec_pct"])
                            train_c3.append(res["C3_rec_pct"])
                            train_c1.append(res["C1_rec_pct"])

                        pct = step_i / len(sample_idx)
                        progress_bar.progress(pct * 0.90, text=f"Phase 1/2: Solved {step_i}/250 calibration rows ({time.perf_counter() - t_start:.1f}s)...")

                    progress_bar.progress(0.95, text="Phase 2/2: Fitting 2nd-order polynomial surface & predicting all rows...")
                    poly = PolynomialFeatures(degree=2, include_bias=False)
                    Xp_tr = poly.fit_transform(np.array(train_X))
                    m_c2 = LinearRegression().fit(Xp_tr, np.array(train_c2))
                    m_c3 = LinearRegression().fit(Xp_tr, np.array(train_c3))
                    m_c1 = LinearRegression().fit(Xp_tr, np.array(train_c1))

                    res_df = pd.DataFrame(index=df_sub.index)
                    if ts_col is not None:
                        res_df[ts_col] = df_sub[ts_col]
                    res_df["row"] = df_sub.index
                    res_df[col_feed] = num_df[col_feed]
                    res_df["C1_rec_pct"] = np.nan
                    res_df["C2_rec_pct"] = np.nan
                    res_df["C3_rec_pct"] = np.nan
                    res_df["status"] = "SKIPPED: missing/invalid input"

                    Xp_all = poly.transform(num_df.loc[valid_mask, feat_cols].to_numpy(dtype=float))
                    res_df.loc[valid_mask, "C1_rec_pct"] = np.clip(m_c1.predict(Xp_all), 0.0, 100.0)
                    res_df.loc[valid_mask, "C2_rec_pct"] = np.clip(m_c2.predict(Xp_all), 0.0, 100.0)
                    res_df.loc[valid_mask, "C3_rec_pct"] = np.clip(m_c3.predict(Xp_all), 0.0, 100.0)
                    res_df.loc[valid_mask, "status"] = "OK (Multi-Stage Surrogate)"

                    mol_norm = num_df[INPUT_NAMES].div(num_df[INPUT_NAMES].sum(axis=1), axis=0)
                    F_mat = mol_norm.mul(num_df[col_feed], axis=0)
                    rec_mat = pd.DataFrame(1.0, index=df_sub.index, columns=INPUT_NAMES)
                    rec_mat["C1"] = res_df["C1_rec_pct"] / 100.0
                    rec_mat["C2"] = res_df["C2_rec_pct"] / 100.0
                    rec_mat["C3"] = res_df["C3_rec_pct"] / 100.0
                    rec_mat["N2"] = 0.0
                    rec_mat["CO2"] = 0.05

                    ngl_mat = F_mat * rec_mat
                    res_mat = F_mat - ngl_mat
                    res_df["NGL_C1_C2_ratio"] = ngl_mat["C1"] / ngl_mat["C2"].replace(0, np.nan)
                    res_df["NGL_MMSCFD"] = ngl_mat.sum(axis=1)
                    res_df["Residue_MMSCFD"] = res_mat.sum(axis=1)
                    res_df["NGL_Yield_pct"] = 100.0 * res_df["NGL_MMSCFD"] / num_df[col_feed]
                    for cname in INPUT_NAMES:
                        res_df[f"NGL_{cname}"] = ngl_mat[cname]
                        res_df[f"RES_{cname}"] = res_mat[cname]

                    progress_bar.progress(1.0, text="Complete!")
                else:
                    progress_bar = st.progress(0.0, text="Running direct multi-stage solver...")
                    results_list = []
                    for i, row in df_sub.iterrows():
                        out = {}
                        if ts_col is not None:
                            out[ts_col] = row[ts_col]
                        out["row"] = i
                        if not valid_mask.iloc[i]:
                            out["status"] = "SKIPPED: missing/invalid input"
                        else:
                            r_vals = num_df.iloc[i]
                            res = solve_single_point(
                                float(r_vals[col_feed]), r_vals[INPUT_NAMES].to_numpy(dtype=float),
                                float(r_vals[col_tbot]), float(r_vals[col_pbot]),
                                float(r_vals[col_ttop]), float(r_vals[col_ptop]), sim_cfg, models
                            )
                            if res is None:
                                out["status"] = "FAILED: solver error"
                            else:
                                out[col_feed] = float(r_vals[col_feed])
                                for k in [
                                    "C1_rec_pct", "C2_rec_pct", "C3_rec_pct", "CO2_rec_pct",
                                    "NGL_C1_C2_ratio", "Abs_Factor_Mult", "Strip_Factor_Mult",
                                    "NGL_MMSCFD", "Residue_MMSCFD", "NGL_Yield_pct",
                                    "err_bot_F", "err_top_F", "status",
                                ]:
                                    out[k] = res[k]
                                for idx_c, cname in enumerate(INPUT_NAMES):
                                    out[f"NGL_{cname}"] = res["ngl_10"][idx_c]
                                    out[f"RES_{cname}"] = res["res_10"][idx_c]
                        results_list.append(out)
                        done = len(results_list)
                        if done % max(1, len(df_sub) // 100) == 0 or done == len(df_sub):
                            elapsed = time.perf_counter() - t_start
                            pct = done / len(df_sub)
                            rate = done / elapsed if elapsed > 0 else 0.0
                            eta = (len(df_sub) - done) / rate if rate > 0 else 0.0
                            progress_bar.progress(pct, text=f"Row {done}/{len(df_sub)} ({pct*100:.1f}%) | Elapsed: {elapsed:.1f}s | ETA: {eta:.1f}s ({rate:.1f} rows/s)")
                    res_df = pd.DataFrame(results_list)

                st.session_state["batch_res_df"] = res_df
                st.success(f"Completed {len(res_df):,} rows in {time.perf_counter() - t_start:.1f}s!")

    if "batch_res_df" in st.session_state:
        res_df = st.session_state["batch_res_df"]
        ok_df = res_df[res_df["status"].astype(str).str.startswith("OK")]

        st.divider()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Valid Rows", f"{len(ok_df):,} / {len(res_df):,}")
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
                ax.plot(ok_df.index, ok_df["C2_rec_pct"], label="C2 Recovery (%)", color="#0f766e", linewidth=1.6)
                ax.plot(ok_df.index, ok_df["C3_rec_pct"], label="C3 Recovery (%)", color="#1d4ed8", linewidth=1.6)
                ax.set_xlabel("Row Index")
                ax.set_ylabel("Recovery (%)")
                ax.set_title("Simulated Ethane (C2) & Propane (C3) Recoveries")
                ax.grid(True, alpha=0.3)
                ax.legend()
                st.pyplot(fig)
