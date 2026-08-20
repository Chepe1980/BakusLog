import io
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Backus Velocity Model",
    page_icon="📈",
    layout="wide"
)

st.title("Backus Velocity Modeling for Time–Depth Conversion")
st.caption(
    "Vp + Vs + Density → QC → Backus VTI upscaling → Vp0 → TWT → "
    "optional check-shot/VSP calibration"
)

# ============================================================
# CORE FUNCTIONS
# ============================================================

def qc_logs(df, vp_range, vs_range, rho_range):
    out = df.copy()

    out.loc[~out["VP"].between(*vp_range), "VP"] = np.nan
    out.loc[~out["VS"].between(*vs_range), "VS"] = np.nan
    out.loc[~out["RHO"].between(*rho_range), "RHO"] = np.nan

    bad = (out["VP"] <= out["VS"]) | (out["VS"] <= 0)
    out.loc[bad, ["VP", "VS"]] = np.nan

    out = out.set_index("DEPTH")
    out[["VP", "VS", "RHO"]] = (
        out[["VP", "VS", "RHO"]]
        .interpolate(method="index", limit_area="inside")
    )
    return out.reset_index()


def resample_to_regular_depth(df):
    d = df["DEPTH"].to_numpy(float)
    dz = np.nanmedian(np.diff(d))

    if not np.isfinite(dz) or dz <= 0:
        raise ValueError("Cannot determine a valid positive depth sampling interval.")

    znew = np.arange(d.min(), d.max() + 0.5 * dz, dz)
    result = pd.DataFrame({"DEPTH": znew})

    for c in ["VP", "VS", "RHO"]:
        values = df[c].to_numpy(float)
        valid = np.isfinite(values)
        if valid.sum() < 2:
            raise ValueError(f"Not enough valid samples in {c}.")
        result[c] = np.interp(znew, d[valid], values[valid])

    return result, dz


def isotropic_elastic_parameters(vp, vs, rho):
    mu = rho * vs**2
    lam = rho * vp**2 - 2.0 * mu

    a = lam + 2.0 * mu
    c = lam + 2.0 * mu
    f = lam
    l = mu
    m = mu

    return lam, mu, a, c, f, l, m


def rolling_mean_centered(x, n):
    return (
        pd.Series(x)
        .rolling(window=n, center=True, min_periods=max(2, n // 3))
        .mean()
        .to_numpy()
    )


def backus_average(df, window_m, dz):
    vp = df["VP"].to_numpy(float)
    vs = df["VS"].to_numpy(float)
    rho = df["RHO"].to_numpy(float)

    lam, mu, a, c, f, l, m = isotropic_elastic_parameters(vp, vs, rho)

    nwin = max(3, int(round(window_m / dz)))
    if nwin % 2 == 0:
        nwin += 1

    avg_inv_c = rolling_mean_centered(1.0 / c, nwin)
    avg_inv_l = rolling_mean_centered(1.0 / l, nwin)
    avg_m = rolling_mean_centered(m, nwin)
    avg_f_over_c = rolling_mean_centered(f / c, nwin)
    avg_a_minus_f2c = rolling_mean_centered(a - (f**2 / c), nwin)
    avg_rho = rolling_mean_centered(rho, nwin)

    C33 = 1.0 / avg_inv_c
    C44 = 1.0 / avg_inv_l
    C66 = avg_m
    C13 = avg_f_over_c / avg_inv_c
    C11 = avg_a_minus_f2c + (avg_f_over_c**2 / avg_inv_c)
    C12 = C11 - 2.0 * C66

    VP0 = np.sqrt(C33 / avg_rho)
    VS0 = np.sqrt(C44 / avg_rho)

    epsilon = (C11 - C33) / (2.0 * C33)
    gamma = (C66 - C44) / (2.0 * C44)

    denom = 2.0 * C33 * (C33 - C44)
    delta = np.full_like(C33, np.nan)
    ok = np.abs(denom) > 1e-20
    delta[ok] = (
        ((C13[ok] + C44[ok])**2 - (C33[ok] - C44[ok])**2)
        / denom[ok]
    )

    result = df.copy()
    result["LAMBDA_GPA"] = lam / 1e9
    result["MU_GPA"] = mu / 1e9
    result["RHO_BACKUS"] = avg_rho
    result["C11_GPA"] = C11 / 1e9
    result["C33_GPA"] = C33 / 1e9
    result["C44_GPA"] = C44 / 1e9
    result["C66_GPA"] = C66 / 1e9
    result["C13_GPA"] = C13 / 1e9
    result["C12_GPA"] = C12 / 1e9
    result["VP0_BACKUS"] = VP0
    result["VS0_BACKUS"] = VS0
    result["EPSILON"] = epsilon
    result["DELTA"] = delta
    result["GAMMA"] = gamma

    return result, nwin


def integrate_twt(depth, velocity):
    z = np.asarray(depth, dtype=float)
    v = np.asarray(velocity, dtype=float)

    if np.any(~np.isfinite(v)) or np.any(v <= 0):
        raise ValueError("Velocity contains invalid values during TWT integration.")

    twt = np.zeros_like(z, dtype=float)
    for i in range(1, len(z)):
        dz = z[i] - z[i - 1]
        twt[i] = twt[i - 1] + dz * ((1.0 / v[i - 1]) + (1.0 / v[i]))
    return twt


def calibrate_to_checkshot(result, checkshot, vp_range):
    out = result.copy()

    z = out["DEPTH"].to_numpy(float)
    twt_model = out["TWT_BACKUS_S"].to_numpy(float)

    zcs = checkshot["DEPTH"].to_numpy(float)
    tcs = checkshot["TWT"].to_numpy(float)

    inside = (zcs >= z.min()) & (zcs <= z.max())
    zcs = zcs[inside]
    tcs = tcs[inside]

    if len(zcs) < 2:
        raise ValueError("At least two check-shot points must lie inside the log interval.")

    model_at_cs = np.interp(zcs, z, twt_model)

    offset = tcs[0] - model_at_cs[0]
    adjusted_model_at_cs = model_at_cs + offset
    drift_cs = tcs - adjusted_model_at_cs

    drift = np.interp(
        z, zcs, drift_cs,
        left=drift_cs[0],
        right=drift_cs[-1]
    )

    twt_cal = twt_model + offset + drift
    twt_cal = np.maximum.accumulate(twt_cal)

    dt_dz = np.gradient(twt_cal, z)

    vp_cal = np.full_like(dt_dz, np.nan)
    valid = dt_dz > 1e-9
    vp_cal[valid] = 2.0 / dt_dz[valid]

    bad = (vp_cal < vp_range[0]) | (vp_cal > vp_range[1])
    vp_cal[bad] = np.nan
    vp_cal = (
        pd.Series(vp_cal)
        .interpolate(limit_direction="both")
        .rolling(window=5, center=True, min_periods=1)
        .median()
        .to_numpy()
    )

    out["TIME_DRIFT_S"] = twt_cal - (twt_model + offset)
    out["TWT_CALIBRATED_S"] = twt_cal
    out["VP0_CALIBRATED"] = vp_cal

    diag = pd.DataFrame({
        "DEPTH": zcs,
        "TWT_CHECKSHOT_S": tcs,
        "TWT_BACKUS_S": model_at_cs + offset,
        "TIME_DRIFT_S": drift_cs
    })

    return out, diag


def velocity_plot(result):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=result["VP"], y=result["DEPTH"],
        mode="lines", name="Raw/QC Vp"
    ))
    fig.add_trace(go.Scatter(
        x=result["VP0_BACKUS"], y=result["DEPTH"],
        mode="lines", name="Backus Vp0"
    ))

    if "VP0_CALIBRATED" in result:
        fig.add_trace(go.Scatter(
            x=result["VP0_CALIBRATED"], y=result["DEPTH"],
            mode="lines", name="Calibrated Vp0"
        ))

    fig.update_yaxes(autorange="reversed", title="Depth (m)")
    fig.update_xaxes(title="Velocity (m/s)")
    fig.update_layout(
        title="Velocity model",
        height=720,
        hovermode="y unified",
        legend=dict(orientation="h")
    )
    return fig


def anisotropy_plot(result):
    fig = go.Figure()
    for col, name in [
        ("EPSILON", "ε (epsilon)"),
        ("DELTA", "δ (delta)"),
        ("GAMMA", "γ (gamma)")
    ]:
        fig.add_trace(go.Scatter(
            x=result[col], y=result["DEPTH"],
            mode="lines", name=name
        ))

    fig.add_vline(x=0, line_width=1)
    fig.update_yaxes(autorange="reversed", title="Depth (m)")
    fig.update_xaxes(title="Thomsen parameter")
    fig.update_layout(
        title="Backus-derived VTI anisotropy",
        height=720,
        hovermode="y unified",
        legend=dict(orientation="h")
    )
    return fig


def stiffness_plot(result):
    fig = go.Figure()
    for col in ["C11_GPA", "C33_GPA", "C44_GPA", "C66_GPA", "C13_GPA"]:
        fig.add_trace(go.Scatter(
            x=result[col], y=result["DEPTH"],
            mode="lines", name=col.replace("_GPA", "")
        ))

    fig.update_yaxes(autorange="reversed", title="Depth (m)")
    fig.update_xaxes(title="Stiffness (GPa)")
    fig.update_layout(
        title="Effective Backus VTI stiffnesses",
        height=720,
        hovermode="y unified",
        legend=dict(orientation="h")
    )
    return fig


def time_depth_plot(result, diag=None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=result["TWT_BACKUS_S"], y=result["DEPTH"],
        mode="lines", name="Backus integrated TWT"
    ))

    if "TWT_CALIBRATED_S" in result:
        fig.add_trace(go.Scatter(
            x=result["TWT_CALIBRATED_S"], y=result["DEPTH"],
            mode="lines", name="Calibrated TWT"
        ))

    if diag is not None:
        fig.add_trace(go.Scatter(
            x=diag["TWT_CHECKSHOT_S"], y=diag["DEPTH"],
            mode="markers", name="Check-shot"
        ))

    fig.update_yaxes(autorange="reversed", title="Depth (m)")
    fig.update_xaxes(title="Two-way time (s)")
    fig.update_layout(
        title="Time–depth relationship",
        height=720,
        hovermode="closest",
        legend=dict(orientation="h")
    )
    return fig


# ============================================================
# SIDEBAR INPUTS
# ============================================================

st.sidebar.header("1. Input data")

log_file = st.sidebar.file_uploader(
    "Upload Vp–Vs–Density CSV",
    type=["csv"]
)

if log_file is None:
    st.info(
        "Upload a CSV containing depth, Vp, Vs and density. "
        "After upload, the app will let you map your actual column names."
    )
    st.stop()

try:
    raw = pd.read_csv(log_file)
except Exception as e:
    st.error(f"Could not read the uploaded CSV: {e}")
    st.stop()

if raw.empty:
    st.error("The uploaded CSV is empty.")
    st.stop()

columns = list(raw.columns)

def guess_col(keys, fallback=0):
    upper = {str(c).upper(): c for c in columns}
    for key in keys:
        for uc, original in upper.items():
            if key in uc:
                return columns.index(original)
    return fallback

st.sidebar.subheader("Column mapping")

depth_col = st.sidebar.selectbox(
    "Depth column",
    columns,
    index=guess_col(["DEPTH", "DEPT", "MD", "TVD"], 0)
)
vp_col = st.sidebar.selectbox(
    "Vp column",
    columns,
    index=guess_col(["VP", "VPMOD", "PVEL"], min(1, len(columns)-1))
)
vs_col = st.sidebar.selectbox(
    "Vs column",
    columns,
    index=guess_col(["VS", "VSMOD", "SVEL"], min(2, len(columns)-1))
)
rho_col = st.sidebar.selectbox(
    "Density column",
    columns,
    index=guess_col(["RHOB", "RHO", "DEN"], min(3, len(columns)-1))
)

density_unit = st.sidebar.selectbox(
    "Density unit",
    ["g/cc", "kg/m3"],
    index=0
)

st.sidebar.header("2. QC limits")

vp_min, vp_max = st.sidebar.slider(
    "Vp range (m/s)",
    min_value=500,
    max_value=10000,
    value=(1000, 8000),
    step=100
)
vs_min, vs_max = st.sidebar.slider(
    "Vs range (m/s)",
    min_value=200,
    max_value=6000,
    value=(500, 5000),
    step=100
)
rho_min, rho_max = st.sidebar.slider(
    "Density range (kg/m³)",
    min_value=500,
    max_value=4000,
    value=(1000, 3500),
    step=50
)

st.sidebar.header("3. Backus averaging")

dominant_frequency = st.sidebar.number_input(
    "Dominant seismic frequency (Hz)",
    min_value=1.0,
    max_value=200.0,
    value=30.0,
    step=1.0
)

backus_window_m = st.sidebar.number_input(
    "Backus averaging window (m)",
    min_value=0.1,
    max_value=500.0,
    value=20.0,
    step=1.0
)

st.sidebar.header("4. Check-shot / VSP calibration")

use_checkshot = st.sidebar.checkbox(
    "Use check-shot/VSP calibration",
    value=False
)

check_file = None
check_time_unit = "ms"

if use_checkshot:
    check_file = st.sidebar.file_uploader(
        "Upload check-shot CSV",
        type=["csv"],
        key="checkshot"
    )
    check_time_unit = st.sidebar.selectbox(
        "Check-shot TWT unit",
        ["ms", "s"],
        index=0
    )

run = st.sidebar.button(
    "Run Backus workflow",
    type="primary",
    use_container_width=True
)

# ============================================================
# PREVIEW
# ============================================================

with st.expander("Preview uploaded log data", expanded=False):
    st.dataframe(raw.head(100), use_container_width=True)

if not run:
    st.stop()

# ============================================================
# PROCESS DATA
# ============================================================

try:
    df = raw[[depth_col, vp_col, vs_col, rho_col]].copy()
    df.columns = ["DEPTH", "VP", "VS", "RHO"]

    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = (
        df.dropna(subset=["DEPTH"])
        .sort_values("DEPTH")
        .drop_duplicates("DEPTH")
        .reset_index(drop=True)
    )

    if density_unit == "g/cc":
        df["RHO"] *= 1000.0

    original_count = len(df)

    df = qc_logs(
        df,
        vp_range=(vp_min, vp_max),
        vs_range=(vs_min, vs_max),
        rho_range=(rho_min, rho_max)
    )

    if df[["VP", "VS", "RHO"]].isna().any().any():
        raise ValueError(
            "NaN values remain after QC. This commonly occurs when invalid "
            "samples are present at the top or bottom of the interval."
        )

    df_reg, dz = resample_to_regular_depth(df)

    result, nwin = backus_average(
        df_reg,
        window_m=backus_window_m,
        dz=dz
    )

    result["TWT_BACKUS_S"] = integrate_twt(
        result["DEPTH"].to_numpy(),
        result["VP0_BACKUS"].to_numpy()
    )

    diag = None

    if use_checkshot:
        if check_file is None:
            raise ValueError(
                "Check-shot calibration is enabled, but no check-shot CSV was uploaded."
            )

        cs_raw = pd.read_csv(check_file)
        if "DEPTH" not in cs_raw.columns or "TWT" not in cs_raw.columns:
            raise ValueError(
                "Check-shot CSV must contain columns named DEPTH and TWT."
            )

        cs = cs_raw[["DEPTH", "TWT"]].copy()
        cs["DEPTH"] = pd.to_numeric(cs["DEPTH"], errors="coerce")
        cs["TWT"] = pd.to_numeric(cs["TWT"], errors="coerce")
        cs = (
            cs.dropna()
            .sort_values("DEPTH")
            .drop_duplicates("DEPTH")
            .reset_index(drop=True)
        )

        if check_time_unit == "ms":
            cs["TWT"] /= 1000.0

        result, diag = calibrate_to_checkshot(
            result,
            cs,
            vp_range=(vp_min, vp_max)
        )

except Exception as e:
    st.error(f"Workflow failed: {e}")
    st.stop()

# ============================================================
# SUMMARY
# ============================================================

mean_vp = float(np.nanmean(result["VP"]))
mean_backus_vp = float(np.nanmean(result["VP0_BACKUS"]))
mean_rho = float(np.nanmean(result["RHO_BACKUS"]))
mean_wavelength = mean_backus_vp / dominant_frequency
window_fraction = backus_window_m / mean_wavelength

st.success("Backus workflow completed successfully.")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Depth samples", f"{len(result):,}")
c2.metric("dz", f"{dz:.3f} m")
c3.metric("Mean raw Vp", f"{mean_vp:,.0f} m/s")
c4.metric("Mean Backus Vp0", f"{mean_backus_vp:,.0f} m/s")
c5.metric("Backus window", f"{backus_window_m:.1f} m")

st.subheader("Seismic-scale check")

a, b, c = st.columns(3)
a.metric(
    "Mean wavelength",
    f"{mean_wavelength:.1f} m",
    help="Mean Backus Vp0 divided by dominant seismic frequency."
)
b.metric(
    "Window / wavelength",
    f"{window_fraction:.2f}"
)
c.metric(
    "Backus samples/window",
    f"{nwin}"
)

if window_fraction >= 0.5:
    st.warning(
        "The selected Backus window is a large fraction of the estimated "
        "dominant wavelength. Review the long-wavelength assumption and the "
        "geological layer thicknesses."
    )
elif window_fraction <= 0.05:
    st.info(
        "The selected Backus window is relatively small compared with the "
        "estimated wavelength. Consider testing several windows to assess "
        "stability and seismic-scale representativeness."
    )
else:
    st.info(
        "The selected window is within a plausible wavelength fraction, but "
        "the correct Backus scale should still be justified from bed thickness, "
        "dominant wavelength, and check-shot/VSP agreement."
    )

# ============================================================
# PLOTS
# ============================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Velocity",
    "Anisotropy",
    "Stiffnesses",
    "Time–Depth",
    "Data / Export"
])

with tab1:
    st.plotly_chart(
        velocity_plot(result),
        use_container_width=True
    )
    st.latex(r"V_{P0}=\sqrt{\frac{C_{33}}{\rho_{\mathrm{Backus}}}}")

with tab2:
    st.plotly_chart(
        anisotropy_plot(result),
        use_container_width=True
    )

with tab3:
    st.plotly_chart(
        stiffness_plot(result),
        use_container_width=True
    )

with tab4:
    st.plotly_chart(
        time_depth_plot(result, diag),
        use_container_width=True
    )

    if diag is not None:
        st.markdown("**Check-shot calibration diagnostics**")
        st.dataframe(diag, use_container_width=True)

with tab5:
    st.markdown("**Processed velocity model**")
    st.dataframe(result, use_container_width=True)

    csv_bytes = result.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download processed velocity model CSV",
        data=csv_bytes,
        file_name="backus_velocity_model.csv",
        mime="text/csv",
        use_container_width=True
    )

    if diag is not None:
        diag_bytes = diag.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download check-shot calibration diagnostics",
            data=diag_bytes,
            file_name="checkshot_calibration_diagnostics.csv",
            mime="text/csv",
            use_container_width=True
        )

# ============================================================
# NOTES
# ============================================================

with st.expander("Technical notes"):
    st.markdown(
        """
- The input layers are treated as **locally isotropic**, and Backus averaging
  produces an effective **VTI medium**.
- The vertical velocity used for vertical time-depth conversion is
  **Vp0 = sqrt(C33 / rho)**.
- Backus averaging addresses fine-layer long-wavelength behavior; it does not
  automatically correct all sonic-to-seismic dispersion.
- **Check-shot or VSP calibration** is recommended whenever available.
- For substantial nonvertical propagation, Vp0 alone is not a complete
  anisotropic migration/ray-tracing velocity model.
- The app uses a centered moving Backus window on a regularized depth grid.
        """
    )
