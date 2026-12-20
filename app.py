"""
Simulador de filtros de admisión de crédito (modelo no regulatorio)
===================================================================
Aplicación Streamlit para el departamento de validación de modelos.

Qué hace
--------
1. Genera (o carga) dos bases de datos:
     - RECIENTE: población actual con límite preconcedido (sin default observado).
     - ANTIGUA : foto de hace 1 año con el indicador real de impago (default_flag).
2. Aplica una CASCADA (waterfall) de filtros: el cliente que incumple un filtro
   se excluye de los siguientes y no llega a publicación (aunque su límite se calcula).
3. Permite modificar umbrales en tiempo real y compara el escenario BASE
   (configuración estándar) con el escenario SIMULADO: nº de clientes, importe y TMO.

Ejecución:  streamlit run app.py

Esquema de columnas esperado si se cargan datos propios (CSV):
    customer_id, age, employment_type, income_monthly, tenure_months, debt_ratio,
    late_payments_12m, internal_score, coverage_ratio, data_months, info_min_ok,
    blacklist_flag, precon_limit            (+ default_flag en la base antigua)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(page_title="Simulador de filtros de admisión", layout="wide")

# =============================================================================
# 1. CONFIGURACIÓN DE FILTROS
# =============================================================================
EMP_TYPES = ["Indefinido", "Funcionario", "Temporal", "Autónomo", "Pensionista", "Otros"]

# Orden de la cascada. El orden NO cambia la población final publicada,
# solo a qué filtro se atribuye cada rechazo (el primero que incumple).
ORDER = ["bl", "late", "score", "debt", "cov", "ten", "age", "inc", "emp"]

LABELS = {
    "bl": "Lista negra / alertas (binario)",
    "late": "Impagos últimos 12m (máx.)",
    "score": "Scoring interno (mín.)",
    "debt": "Endeudamiento (máx.)",
    "cov": "Ratio de cobertura (mín.)",
    "ten": "Antigüedad cliente (mín. meses)",
    "age": "Edad (rango)",
    "inc": "Ingresos mensuales (mín.)",
    "emp": "Tipo de empleo (alfanumérico)",
}

# Configuración estándar = ESCENARIO BASE. También es el valor inicial de los controles.
BASE_CFG = {
    "bl_on": True,
    "late_on": True, "late_max": 1,
    "score_on": True, "score_min": 540,
    "debt_on": True, "debt_max": 0.65,
    "cov_on": True, "cov_min": 1.0,
    "ten_on": True, "ten_min": 6,
    "age_on": True, "age_range": (21, 75),
    "inc_on": True, "inc_min": 900,
    "emp_on": True, "emp_allowed": ["Indefinido", "Funcionario", "Temporal", "Autónomo", "Pensionista"],
}

REQUIRED_COLS = [
    "customer_id", "age", "employment_type", "income_monthly", "tenure_months", "debt_ratio",
    "late_payments_12m", "internal_score", "coverage_ratio", "data_months", "info_min_ok",
    "blacklist_flag", "precon_limit",
]


# =============================================================================
# 2. GENERACIÓN DE DATOS SINTÉTICOS
# =============================================================================
def generate_population(n: int, seed: int, risk_shift: float = 0.0,
                        with_default: bool = False, prefix: str = "C") -> pd.DataFrame:
    """
    Simula una población bancaria con una variable latente de riesgo z.
    Las variables observables (scoring, endeudamiento, impagos, cobertura...) se
    correlacionan con z, y la probabilidad de impago depende de z + factores directos,
    de modo que los filtros tengan poder discriminante realista pero imperfecto.
    """
    rng = np.random.default_rng(seed)
    z = rng.normal(risk_shift, 1.0, n)  # riesgo latente (mayor = peor)

    emp_p = [0.42, 0.12, 0.17, 0.14, 0.11, 0.04]
    emp_risk_map = dict(zip(EMP_TYPES, [0.0, -0.3, 0.45, 0.30, -0.10, 0.70]))
    emp = rng.choice(EMP_TYPES, n, p=emp_p)
    emp_risk = pd.Series(emp).map(emp_risk_map).to_numpy()

    age = np.clip(rng.normal(44, 13, n), 18, 85).round().astype(int)
    income = np.clip(rng.lognormal(np.log(1900), 0.45, n) * (1 - 0.05 * z), 500, 12000).round(-1)
    tenure = np.clip(rng.gamma(2.0, 36, n), 0, 360).round().astype(int)
    debt = np.clip(0.30 + 0.07 * z + rng.normal(0, 0.15, n), 0.0, 1.3).round(3)
    late = rng.poisson(np.exp(-1.4 + 0.55 * z))
    score = np.clip(620 - 65 * z + rng.normal(0, 50, n), 300, 900).round().astype(int)
    coverage = np.clip(1.9 - 0.30 * z + rng.normal(0, 0.55, n), 0.1, 6.0).round(2)
    data_months = np.clip(rng.gamma(2.2, 9, n), 0, 60).round().astype(int)
    info_ok = (data_months >= 3).astype(int)  # filtro de información mínima
    blacklist = (rng.random(n) < 1 / (1 + np.exp(-(-4.2 + 0.6 * z)))).astype(int)

    # Límite preconcedido: capacidad de pago ajustada por scoring. Solo se calcula con info mínima.
    limit = income * 12 * 0.45 * (1 - np.clip(debt, 0, 1)) * (0.6 + 0.8 * (score - 300) / 600)
    limit = np.clip(limit, 500, 50000).round(-2) * info_ok

    df = pd.DataFrame({
        "customer_id": [f"{prefix}{i:07d}" for i in range(n)],
        "age": age, "employment_type": emp, "income_monthly": income,
        "tenure_months": tenure, "debt_ratio": debt, "late_payments_12m": late,
        "internal_score": score, "coverage_ratio": coverage, "data_months": data_months,
        "info_min_ok": info_ok, "blacklist_flag": blacklist, "precon_limit": limit,
    })

    if with_default:
        logit = -3.7 + 0.85 * z + 0.30 * (late > 0) + emp_risk + 0.9 * blacklist
        p_default = 1 / (1 + np.exp(-logit))
        df["default_flag"] = (rng.random(n) < p_default).astype(int)  # impago a 12 meses
    return df


@st.cache_data(show_spinner="Generando datos sintéticos...")
def load_synthetic(n_recent: int, n_old: int, seed: int):
    recent = generate_population(n_recent, seed, risk_shift=0.08, with_default=False, prefix="R")
    old = generate_population(n_old, seed + 1, risk_shift=0.0, with_default=True, prefix="A")
    return recent, old


def read_upload(file, need_default: bool):
    """Lee un CSV subido y valida columnas; devuelve (df | None, mensaje de error | None)."""
    try:
        df = pd.read_csv(file)
    except Exception as exc:  # noqa: BLE001
        return None, f"No se pudo leer el CSV: {exc}"
    cols = REQUIRED_COLS + (["default_flag"] if need_default else [])
    missing = [c for c in cols if c not in df.columns]
    if missing:
        return None, f"Faltan columnas: {', '.join(missing)}"
    return df, None


# =============================================================================
# 3. LÓGICA DE LA CASCADA
# =============================================================================
def filter_masks(df: pd.DataFrame, cfg: dict) -> dict:
    """Devuelve, por filtro, un array booleano (True = cumple). Filtro inactivo = todos cumplen."""
    n = len(df)
    m = {
        "bl": df["blacklist_flag"].to_numpy() == 0,
        "late": df["late_payments_12m"].to_numpy() <= cfg["late_max"],
        "score": df["internal_score"].to_numpy() >= cfg["score_min"],
        "debt": df["debt_ratio"].to_numpy() <= cfg["debt_max"],
        "cov": df["coverage_ratio"].to_numpy() >= cfg["cov_min"],
        "ten": df["tenure_months"].to_numpy() >= cfg["ten_min"],
        "age": df["age"].between(cfg["age_range"][0], cfg["age_range"][1]).to_numpy(),
        "inc": df["income_monthly"].to_numpy() >= cfg["inc_min"],
        "emp": df["employment_type"].isin(cfg["emp_allowed"]).to_numpy(),
    }
    for k in m:
        if not cfg[f"{k}_on"]:
            m[k] = np.ones(n, dtype=bool)
    return m


def run_cascade(df: pd.DataFrame, cfg: dict):
    """
    Aplica la cascada secuencial. Devuelve:
      - stages: DataFrame con una fila por escalón (clientes, importe, TMO, rechazos...)
      - status: Serie con el motivo de exclusión de cada cliente ('Publicado' si pasa todo)
    """
    n = len(df)
    limit = df["precon_limit"].to_numpy(dtype=float)
    dflt = df["default_flag"].to_numpy(dtype=float) if "default_flag" in df.columns else None

    def snap(label, alive, rejected, active):
        n_alive = int(alive.sum())
        amount = float(limit[alive].sum())
        row = {
            "step": label, "active": active,
            "n_alive": n_alive, "amount": amount,
            "n_rej": int(rejected.sum()), "amount_rej": float(limit[rejected].sum()),
        }
        if dflt is not None:
            row["tmo"] = dflt[alive].mean() if n_alive else np.nan                      # por nº de clientes
            row["tmo_amt"] = (limit * dflt)[alive].sum() / amount if amount > 0 else np.nan  # ponderada por importe
            row["tmo_rej"] = dflt[rejected].mean() if rejected.any() else np.nan
        return row

    alive = df["info_min_ok"].to_numpy().astype(bool)
    status = np.full(n, "Publicado", dtype=object)
    status[~alive] = "Información mínima insuficiente"

    rows = [snap("Población evaluada", np.ones(n, bool), np.zeros(n, bool), True)]
    rows.append(snap("Información mínima", alive, ~alive, True))

    masks = filter_masks(df, cfg)
    for k in ORDER:
        rejected = alive & ~masks[k]
        status[rejected] = LABELS[k]
        alive = alive & masks[k]
        rows.append(snap(LABELS[k], alive, rejected, bool(cfg[f"{k}_on"])))

    rows.append({**snap("PUBLICACIÓN", alive, np.zeros(n, bool), True)})
    return pd.DataFrame(rows), pd.Series(status, index=df.index, name="status")


# =============================================================================
# 4. UTILIDADES DE FORMATO Y GRÁFICOS
# =============================================================================
def eur(x: float) -> str:
    return f"{x / 1e6:,.1f} M€"


def delta_eur(x: float) -> str:
    return f"{x / 1e6:+,.1f} M€"


def pct(x: float, d: int = 2) -> str:
    return "n/d" if pd.isna(x) else f"{x * 100:.{d}f}%"


def delta_pp(x: float) -> str:
    return f"{x * 100:+.2f} pp"


# Nombres cortos para el eje X de las cascadas
SHORT = {
    "bl": "Lista negra", "late": "Impagos 12m", "score": "Scoring", "debt": "Endeudamiento",
    "cov": "Cobertura", "ten": "Antigüedad", "age": "Edad", "inc": "Ingresos", "emp": "Tipo empleo",
}
SHORT_BY_LABEL = {LABELS[k]: v for k, v in SHORT.items()}
SHORT_BY_LABEL["Información mínima"] = "Info. mínima"

GREEN, RED, GREY, BLUE = "#2ca02c", "#d62728", "#7f8c8d", "#1f77b4"


def _color(txt: str, color: str) -> str:
    """Texto HTML coloreado para las anotaciones de Plotly."""
    return f"<span style='color:{color}'>{txt}</span>"


def cascade_figure(stages: pd.DataFrame, metric: str, title: str, ref: pd.DataFrame | None = None,
                   y_top: float | None = None, tmo_top: float | None = None) -> go.Figure:
    """
    Cascada (waterfall) con la TMO acumulada de los supervivientes debajo.

    - Fila superior: barra azul de 'Evaluados', una barra flotante por cada escalón (clientes
      o importe que se pierden) y barra azul final de 'Publicados'.
    - Fila inferior: TMO de los supervivientes tras cada escalón (solo si hay default_flag).
    - Si se pasa `ref` (escenario base), junto a cada cifra aparece en color la variación frente a la
      base: verde = más clientes/importe superan el filtro o TMO más baja; rojo = lo contrario.
    """
    is_n = metric == "Clientes"
    col, rej_col = ("n_alive", "n_rej") if is_n else ("amount", "amount_rej")
    tmo_col = "tmo" if is_n else "tmo_amt"
    has_tmo = tmo_col in stages.columns
    scale = 1.0 if is_n else 1e6
    fmt = (lambda v: f"{v:,.0f}") if is_n else (lambda v: f"{v:,.1f} M€")
    sfmt = (lambda v: f"{v:+,.0f}") if is_n else (lambda v: f"{v:+,.1f} M€")

    steps = stages.iloc[1:-1]  # información mínima + filtros
    cats = (["Evaluados"]
            + [SHORT_BY_LABEL.get(r.step, r.step) + ("" if r.active else " (off)") for r in steps.itertuples()]
            + ["Publicados"])
    total0 = stages[col].iloc[0] / scale
    end = stages[col].iloc[-1] / scale
    alive_after = steps[col].to_numpy() / scale
    rej = steps[rej_col].to_numpy() / scale

    bases = [0.0] + list(alive_after) + [0.0]
    heights = [total0] + list(rej) + [end]
    colors = [BLUE] + [("#b0b7bf" if a else "#e3e6ea") for a in steps["active"]] + [BLUE]

    if ref is not None:
        ref_steps = ref.iloc[1:-1]
        ref_rej = ref_steps[rej_col].to_numpy() / scale
        ref_end = ref[col].iloc[-1] / scale

    nrows = 2 if has_tmo else 1
    fig = make_subplots(rows=nrows, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        row_heights=[0.62, 0.38] if has_tmo else [1.0])
    fig.add_trace(go.Bar(x=cats, y=heights, base=bases, marker_color=colors, showlegend=False,
                         hovertemplate="%{x}<br>%{y:,.1f}<extra></extra>"), row=1, col=1)

    # --- Etiquetas de la cascada (arriba de cada barra) ---------------------------------------
    for i, cat in enumerate(cats):
        top = bases[i] + heights[i]
        if i == 0:
            txt = f"<b>{fmt(total0)}</b>"
        elif i == len(cats) - 1:
            txt = f"<b>{fmt(end)}</b>"
            if ref is not None:
                d = end - ref_end
                arrow, c = ("▲", GREEN) if d > 0 else ("▼", RED) if d < 0 else ("=", GREY)
                pct_d = d / ref_end if ref_end else 0
                txt += "<br>" + _color(f"{arrow} {sfmt(d)} ({pct_d:+.1%})", c)
        else:
            txt = f"−{fmt(rej[i - 1])}"
            if ref is not None:
                d = -(rej[i - 1] - ref_rej[i - 1])  # + = más clientes superan este filtro que en la base
                txt += "<br>" + (_color(sfmt(d), GREEN if d > 0 else RED) if abs(d) > 1e-9 else _color("=", GREY))
        fig.add_annotation(x=cat, y=top, text=txt, showarrow=False, yanchor="bottom",
                           font=dict(size=11), row=1, col=1)

    fig.update_yaxes(title_text=metric if is_n else "Importe (M€)", range=[0, y_top] if y_top else None,
                     row=1, col=1)

    # --- TMO acumulada de los supervivientes (fila inferior) ----------------------------------
    if has_tmo:
        tmo = stages[tmo_col].to_numpy() * 100
        if ref is not None:
            fig.add_trace(go.Scatter(x=cats, y=ref[tmo_col].to_numpy() * 100, mode="lines+markers",
                                     name="TMO base", line=dict(color="#9aa5b1", dash="dot"),
                                     marker=dict(size=6)), row=2, col=1)
        fig.add_trace(go.Scatter(x=cats, y=tmo, mode="lines+markers",
                                 name="TMO simulado" if ref is not None else "TMO base",
                                 line=dict(color=BLUE), marker=dict(size=7)), row=2, col=1)
        for i, cat in enumerate(cats):
            if pd.isna(tmo[i]):
                continue
            txt = f"{tmo[i]:.2f}%"
            if ref is not None and not pd.isna(ref[tmo_col].iloc[i]):
                d = tmo[i] - ref[tmo_col].iloc[i] * 100
                txt += "<br>" + (_color(f"{d:+.2f} pp", GREEN if d < 0 else RED) if abs(d) >= 0.005
                                 else _color("=", GREY))
            fig.add_annotation(x=cat, y=tmo[i], text=txt, showarrow=False, yshift=24,
                               font=dict(size=10), row=2, col=1)
        fig.update_yaxes(title_text="TMO supervivientes (%)", range=[0, tmo_top] if tmo_top else None,
                         row=2, col=1)

    fig.update_xaxes(tickangle=-35)
    fig.update_layout(title=title, height=700 if has_tmo else 520, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.22 if has_tmo else -0.3))
    return fig


def tmo_by_stage_chart(base: pd.DataFrame, sim: pd.DataFrame, key: str, label: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=base["step"], y=base[key] * 100, mode="lines+markers",
                             name="Base", line=dict(color="#9aa5b1")))
    fig.add_trace(go.Scatter(x=sim["step"], y=sim[key] * 100, mode="lines+markers",
                             name="Simulado", line=dict(color="#1f77b4")))
    fig.update_layout(title=f"{label} acumulada de los supervivientes tras cada escalón (%)",
                      yaxis_title="%", height=420, xaxis_tickangle=-30,
                      margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.35))
    return fig


# Parámetros barribles en la curva de sensibilidad: etiqueta -> (clave cfg, clave _on, valores)
SWEEPS = {
    "Scoring interno (mín.)": ("score_min", "score_on", np.arange(400, 761, 15)),
    "Endeudamiento (máx.)": ("debt_max", "debt_on", np.round(np.arange(0.30, 1.01, 0.025), 3)),
    "Ratio de cobertura (mín.)": ("cov_min", "cov_on", np.round(np.arange(0.5, 2.51, 0.1), 2)),
    "Impagos 12m (máx.)": ("late_max", "late_on", np.arange(0, 6)),
    "Antigüedad (mín. meses)": ("ten_min", "ten_on", np.arange(0, 61, 3)),
    "Ingresos (mín.)": ("inc_min", "inc_on", np.arange(500, 2501, 100)),
}


def sensitivity_chart(old: pd.DataFrame, cfg: dict, label: str) -> go.Figure:
    key, on_key, values = SWEEPS[label]
    pts = []
    for v in values:
        c = {**cfg, key: v, on_key: True}
        s, _ = run_cascade(old, c)
        last = s.iloc[-1]
        pts.append((v, last["n_alive"], last["amount"], last["tmo"]))
    pts = pd.DataFrame(pts, columns=["v", "n", "amount", "tmo"])

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=pts["v"], y=pts["amount"] / 1e6, name="Importe aprobado (M€)",
                         marker_color="#c6d4e5"), secondary_y=False)
    fig.add_trace(go.Scatter(x=pts["v"], y=pts["tmo"] * 100, name="TMO (%)", mode="lines+markers",
                             line=dict(color="#d62728")), secondary_y=True)
    cur = cfg[key]
    fig.add_vline(x=cur, line_dash="dash", line_color="#1f77b4",
                  annotation_text="valor simulado", annotation_position="top")
    fig.update_yaxes(title_text="Importe aprobado (M€)", secondary_y=False)
    fig.update_yaxes(title_text="TMO (%)", secondary_y=True)
    fig.update_layout(title=f"Sensibilidad: {label} (resto de filtros en valores simulados)",
                      height=450, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.2))
    return fig


def detail_table(base: pd.DataFrame, sim: pd.DataFrame, has_tmo: bool) -> pd.DataFrame:
    t = pd.DataFrame({
        "Escalón": sim["step"],
        "Activo": sim["active"].map({True: "Sí", False: "No"}),
        "Clientes (sim.)": sim["n_alive"],
        "Rechazados (sim.)": sim["n_rej"],
        "% sobre evaluados": sim["n_alive"] / sim["n_alive"].iloc[0],
        "Importe (sim.)": sim["amount"],
        "Clientes (base)": base["n_alive"],
    })
    if has_tmo:
        t["TMO acum. (sim.)"] = sim["tmo"]
        t["TMO acum. (base)"] = base["tmo"]
        t["TMO de los rechazados"] = sim["tmo_rej"]
    return t


# =============================================================================
# 5. ESTADO Y PANEL DE CONTROL (SIDEBAR)
# =============================================================================
for _k, _v in BASE_CFG.items():
    st.session_state.setdefault(_k, _v)


def reset_controls():
    for k, v in BASE_CFG.items():
        st.session_state[k] = v


def sidebar_controls() -> dict:
    sb = st.sidebar
    sb.header("Panel de control")
    sb.button("↺ Restablecer escenario base", on_click=reset_controls, use_container_width=True)
    sb.caption("Cada filtro se aplica en cascada, en el orden mostrado en el gráfico.")

    with sb.expander(LABELS["bl"], expanded=False):
        st.checkbox("Activo", key="bl_on")
    with sb.expander(LABELS["late"]):
        st.checkbox("Activo", key="late_on")
        st.slider("Máx. nº de impagos en 12m", 0, 6, key="late_max")
    with sb.expander(LABELS["score"]):
        st.checkbox("Activo", key="score_on")
        st.slider("Scoring mínimo", 300, 900, step=5, key="score_min")
    with sb.expander(LABELS["debt"]):
        st.checkbox("Activo", key="debt_on")
        st.slider("Endeudamiento máximo", 0.20, 1.30, step=0.01, key="debt_max")
    with sb.expander(LABELS["cov"]):
        st.checkbox("Activo", key="cov_on")
        st.slider("Cobertura mínima", 0.2, 3.0, step=0.05, key="cov_min")
    with sb.expander(LABELS["ten"]):
        st.checkbox("Activo", key="ten_on")
        st.slider("Antigüedad mínima (meses)", 0, 120, key="ten_min")
    with sb.expander(LABELS["age"]):
        st.checkbox("Activo", key="age_on")
        st.slider("Rango de edad permitido", 18, 85, key="age_range")
    with sb.expander(LABELS["inc"]):
        st.checkbox("Activo", key="inc_on")
        st.number_input("Ingresos mensuales mínimos (€)", 0, 5000, step=50, key="inc_min")
    with sb.expander(LABELS["emp"]):
        st.checkbox("Activo", key="emp_on")
        st.multiselect("Tipos de empleo admitidos", EMP_TYPES, key="emp_allowed")

    return {k: st.session_state[k] for k in BASE_CFG}


# --- Origen de datos ---------------------------------------------------------
with st.sidebar.expander("Datos", expanded=False):
    n_recent = st.number_input("Nº clientes base reciente (sintética)", 5_000, 300_000, 60_000, step=5_000)
    n_old = st.number_input("Nº clientes base antigua (sintética)", 5_000, 300_000, 60_000, step=5_000)
    seed = st.number_input("Semilla", 0, 10_000, 42)
    up_recent = st.file_uploader("CSV base reciente (opcional)", type="csv")
    up_old = st.file_uploader("CSV base antigua (opcional, con default_flag)", type="csv")

recent_df, old_df = load_synthetic(int(n_recent), int(n_old), int(seed))
if up_recent is not None:
    df_up, err = read_upload(up_recent, need_default=False)
    if err:
        st.sidebar.error(f"Base reciente: {err}")
    else:
        recent_df = df_up
if up_old is not None:
    df_up, err = read_upload(up_old, need_default=True)
    if err:
        st.sidebar.error(f"Base antigua: {err}")
    else:
        old_df = df_up

cfg_sim = sidebar_controls()
cfg_base = {**BASE_CFG}

# =============================================================================
# 6. CÁLCULO DE ESCENARIOS
# =============================================================================
rec_base, _ = run_cascade(recent_df, cfg_base)
rec_sim, rec_status = run_cascade(recent_df, cfg_sim)
old_base, _ = run_cascade(old_df, cfg_base)
old_sim, old_status = run_cascade(old_df, cfg_sim)

# =============================================================================
# 7. INTERFAZ PRINCIPAL
# =============================================================================
st.title("Simulador de filtros de admisión y TMO")
st.caption("Validación de modelos no regulatorios · Cascada de filtros sobre la base reciente "
           "y back-test de morosidad sobre la base de hace 1 año.")

# --- KPIs: base reciente ----------------------------------------------------
rb, rs = rec_base.iloc[-1], rec_sim.iloc[-1]
st.subheader("Cartera reciente (impacto en publicación)")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Clientes publicados", f"{rs['n_alive']:,.0f}", f"{rs['n_alive'] - rb['n_alive']:+,.0f} vs base")
c2.metric("Importe preconcedido publicado", eur(rs["amount"]), delta_eur(rs["amount"] - rb["amount"]) + " vs base")
rate_s = rs["n_alive"] / len(recent_df)
rate_b = rb["n_alive"] / len(recent_df)
c3.metric("Tasa de publicación", pct(rate_s, 1), delta_pp(rate_s - rate_b) + " vs base")
avg_s = rs["amount"] / rs["n_alive"] if rs["n_alive"] else 0
avg_b = rb["amount"] / rb["n_alive"] if rb["n_alive"] else 0
c4.metric("Límite medio publicado", f"{avg_s:,.0f} €", f"{avg_s - avg_b:+,.0f} € vs base")

# --- KPIs: back-test base antigua -------------------------------------------
ob, os_ = old_base.iloc[-1], old_sim.iloc[-1]
st.subheader("Back-test sobre base antigua (TMO)")
d1, d2, d3, d4 = st.columns(4)
d1.metric("Clientes aprobados", f"{os_['n_alive']:,.0f}", f"{os_['n_alive'] - ob['n_alive']:+,.0f} vs base")
d2.metric("Importe aprobado", eur(os_["amount"]), delta_eur(os_["amount"] - ob["amount"]) + " vs base")
d3.metric("TMO (por nº clientes)", pct(os_["tmo"]), delta_pp(os_["tmo"] - ob["tmo"]) + " vs base",
          delta_color="inverse")
d4.metric("TMO (ponderada por importe)", pct(os_["tmo_amt"]), delta_pp(os_["tmo_amt"] - ob["tmo_amt"]) + " vs base",
          delta_color="inverse")
pop_tmo = old_df["default_flag"].mean()
st.caption(f"TMO de la población total evaluada en la base antigua (sin filtros): {pct(pop_tmo)}")

# --- Pestañas ------------------------------------------------------------------
tab_casc, tab_tmo, tab_det, tab_data = st.tabs(
    ["Cascada", "TMO y sensibilidad", "Detalle por filtro", "Datos y exportación"])

with tab_casc:
    ctl1, ctl2 = st.columns(2)
    which = ctl1.radio("Base a visualizar", ["Antigua (con TMO)", "Reciente (sin TMO)"], horizontal=True)
    metric = ctl2.radio("Métrica de la cascada", ["Clientes", "Importe"], horizontal=True)
    b, s = (old_base, old_sim) if which.startswith("Antigua") else (rec_base, rec_sim)

    # Mismos ejes en ambas cascadas para que la comparación visual sea directa
    is_n = metric == "Clientes"
    val_col = "n_alive" if is_n else "amount"
    tmo_col = "tmo" if is_n else "tmo_amt"
    y_top = max(b[val_col].max(), s[val_col].max()) / (1 if is_n else 1e6) * 1.30
    tmo_top = None
    if tmo_col in b.columns:
        tmo_top = float(np.nanmax([b[tmo_col].max(), s[tmo_col].max()])) * 100 * 1.6

    left, right = st.columns(2)
    with left:
        st.plotly_chart(cascade_figure(b, metric, "Escenario base (configuración estándar)",
                                       y_top=y_top, tmo_top=tmo_top), use_container_width=True)
    with right:
        st.plotly_chart(cascade_figure(s, metric, "Escenario simulado (umbrales del panel)", ref=b,
                                       y_top=y_top, tmo_top=tmo_top), use_container_width=True)
    st.caption("Las cifras en color de la cascada simulada son la variación frente a la base: "
               "verde = más clientes/importe superan ese filtro (o TMO más baja), rojo = lo contrario. "
               "La línea inferior es la TMO de los supervivientes tras cada escalón.")
    if tmo_col not in b.columns:
        st.info("La base reciente no tiene impago observado, por lo que no hay TMO. "
                "Selecciona la base antigua para ver las TMO.")

with tab_tmo:
    st.markdown("**Back-test:** los filtros simulados se aplican a la base de hace 1 año y se "
                "mide el impago real de los clientes que habrían sido aprobados.")
    t1, t2 = st.columns(2)
    with t1:
        st.plotly_chart(tmo_by_stage_chart(old_base, old_sim, "tmo", "TMO (nº clientes)"),
                        use_container_width=True)
    with t2:
        rej = old_sim.iloc[1:-1]
        fig_rej = go.Figure(go.Bar(x=rej["step"], y=rej["tmo_rej"] * 100, marker_color="#d62728"))
        fig_rej.add_hline(y=pop_tmo * 100, line_dash="dash", annotation_text="TMO población total")
        fig_rej.update_layout(title="TMO de los clientes rechazados por cada filtro (%)", height=420,
                              xaxis_tickangle=-30, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig_rej, use_container_width=True)
        st.caption("Un filtro es eficiente si rechaza clientes con TMO claramente superior a la media.")

    st.divider()
    sweep_label = st.selectbox("Curva de sensibilidad del umbral", list(SWEEPS.keys()))
    st.plotly_chart(sensitivity_chart(old_df, cfg_sim, sweep_label), use_container_width=True)

with tab_det:
    which_d = st.radio("Base", ["Reciente", "Antigua"], horizontal=True, key="det_base")
    b, s = (rec_base, rec_sim) if which_d == "Reciente" else (old_base, old_sim)
    tbl = detail_table(b, s, has_tmo=(which_d == "Antigua"))
    fmt = {"Clientes (sim.)": "{:,.0f}", "Rechazados (sim.)": "{:,.0f}", "% sobre evaluados": "{:.1%}",
           "Importe (sim.)": "{:,.0f} €", "Clientes (base)": "{:,.0f}",
           "TMO acum. (sim.)": "{:.2%}", "TMO acum. (base)": "{:.2%}", "TMO de los rechazados": "{:.2%}"}
    st.dataframe(tbl.style.format({k: v for k, v in fmt.items() if k in tbl.columns}, na_rep="—"),
                 use_container_width=True, hide_index=True)

    st.markdown("**Motivo de exclusión (escenario simulado)**")
    status_df = rec_status if which_d == "Reciente" else old_status
    st.bar_chart(status_df.value_counts())

with tab_data:
    st.markdown("Muestra de las bases con el resultado del escenario simulado.")
    out_rec = recent_df.assign(status_sim=rec_status)
    out_old = old_df.assign(status_sim=old_status)
    e1, e2 = st.columns(2)
    with e1:
        st.write("Base reciente")
        st.dataframe(out_rec.head(200), use_container_width=True)
        st.download_button("Descargar base reciente (CSV)", out_rec.to_csv(index=False).encode("utf-8"),
                           "base_reciente_simulada.csv", "text/csv")
    with e2:
        st.write("Base antigua")
        st.dataframe(out_old.head(200), use_container_width=True)
        st.download_button("Descargar base antigua (CSV)", out_old.to_csv(index=False).encode("utf-8"),
                           "base_antigua_simulada.csv", "text/csv")

st.caption("Nota metodológica: el back-test asume que el impago es observable para toda la población de la "
           "base antigua (también para los rechazados). Con datos reales, los rechazados no tienen "
           "performance observada y habría que aplicar inferencia de rechazados.")
