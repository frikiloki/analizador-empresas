"""Analizador de empresas según la tabla de valoración propia.

Ejecutar en local:  streamlit run app.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analizador import cualitativo as cual
from analizador.almacen import Almacen, crear_registro
from analizador import ratios as rt
from analizador import tecnico as tec
from analizador import valoracion as vl
from analizador.datos import obtener_datos, precios_indice

st.set_page_config(page_title="Analizador de empresas", page_icon="📊", layout="wide")

COLORES = {"ok": "#d4edda", "aviso": "#fff3cd", "mal": "#f8d7da", "info": "#eceff1"}
ICONOS = {"ok": "✅", "aviso": "🟡", "mal": "❌", "info": "⚪"}
INDICES = {
    "S&P 500 (SPY)": "SPY",
    "MSCI World (URTH)": "URTH",
    "Euro Stoxx 50 (FEZ)": "FEZ",
    "Nasdaq 100 (QQQ)": "QQQ",
}


def secreto(nombre: str) -> str | None:
    try:
        v = st.secrets.get(nombre)
        return str(v) if v else None
    except Exception:
        return None


CLAVE_FMP = secreto("FMP_API_KEY")
CLAVE_IA = secreto("ANTHROPIC_API_KEY")
MODELO_IA = secreto("ANTHROPIC_MODEL") or "claude-sonnet-5-5"
MODELOS_IA = {"Sonnet (más completo)": MODELO_IA, "Haiku (≈20 veces más barato)": "claude-haiku-5-5"}
ALMACEN = Almacen(secreto("GITHUB_TOKEN"), secreto("GITHUB_REPO_DATOS"))
OPCIONES_CHECK = ["—", "✅ Favorable", "🟡 Neutral", "❌ Desfavorable"]


@st.cache_data(ttl=60, show_spinner=False)
def versiones_guardadas(tk: str) -> list[str]:
    try:
        return ALMACEN.versiones(tk)
    except Exception:
        return []


@st.cache_data(ttl=60, show_spinner=False)
def tickers_guardados() -> list[str]:
    try:
        return ALMACEN.tickers()
    except Exception:
        return []


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def registro_guardado(tk: str, nombre: str) -> dict:
    return ALMACEN.cargar(tk, nombre)


def _k_valor(tk, k):
    return f"v_{tk}_{k}"


def _k_nota(tk, k):
    return f"n_{tk}_{k}"


def leer_checklist(tk: str) -> tuple[dict, dict]:
    notas, valoraciones = {}, {}
    for bloque, items in cual.CHECKLIST.items():
        for it in items:
            k = f"{bloque}|{it}"
            valoraciones[k] = st.session_state.get(_k_valor(tk, k), "—")
            notas[k] = st.session_state.get(_k_nota(tk, k), "")
    return notas, valoraciones


def poner_checklist(tk: str, notas: dict, valoraciones: dict) -> None:
    for bloque, items in cual.CHECKLIST.items():
        for it in items:
            k = f"{bloque}|{it}"
            v = valoraciones.get(k, "—")
            st.session_state[_k_valor(tk, k)] = v if v in OPCIONES_CHECK else "—"
            st.session_state[_k_nota(tk, k)] = notas.get(k, "")


def texto_ia_completo(lista: list) -> str:
    partes = []
    for ia in lista:
        t = f"*{ia.get('fecha', '')} · {ia.get('modelo', '')}*\n\n{ia.get('texto', '')}"
        if ia.get("fuentes"):
            t += "\n\n**Fuentes**\n" + "\n".join(f"- [{a}]({b})" for a, b in ia["fuentes"])
        partes.append(t)
    return "\n\n---\n\n".join(partes)


# Las descargas buenas se guardan 12 horas. Si falta algo (Yahoo o FMP fallan un momento), solo
# 2 minutos: Streamlit no guarda en caché una función que termina con una excepción.
class DescargaIncompleta(Exception):
    def __init__(self, contenido):
        super().__init__("Descarga incompleta")
        self.contenido = contenido


@st.cache_data(ttl=120, show_spinner=False)
def _descargar(ticker: str):
    return obtener_datos(ticker, CLAVE_FMP)


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def _cargar_completo(ticker: str):
    d = _descargar(ticker)
    if not d.completo:
        raise DescargaIncompleta(d)
    return d


def cargar(ticker: str):
    try:
        return _cargar_completo(ticker)
    except DescargaIncompleta as e:
        return e.contenido


@st.cache_data(ttl=120, show_spinner=False)
def _descargar_indice(simbolo: str):
    return precios_indice(simbolo, CLAVE_FMP)


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def _cargar_indice_completo(simbolo: str):
    s = _descargar_indice(simbolo)
    if s.empty:
        raise DescargaIncompleta(s)
    return s


def cargar_indice(simbolo: str):
    try:
        return _cargar_indice_completo(simbolo)
    except DescargaIncompleta as e:
        return e.contenido


def fmt_millones(x, divisa=""):
    if x is None or pd.isna(x):
        return "—"
    x = float(x)
    if abs(x) >= 1e9:
        return f"{x / 1e9:,.1f} mil M {divisa}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{x / 1e6:,.0f} M {divisa}".replace(",", ".")


def fmt_importe(x, divisa=""):
    """Como fmt_millones, pero con decimales para importes pequeños (sueldos)."""
    if x is None or pd.isna(x):
        return "—"
    x = float(x)
    if abs(x) >= 1e9:
        return fmt_millones(x, divisa)
    if abs(x) >= 1e6:
        return f"{x / 1e6:,.1f} M {divisa}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{x / 1e3:,.0f} mil {divisa}".replace(",", ".")


def fmt_entero(x):
    return "—" if x is None or pd.isna(x) else f"{float(x):,.0f}".replace(",", ".")


def fmt_precio(x, divisa=""):
    if x is None or pd.isna(x):
        return "—"
    return f"{float(x):,.2f} {divisa}".replace(",", "X").replace(".", ",").replace("X", ".").strip()


def fmt_pct(x, dec=2):
    return "—" if x is None or pd.isna(x) else f"{float(x) * 100:.{dec}f} %".replace(".", ",")


# ---------------------------------------------------------------------------
# Barra lateral
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📊 Analizador")
    with st.form("busqueda"):
        ticker = st.text_input("Ticker", value=st.session_state.get("ticker", ""),
                               placeholder="Ej.: AAPL, MSFT, ITX.MC").strip().upper()
        competidores = st.text_input("Competidores (opcional)", placeholder="Ej.: GOOGL, META",
                                     help="Tickers separados por comas (máximo 6). Con 2 o más se calcula también el "
                                          "precio objetivo por comparables.")
        enviar = st.form_submit_button("Analizar", type="primary", use_container_width=True)
    if enviar and ticker:
        st.session_state["ticker"] = ticker
        st.session_state["competidores"] = competidores

    indice_nombre = st.selectbox("Índice para el alfa", list(INDICES))
    with st.expander("Parámetros"):
        rf = st.number_input("Tasa libre de riesgo (%)", 0.0, 10.0, 4.3, 0.1) / 100
        erp = st.number_input("Prima de riesgo de mercado (%)", 0.0, 12.0, 5.5, 0.1) / 100
        per_m = st.number_input("PER de mercado", 5.0, 40.0, 16.0, 0.5)
        ev_m = st.number_input("EV/FCF y EV/EBITDA de mercado", 5.0, 40.0, 16.5, 0.5)
    st.caption(
        ("🟢 FMP conectado" if CLAVE_FMP else "⚪ Sin clave de FMP (se usa Yahoo Finance)")
        + "  \n" + ("🟢 IA disponible" if CLAVE_IA else "⚪ IA no configurada (opcional)")
        + "  \n" + ("🟢 Guardado en GitHub" if ALMACEN.persistente else "🟡 Guardado temporal")
    )

ticker = st.session_state.get("ticker")
if not ticker:
    st.title("Analizador de empresas")
    st.write("Escribe un ticker en la barra lateral y pulsa **Analizar**. La app revisa la empresa "
             "con los 20 puntos cuantitativos de tu tabla de valoración y prepara la parte cualitativa.")
    st.info("Para acciones fuera de EE. UU. usa el sufijo de Yahoo Finance: `.MC` Madrid, `.PA` París, "
            "`.DE` Fráncfort, `.L` Londres, `.AS` Ámsterdam, `.MI` Milán…")
    st.stop()

with st.spinner(f"Descargando datos de {ticker}…"):
    datos = cargar(ticker)
    indice = cargar_indice(INDICES[indice_nombre])

if datos.anual.empty:
    st.error(f"No he encontrado datos financieros para **{ticker}**. Revisa el ticker "
             "(fuera de EE. UU. añade el sufijo de la bolsa, p. ej. `ITX.MC`). Si es correcto, puede ser un "
             "fallo pasajero de la descarga: vuelve a intentarlo en un par de minutos.")
    for a in datos.avisos:
        st.caption(a)
    st.stop()

params = rt.Parametros(tasa_libre_riesgo=rf, prima_mercado=erp, per_mercado=per_m, ev_mercado=ev_m)
resultados = rt.analizar(datos, indice, params)
res = rt.resumen(resultados)
divisa = datos.perfil.get("divisa") or ""  # la del precio
divisa_ctas = datos.divisa_cuentas  # la de los estados financieros

# Supuestos de la valoración. Se leen aquí para que la cabecera y el guardado usen los mismos valores
# que la pestaña «Precio objetivo». Si cambia el valor automático, cambia la clave y se vuelve a él.
def _supuesto(nombre: str, automatico: float) -> tuple[str, float]:
    clave = f"val_{nombre}_{ticker}_{automatico}"
    return clave, st.session_state.setdefault(clave, automatico)


k_beta, v_beta = _supuesto("beta", round(float(np.clip(rt.beta_datos(datos), 0, 3)), 2))
auto = vl.supuestos_automaticos(datos, params, v_beta)
k_fcf, v_fcf = _supuesto("fcf", round(auto.fcf_base / 1e6, 1) if pd.notna(auto.fcf_base) else 0.0)
k_crec, v_crec = _supuesto("crec", round(auto.crecimiento * 100, 1))
k_tasa, v_tasa = _supuesto("tasa", round(auto.tasa * 100, 1))
k_perp, v_perp = _supuesto("perp", round(auto.perpetuo * 100, 1))
k_marg, v_marg = _supuesto("margen", int(auto.margen * 100))
sup = vl.Supuestos(v_fcf * 1e6, v_crec / 100, v_perp / 100, v_tasa / 100, v_marg / 100)
val_mult, val_dcf = vl.valorar_multiplos(datos, sup), vl.valorar_dcf(datos, sup)

# Competidores: sin repetidos ni la propia empresa. Los usan la valoración por comparables y su pestaña.
lista_comp = [t.strip().upper() for t in st.session_state.get("competidores", "").split(",") if t.strip()]
lista_comp = [t for t in dict.fromkeys(lista_comp) if t != ticker][:6]
comparables, comp_sin_datos = [], []
if lista_comp:
    with st.spinner("Descargando competidores…"):
        for t in lista_comp:
            d = cargar(t)
            if d.anual.empty:
                comp_sin_datos.append(t)
            else:
                comparables.append(d)
val_comp = vl.valorar_comparables(datos, comparables, sup)
escenarios = vl.escenarios_dcf(datos, sup)
crec_implicito = vl.crecimiento_implicito(datos, sup)

# ---------------------------------------------------------------------------
# Cabecera
# ---------------------------------------------------------------------------
st.title(f"{datos.nombre} ({datos.ticker})")
st.caption(" · ".join(str(x) for x in [datos.perfil.get("sector"), datos.perfil.get("industria"),
                                        datos.perfil.get("pais"), datos.perfil.get("bolsa"),
                                        f"Datos: {datos.fuente}"] if x))
c = st.columns(5)
c[0].metric("Precio", f"{datos.precio:,.2f} {divisa}" if datos.precio else "—")
c[1].metric("Capitalización", fmt_millones(datos.market_cap, divisa))
c[2].metric("✅ Cumple", res["ok"])
c[3].metric("🟡 A vigilar", res["aviso"])
c[4].metric("❌ No cumple", res["mal"])
if pd.notna(res["puntuacion"]):
    st.progress(float(res["puntuacion"]), text=f"Puntuación cuantitativa: {res['puntuacion'] * 100:.0f} / 100 "
                                                "(cumple = 1, a vigilar = 0,5)")
METODOS = [("Múltiplos", val_mult), ("Flujos descontados", val_dcf)]
if lista_comp:
    METODOS.insert(1, ("Comparables", val_comp))


def mostrar_objetivos() -> None:
    for col_, (metodo, v) in zip(st.columns(len(METODOS)), METODOS):
        if pd.isna(v.objetivo):
            col_.metric(f"🎯 Precio objetivo · {metodo}", "—")
            col_.caption(v.motivo)
            continue
        dif = datos.precio / v.objetivo - 1
        col_.metric(f"🎯 Precio objetivo · {metodo}", fmt_precio(v.objetivo, divisa))
        col_.caption(f"{'✅' if dif <= 0 else '❌'} El precio actual está un {fmt_pct(abs(dif), 0)} por "
                     f"{'debajo' if dif <= 0 else 'encima'}. Valor estimado: {fmt_precio(v.valor, divisa)}.")


mostrar_objetivos()
for a in datos.avisos:
    st.caption(f"ℹ️ {a}")

CLAVE_LISTA_IA = f"ia_{ticker}"
st.session_state.setdefault(CLAVE_LISTA_IA, [])

g1, g2 = st.columns([1, 3])
if g1.button("💾 Guardar análisis", use_container_width=True,
             help="Guarda ratios, checklist, notas y análisis de IA con la fecha de hoy para compararlo más adelante."):
    notas_g, val_g = leer_checklist(ticker)
    registro = crear_registro(datos, resultados, res, rt.tabla_comparativa(datos), notas_g, val_g,
                              st.session_state[CLAVE_LISTA_IA],
                              {"objetivo_multiplos": val_mult.objetivo, "objetivo_dcf": val_dcf.objetivo,
                               "valor_multiplos": val_mult.valor, "valor_dcf": val_dcf.valor,
                               "objetivo_comparables": val_comp.objetivo, "valor_comparables": val_comp.valor,
                               "comparables": [d.ticker for d in comparables],
                               "valor_dcf_malo": float(escenarios.loc["Malo", "Valor estimado"]),
                               "valor_dcf_bueno": float(escenarios.loc["Bueno", "Valor estimado"]),
                               "crecimiento_implicito": crec_implicito if np.isfinite(crec_implicito) else None,
                               "beta": v_beta, **vars(sup)})
    try:
        ALMACEN.guardar(registro)
        versiones_guardadas.clear()
        tickers_guardados.clear()
        g2.success(f"Guardado ({registro['fecha']}). Lo tienes en la pestaña Historial.")
    except Exception as e:
        g2.error(f"No se ha podido guardar: {e}")
if not ALMACEN.persistente:
    g2.caption("⚠️ Sin repositorio de datos configurado: lo guardado se pierde cuando la app se reinicia.")

tab_cuanti, tab_val, tab_tec, tab_graf, tab_cuali, tab_comp, tab_hist, tab_datos = st.tabs(
    ["Cuantitativo", "Precio objetivo", "Análisis técnico", "Gráficos", "Cualitativo", "Competidores", "Historial", "Datos"])

# ---------------------------------------------------------------------------
# Cuantitativo
# ---------------------------------------------------------------------------
with tab_cuanti:
    tabla = pd.DataFrame([{
        "": ICONOS[r.estado], "N.º": r.punto, "Ratio": r.nombre, "Valor": r.valor,
        "Ideal": r.ideal, "Comentario": r.comentario, "_estado": r.estado,
    } for r in resultados])

    filtro = st.radio("Mostrar", ["Todos", "No cumple", "A vigilar", "Cumple"], horizontal=True)
    mapa = {"No cumple": "mal", "A vigilar": "aviso", "Cumple": "ok"}
    if filtro != "Todos":
        tabla = tabla[tabla["_estado"] == mapa[filtro]]

    def _colorear(fila):
        return [f"background-color: {COLORES[fila['_estado']]}"] * len(fila)

    estilo = tabla.style.apply(_colorear, axis=1).hide(axis="index")
    st.dataframe(estilo, use_container_width=True, hide_index=True,
                 column_config={"_estado": None, "Comentario": st.column_config.TextColumn(width="large")},
                 height=min(38 * (len(tabla) + 1), 1200))
    st.caption("Los datos son anuales (último ejercicio cerrado) salvo el precio. El WACC es una estimación: "
               "ajusta los parámetros en la barra lateral. Herramienta de apoyo, no es una recomendación de inversión.")

# ---------------------------------------------------------------------------
# Precio objetivo
# ---------------------------------------------------------------------------
with tab_val:
    st.write("Precio máximo al que comprar según cada método: el valor estimado de la acción menos tu margen "
             "de seguridad. Cambia los supuestos y se recalcula todo, también lo de la cabecera.")
    e1, e2, e3 = st.columns(3)
    e4, e5, e6 = st.columns(3)
    e1.number_input("Margen de seguridad (%)", 0, 60, step=5, key=k_marg,
                    help="Cuánto por debajo del valor estimado quieres comprar.")
    e2.number_input(f"Flujo de partida (M {divisa_ctas})", step=100.0, format="%.1f", key=k_fcf,
                    help="FCF antes de intereses (la deuda se resta después) y con la retribución en acciones como "
                         "gasto. Automático: ventas del último año × margen conjunto de los últimos 5 años, para no "
                         "partir de un año anormal. Solo se usa en flujos descontados.")
    e3.number_input("Crecimiento, años 1-5 (%)", -20.0, 40.0, step=0.5, format="%.1f", key=k_crec,
                    help="Automático: crecimiento anual de las ventas en los últimos 5 años, entre −5 % y 12 %. "
                         "Del año 6 al 10 baja poco a poco hasta el perpetuo.")
    e4.number_input("Beta", 0.0, 3.0, step=0.05, format="%.2f", key=k_beta,
                    help="Riesgo de la empresa frente al mercado (1 = el mismo). La automática suele calcularse con "
                         "cotizaciones pasadas y cambia mucho: pon la que veas razonable, por ejemplo 0,7 para un "
                         "negocio muy predecible y 1,5 para uno muy incierto. Si la cambias, se recalcula la tasa.")
    e5.number_input("Tasa de descuento (%)", 3.0, 25.0, step=0.1, format="%.1f", key=k_tasa,
                    help="Automático: el WACC con la beta de al lado, con un mínimo del 7 %.")
    e6.number_input("Crecimiento perpetuo (%)", 0.0, 4.0, step=0.1, format="%.1f", key=k_perp,
                    help="Lo que crecería para siempre a partir del año 10. Lo prudente es un 2-3 %.")
    ultimo_fcf = datos.anual["fcf"].dropna()
    if not ultimo_fcf.empty:
        fl = vl.flujo_empresa(datos.anual).loc[ultimo_fcf.index[-1]]
        st.caption(f"Último ejercicio: FCF publicado {fmt_millones(fl['fcf'], divisa_ctas)}, intereses netos de "
                   f"impuestos {fmt_millones(fl['intereses'], divisa_ctas)}, retribución en acciones "
                   f"{fmt_millones(fl['acciones'], divisa_ctas)} → flujo {fmt_millones(fl['flujo'], divisa_ctas)}. "
                   f"Precio actual: {fmt_precio(datos.precio, divisa)}.")
    if not vl.BETAS_HABITUALES[0] <= v_beta <= vl.BETAS_HABITUALES[1]:
        st.warning(f"La beta ({fmt_precio(v_beta)}) está fuera de lo habitual (0,7 a 1,5) y distorsiona la tasa de descuento. "
                   "Valora poner una que encaje con el riesgo que ves en el negocio.")

    if not vl.es_financiera(datos) and vl.supuestos_dudosos(datos.anual):
        st.warning("El flujo de caja ha sido muy irregular o las ventas han bajado, así que los supuestos automáticos "
                   "son poco fiables, sobre todo en flujos descontados. Pon un FCF de partida y un crecimiento que "
                   "veas normales para esta empresa.")

    v1, v2 = st.columns(2)
    with v1:
        st.subheader("Por múltiplos")
        if val_mult.motivo:
            st.info(val_mult.motivo)
        if not val_mult.detalle.empty:
            st.dataframe(val_mult.detalle.style.format({
                "Mediana histórica": "{:.1f}x", "Valor por acción": lambda x: fmt_precio(x, divisa)}),
                use_container_width=True)
        if pd.notna(val_mult.valor):
            st.markdown(f"Valor estimado (mediana de los métodos): **{fmt_precio(val_mult.valor, divisa)}**  \n"
                        f"Con un margen del {v_marg} %: **{fmt_precio(val_mult.objetivo, divisa)}**")
        st.caption("Supone que la acción vuelve a cotizar a la mediana de sus propios múltiplos. Si el mercado la ha "
                   "tenido cara durante años, este precio también saldrá alto.")
    with v2:
        st.subheader("Por flujos descontados")
        if val_dcf.motivo:
            st.info(val_dcf.motivo)
        if val_dcf.extra:
            x = val_dcf.extra
            st.dataframe(pd.DataFrame({"Importe": {
                "Flujos de los próximos 10 años": fmt_millones(x["negocio"] - x["terminal"], divisa_ctas),
                "Valor terminal (del año 11 en adelante)": fmt_millones(x["terminal"], divisa_ctas),
                "+ Caja e inversiones a corto y largo plazo": fmt_millones(x["caja"], divisa_ctas),
                "− Deuda total": fmt_millones(x["deuda"], divisa_ctas)}}), use_container_width=True)
        if pd.notna(val_dcf.valor):
            st.markdown(f"Valor estimado: **{fmt_precio(val_dcf.valor, divisa)}**  \n"
                        f"Con un margen del {v_marg} %: **{fmt_precio(val_dcf.objetivo, divisa)}**")
            st.caption(f"El valor terminal supone el {fmt_pct(val_dcf.extra['peso_terminal'], 0)} del negocio: cuanto "
                       "más alto, más depende el resultado de un futuro muy lejano.")

    st.subheader("Por comparables")
    if not lista_comp:
        st.info("Escribe al menos 2 competidores en la barra lateral para calcular este precio.")
    else:
        if comp_sin_datos:
            st.warning(f"Sin datos para {', '.join(comp_sin_datos)}.")
        if val_comp.motivo:
            st.info(val_comp.motivo)
        if comparables:
            tabla_c = pd.concat([vl.tabla_comparables([datos]), vl.tabla_comparables(comparables)])
            st.dataframe(tabla_c.style.format({
                "Crecimiento ventas 5a": lambda x_: fmt_pct(x_, 1), "PER": "{:.1f}x", "EV/EBITDA": "{:.1f}x",
                "EV/FCF": "{:.1f}x"}, na_rep="—"), use_container_width=True)
        if not val_comp.detalle.empty:
            st.dataframe(val_comp.detalle.style.format({
                "Mediana comparables": "{:.1f}x", "Valor por acción": lambda x_: fmt_precio(x_, divisa)}),
                use_container_width=True)
        if pd.notna(val_comp.valor):
            st.markdown(f"Valor estimado (mediana de los métodos): **{fmt_precio(val_comp.valor, divisa)}**  \n"
                        f"Con un margen del {v_marg} %: **{fmt_precio(val_comp.objetivo, divisa)}**")
        st.caption(f"La primera fila es {datos.nombre}, que no entra en la mediana. Elige empresas con un crecimiento "
                   "parecido: si crecen mucho más o mucho menos, sus múltiplos no son comparables. El crecimiento es el "
                   "pasado, no el esperado. Si todo el sector está caro, este precio también saldrá alto.")

    if pd.notna(val_dcf.valor):
        st.markdown("**¿Qué crecimiento descuenta el precio actual?**")
        if np.isfinite(crec_implicito):
            st.write(f"Para valer hoy {fmt_precio(datos.precio, divisa)}, el flujo tendría que crecer un "
                     f"**{fmt_pct(crec_implicito, 1)} anual** los próximos 5 años y después ir bajando hasta el perpetuo. "
                     f"Tu supuesto es {fmt_pct(sup.crecimiento, 1)}. ¿Te parece creíble?")
        elif not np.isnan(crec_implicito):
            lim = vl.RANGO_IMPLICITO[1 if crec_implicito > 0 else 0]
            st.write(f"Ni creciendo un {fmt_pct(lim, 0)} anual durante 5 años se llega al precio actual."
                     if crec_implicito > 0 else
                     f"El precio actual queda por debajo del valor incluso si el flujo cae un {fmt_pct(-lim, 0)} anual "
                     "durante 5 años. Comprueba que los datos sean correctos.")
        st.markdown("**Escenarios**")
        st.dataframe(escenarios.style.format({
            "Crecimiento": lambda x_: fmt_pct(x_, 1), "Tasa": lambda x_: fmt_pct(x_, 1),
            "Valor estimado": lambda x_: fmt_precio(x_, divisa),
            "Precio objetivo": lambda x_: fmt_precio(x_, divisa)}), use_container_width=True)
        st.caption("Malo: 3 puntos menos de crecimiento y 1 más de tasa. Bueno: al revés. Si la conclusión cambia de un "
                   "escenario a otro, el método no te está dando una respuesta clara.")
        st.markdown("**Cómo cambia el precio objetivo por flujos descontados**")
        sens = vl.sensibilidad_dcf(datos, sup)
        sens.index = [f"Tasa {fmt_pct(i, 1)}" for i in sens.index]
        sens.columns = [f"Crecimiento {fmt_pct(c_, 1)}" for c_ in sens.columns]
        st.dataframe(sens.map(lambda x_: fmt_precio(x_, divisa)), use_container_width=True)
        with st.expander("Flujos previstos año a año"):
            st.dataframe(val_dcf.detalle.style.format({
                "Crecimiento": "{:.1%}", "FCF previsto": lambda x_: fmt_millones(x_, divisa_ctas),
                "FCF descontado": lambda x_: fmt_millones(x_, divisa_ctas)}), use_container_width=True)
    st.caption("Son estimaciones que dependen mucho de los supuestos, no una recomendación de inversión.")

# ---------------------------------------------------------------------------
# Análisis técnico
# ---------------------------------------------------------------------------
def _rango(z: tec.Zona) -> str:
    return f"{fmt_precio(z.minimo)} – {fmt_precio(z.maximo, divisa)}"


def _tarjeta_zona(col_, titulo: str, lista: list[tec.Zona], precio: float, vacio: str) -> None:
    if not lista:
        col_.metric(titulo, "—")
        col_.caption(vacio)
        return
    z = lista[0]
    dist = z.centro / precio - 1
    col_.metric(titulo, fmt_precio(z.centro, divisa))
    col_.caption(("El precio ya está dentro de la zona" if z.contiene(precio) else
                  f"Un {fmt_pct(abs(dist), 1)} por {'debajo' if dist < 0 else 'encima'} del precio")
                 + f" ({_rango(z)}). Se ha girado ahí {z.veces} veces.")


with tab_tec:
    tc = tec.analizar(datos.precios, datos.precio)
    if pd.isna(tc.precio):
        st.info("No hay precios para hacer este análisis.")
    else:
        st.write("Dónde está el precio respecto a su pasado reciente. Es independiente del precio objetivo.")
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Precio actual", fmt_precio(tc.precio, divisa))
        t2.metric("Tendencia", tc.tendencia.capitalize() if tc.tendencia else "—")
        if tc.tendencia:
            t2.caption(f"El precio está por {'encima' if tc.precio > tc.media.iloc[-1] else 'debajo'} de su media de "
                       f"200 sesiones ({fmt_precio(tc.media.iloc[-1], divisa)}), que "
                       f"{'sube' if tc.media_sube else 'baja'}.")
        else:
            t2.caption("Hace falta casi un año de cotización para calcularla.")
        _tarjeta_zona(t3, "Suelo más cercano (soporte)", tc.soportes, tc.precio,
                      "No hay ninguno claro por debajo en los últimos 2 años.")
        _tarjeta_zona(t4, "Techo más cercano (resistencia)", tc.resistencias, tc.precio,
                      "No hay ninguno claro por encima en los últimos 2 años.")

        pt = datos.precios.dropna().iloc[-tec.SESIONES_ZONAS:]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=pt.index, y=pt.values, name="Precio", line=dict(color="#257de0", width=2)))
        mt = tc.media.reindex(pt.index).dropna()
        if not mt.empty:
            fig.add_trace(go.Scatter(x=mt.index, y=mt.values, name="Media de 200 sesiones",
                                     line=dict(color="#f47230", width=2)))
        for nombre, lista, color in [("Suelo", tc.soportes[:2], "#008a17"), ("Techo", tc.resistencias[:2], "#dc3c3d")]:
            for i, z in enumerate(lista, 1):
                fig.add_hrect(y0=z.minimo, y1=z.maximo, fillcolor=color, opacity=0.17, line=dict(color=color, width=1),
                              layer="below")
                fig.add_annotation(x=1.01, xref="paper", xanchor="left", y=z.centro, text=f"{nombre} {i}",
                                   showarrow=False)
            if lista:
                giros = pd.concat([z.giros for z in lista])
                fig.add_trace(go.Scatter(x=giros.index, y=giros.values, name=f"Giros en {nombre.lower()}",
                                         mode="markers", marker=dict(color=color, size=9, line=dict(color="white", width=2))))
        fig.update_layout(height=460, hovermode="x unified", legend=dict(orientation="h"),
                          margin=dict(t=10, b=10, r=70), yaxis_title=divisa)
        fig.update_xaxes(tickformat="%m/%Y", hoverformat="%d/%m/%Y")
        fig.update_yaxes(hoverformat=".2f")
        st.plotly_chart(fig, use_container_width=True)
        st.warning("**Esto describe el pasado, no predice el futuro.** Ni los suelos y techos ni la media de 200 "
                   "sesiones dicen si la acción va a subir o bajar: el precio los atraviesa a menudo, y la media "
                   "reacciona tarde porque resume los últimos 10 meses. Úsalos como referencia, no como señal de "
                   "compra o venta.")
        with st.expander("¿Cómo se lee?"):
            st.markdown(
                "- **Suelo (soporte), en verde:** zona donde la acción dejó de caer y rebotó al menos 2 veces.\n"
                "- **Techo (resistencia), en rojo:** zona donde dejó de subir al menos 2 veces.\n"
                "- **Media de 200 sesiones, en naranja:** el precio medio de los últimos 10 meses, más o menos. Si el "
                "precio está por encima y la media sube, la tendencia es alcista; si está por debajo y la media baja, "
                "bajista. En los demás casos no hay una dirección clara.\n"
                "- Las zonas se calculan con los cierres de los últimos 2 años. Se dibujan las 2 más cercanas de cada tipo.")

# ---------------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------------
with tab_graf:
    df = datos.anual
    hist = rt.historico_multiplos(datos)

    # 7. Precio vs BPA
    st.subheader("7 · Precio frente a BPA")
    per_med = hist["PER"].median() if not hist.empty else np.nan
    p = datos.precios_cuentas
    if not p.empty and df["eps_diluted"].notna().any():
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=p.index, y=p.values, name="Precio", line=dict(color="#1f77b4")))
        eps = df["eps_diluted"].dropna()
        fechas = rt.fechas_cierre(datos).loc[eps.index].values
        if pd.notna(per_med):
            fig.add_trace(go.Scatter(x=fechas, y=eps.values * per_med, name=f"BPA × PER mediano ({per_med:.1f}x)",
                                     mode="lines+markers", line=dict(color="#2ca02c", shape="hv")))
        fig.add_trace(go.Scatter(x=fechas, y=eps.values * per_m, name=f"BPA × PER mercado ({per_m:.0f}x)",
                                 mode="lines", line=dict(color="#ff7f0e", dash="dot", shape="hv")))
        fig.update_layout(height=420, hovermode="x unified", legend=dict(orientation="h"),
                          margin=dict(t=10, b=10), yaxis_title=divisa_ctas)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Cuando el precio (azul) queda muy por debajo de la línea de BPA (verde), puede haber oportunidad.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("1 · Magnitudes principales")
        fig = go.Figure()
        for c_, n_ in [("revenue", "Ventas"), ("operating_income", "Operating income"), ("net_income", "Beneficio neto"),
                       ("fcf", "FCF")]:
            fig.add_trace(go.Bar(x=df.index, y=df[c_] / 1e6, name=n_))
        fig.update_layout(height=380, barmode="group", legend=dict(orientation="h"), margin=dict(t=10, b=10),
                          yaxis_title=f"M {divisa_ctas}")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("3 · Márgenes y rentabilidad")
        roic = rt.roic_serie(df)
        fig = go.Figure()
        for serie, n_ in [(df["operating_income"] / df["revenue"], "Margen operativo"),
                          (df["net_income"] / df["revenue"], "Margen neto"),
                          (rt.roe_serie(df), "ROE"), (roic, "ROIC")]:
            fig.add_trace(go.Scatter(x=df.index, y=serie * 100, name=n_, mode="lines+markers"))
        fig.add_hline(y=15, line_dash="dot", line_color="grey", annotation_text="15 %")
        fig.update_layout(height=380, legend=dict(orientation="h"), margin=dict(t=10, b=10), yaxis_title="%")
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("2 · Acciones diluidas")
        fig = go.Figure(go.Bar(x=df.index, y=df["shares_diluted"] / 1e6, marker_color="#9467bd"))
        fig.update_layout(height=320, margin=dict(t=10, b=10), yaxis_title="Millones")
        st.plotly_chart(fig, use_container_width=True)
    with col4:
        st.subheader("6 · PER y EV/EBITDA históricos")
        if not hist.empty:
            fig = go.Figure()
            for m in ("PER", "EV/EBITDA", "EV/FCF"):
                fig.add_trace(go.Scatter(x=hist.index, y=hist[m], name=m, mode="lines+markers"))
            fig.update_layout(height=320, legend=dict(orientation="h"), margin=dict(t=10, b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption("Sin histórico de precios suficiente.")

# ---------------------------------------------------------------------------
# Cualitativo
# ---------------------------------------------------------------------------
with tab_cuali:
    lista_ia = st.session_state[CLAVE_LISTA_IA]

    # Recuperar lo guardado (antes de dibujar la checklist)
    versiones = versiones_guardadas(ticker)
    if versiones:
        r1, r2 = st.columns([2, 3])
        if r1.button("📂 Recuperar mi último análisis guardado", use_container_width=True,
                     help="Carga tus valoraciones, notas y análisis de IA de la última vez (sin volver a pagar la IA)."):
            try:
                reg = registro_guardado(ticker, versiones[0])
                poner_checklist(ticker, reg.get("notas", {}), reg.get("valoraciones", {}))
                ia_g = reg.get("ia") or []
                st.session_state[CLAVE_LISTA_IA] = [ia_g] if isinstance(ia_g, dict) and ia_g else list(ia_g)
                lista_ia = st.session_state[CLAVE_LISTA_IA]
                r2.success(f"Recuperado el análisis del {reg['fecha']}.")
            except Exception as e:
                r2.error(f"No se ha podido recuperar: {e}")
        else:
            r2.caption(f"Tienes {len(versiones)} análisis guardado(s) de esta empresa.")

    st.subheader("Datos de la empresa")
    a, b = st.columns([3, 2])
    with a:
        st.markdown("**1. Modelo de negocio**")
        st.write(datos.perfil.get("descripcion") or "Sin descripción.")
        st.markdown(f"**Ciclicidad (dato):** {cual.ciclicidad(datos)}")
        rnd = (datos.anual["rnd"] / datos.anual["revenue"]).dropna()
        if not rnd.empty:
            st.markdown("**Gasto en I+D / ventas:** " + " · ".join(f"{i}: {v * 100:.1f} %" for i, v in rnd.iloc[-5:].items()))
    with b:
        st.markdown("**4. Equipo directivo · skin in the game**")
        pi = datos.accionistas.get("pct_insiders")
        pinst = datos.accionistas.get("pct_instituciones")
        est_sk, txt_sk = cual.valoracion_skin_in_the_game(pi)
        m1, m2 = st.columns(2)
        m1.metric("% en manos de insiders", f"{pi * 100:.2f} %" if pi is not None else "—")
        m2.metric("% instituciones", f"{pinst * 100:.1f} %" if pinst is not None else "—")
        st.markdown(f"{ICONOS[est_sk]} {txt_sk}")
        if pinst is not None and pi is not None:
            st.caption(f"Retail y otros ≈ {max(0.0, 1 - pi - pinst) * 100:.1f} % (estimación).")

        ins = cual.resumen_insiders(datos)
        st.markdown("**Compras y ventas de insiders (12 meses)**")
        if ins["hay_datos"]:
            i1, i2 = st.columns(2)
            i1.metric("Compras", ins["compras"], help=f"{ins['acc_compradas']:,.0f} acciones")
            i2.metric("Ventas", ins["ventas"], help=f"{ins['acc_vendidas']:,.0f} acciones")
            if ins["ventas"] > 0 and ins["compras"] == 0:
                st.markdown("🟡 Solo ventas. Revisa si son planes programados (10b5-1) o ventas para impuestos.")
            elif ins["compras"] > ins["ventas"]:
                st.markdown("✅ Predominan las compras: señal de confianza de los directivos.")
        else:
            st.caption("Sin datos de operaciones de insiders para este ticker.")

    # 4. Equipo directivo: acciones de cada directivo y sueldos frente a ingresos
    d1, d2 = st.columns([3, 2])
    with d1:
        st.markdown("**4. Número de acciones de los directivos**")
        acc_dir = cual.acciones_directivos(datos)
        if not acc_dir.empty:
            vista = pd.DataFrame({"Nombre": acc_dir.get("Nombre"), "Cargo": acc_dir.get("Cargo")})
            for col_ in ("Acciones directas", "Acciones indirectas", "Acciones totales"):
                if col_ in acc_dir:
                    vista[col_] = acc_dir[col_].map(fmt_entero)
            if "% del capital" in acc_dir:
                vista["% del capital"] = acc_dir["% del capital"].map(lambda x: fmt_pct(x, 3))
            if "Valor aprox." in acc_dir:
                vista["Valor aprox."] = acc_dir["Valor aprox."].map(lambda x: fmt_importe(x, divisa))
            st.dataframe(vista.head(15), use_container_width=True, hide_index=True)
            total_acc = acc_dir["Acciones totales"].sum()
            texto_tot = f"Entre todos: {fmt_entero(total_acc)} acciones"
            if "% del capital" in acc_dir:
                texto_tot += f" ({fmt_pct(acc_dir['% del capital'].sum(), 2)} del capital)"
            if "Valor aprox." in acc_dir:
                texto_tot += f", unos {fmt_importe(acc_dir['Valor aprox.'].sum(), divisa)}"
            st.caption(texto_tot + ". Fuente: Yahoo Finance (últimas declaraciones de cada directivo).")
        else:
            st.caption("Sin datos de acciones por directivo para este ticker "
                       "(Yahoo Finance solo los da, sobre todo, para empresas de EE. UU.).")
    with d2:
        st.markdown("**4. Sueldo de los directivos frente a los ingresos**")
        ret = cual.retribucion_directivos(datos)
        if ret["hay_datos"]:
            s1, s2, s3 = st.columns(3)
            s1.metric("Sueldos (total)", fmt_importe(ret["total"], divisa_ctas),
                      help=f"Suma de los {ret['n']} directivos con dato de retribución.")
            s2.metric("% de los ingresos", fmt_pct(ret["pct_ventas"], 3))
            s3.metric("% del beneficio", fmt_pct(ret["pct_beneficio"], 2))
            st.markdown(f"{ICONOS[ret['estado']]} {ret['texto']}")
            st.caption("Referencia: hasta 0,5 % de las ventas razonable · 0,5-2 % algo alto · más del 2 % exagerado.")
            if ret["divisa_distinta"]:
                st.caption("⚠️ Los sueldos vienen en otra divisa que las cuentas: el porcentaje es aproximado.")
        else:
            st.caption("Sin datos de retribución de los directivos para este ticker.")
        st.caption("La trayectoria previa del CEO y del CFO la analiza la IA: marca «4. Equipo directivo» "
                   "más abajo con «Buscar en internet» activado.")

    if not datos.directivos.empty:
        with st.expander("Directivos y retribución"):
            st.dataframe(datos.directivos, use_container_width=True, hide_index=True)
    if not datos.insiders.empty:
        with st.expander("Operaciones de insiders (detalle)"):
            st.dataframe(datos.insiders.head(50), use_container_width=True, hide_index=True)
    if not datos.institucionales.empty:
        with st.expander("Principales accionistas institucionales"):
            st.dataframe(datos.institucionales, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------ IA
    st.divider()
    st.subheader("Análisis con IA")
    if CLAVE_IA:
        st.caption("Elige solo lo que te interesa de esta empresa: pagas únicamente por lo que se analiza.")
        seleccion: dict[str, list[str]] = {}
        bloques_ia = list(cual.CHECKLIST.items()) + [(cual.NOTICIAS, [])]
        cols_sel = st.columns(2)
        for i, (bloque, items) in enumerate(bloques_ia):
            with cols_sel[i % 2]:
                if st.checkbox(bloque, key=f"ia_sel_{ticker}_{bloque}"):
                    if items:
                        crit = st.multiselect("Criterios (vacío = visión general del bloque)", items,
                                              key=f"ia_crit_{ticker}_{bloque}", label_visibility="collapsed",
                                              placeholder="Todos (resumen del bloque) o elige criterios")
                    else:
                        crit = []
                    seleccion[bloque] = crit

        o1, o2, o3 = st.columns([2, 2, 1])
        nombre_modelo = o1.radio("Modelo", list(MODELOS_IA), horizontal=True)
        modelo = MODELOS_IA[nombre_modelo]
        util = cual.busqueda_util(seleccion)
        buscar = o2.toggle("Buscar en internet", value=util, disabled=not util,
                           help="Solo tiene sentido para entorno macro y micro, equipo directivo y noticias. "
                                "Cada búsqueda cuesta 0,01 $ más el texto que devuelve.")
        max_b = o3.number_input("Máx. búsquedas", 1, 10, 3, disabled=not (buscar and util))

        if seleccion:
            est = cual.estimar_coste(seleccion, modelo, buscar, int(max_b))
            st.markdown(f"**Coste estimado: ≈ {est:.3f} $** ({est * 100:.1f} céntimos)")
        if st.button("Analizar con IA", type="primary", disabled=not seleccion) and seleccion:
            with st.spinner("Analizando… (puede tardar un minuto)"):
                resultado_ia = None
                try:
                    resultado_ia = cual.analisis_ia(datos, resultados, leer_checklist(ticker)[0], CLAVE_IA,
                                                    seleccion, modelo, buscar=buscar, max_busquedas=int(max_b))
                except Exception as e:
                    if buscar:
                        st.warning("La búsqueda web ha fallado (puede que no esté activada en tu cuenta de Anthropic). "
                                   f"Se repite sin búsqueda. Detalle: {e}")
                        try:
                            resultado_ia = cual.analisis_ia(datos, resultados, leer_checklist(ticker)[0], CLAVE_IA,
                                                            seleccion, modelo, buscar=False)
                        except Exception as e2:
                            st.error(f"No se ha podido generar el análisis: {e2}")
                    else:
                        st.error(f"No se ha podido generar el análisis: {e}")
                if resultado_ia and resultado_ia.get("texto"):
                    lista_ia.insert(0, resultado_ia)
                elif resultado_ia:
                    st.error("La IA ha devuelto una respuesta vacía. Vuelve a intentarlo o elige menos criterios.")

        if lista_ia:
            total = sum(x.get("coste", 0) for x in lista_ia)
            st.caption(f"{len(lista_ia)} análisis de IA para esta empresa · gasto acumulado ≈ {total:.3f} $. "
                       "Pulsa «💾 Guardar análisis» arriba para no perderlos.")
        for i, ia in enumerate(list(lista_ia)):
            titulo = " · ".join(ia.get("seleccion", {}).keys()) or "Análisis"
            with st.expander(f"{ia.get('fecha', '')} — {titulo}", expanded=(i == 0)):
                st.markdown(ia.get("texto", ""))
                if ia.get("fuentes"):
                    st.markdown("**Fuentes**")
                    for t_, u_ in ia["fuentes"]:
                        st.markdown(f"- [{t_}]({u_})")
                st.caption(f"{ia.get('modelo', '')} · {ia.get('busquedas', 0)} búsquedas · "
                           f"coste ≈ {ia.get('coste', 0):.3f} $")
                if st.button("🗑️ Quitar", key=f"del_ia_{ticker}_{i}_{ia.get('fecha', '')}"):
                    lista_ia.remove(ia)
                    st.rerun()
    else:
        st.caption("Opcional: añade `ANTHROPIC_API_KEY` en los secretos de Streamlit para que la IA analice "
                   "los bloques que elijas de tu tabla.")

    # ------------------------------------------------------------------ Checklist
    st.divider()
    st.subheader("Tu checklist")
    st.caption("Valora cada punto y añade notas. Pulsa «💾 Guardar análisis» arriba para conservarlo.")
    for bloque, items in cual.CHECKLIST.items():
        with st.expander(bloque):
            for it in items:
                k = f"{bloque}|{it}"
                kv, kn = _k_valor(ticker, k), _k_nota(ticker, k)
                st.session_state.setdefault(kv, "—")
                st.session_state.setdefault(kn, "")
                c1, c2 = st.columns([2, 3])
                c1.selectbox(it, OPCIONES_CHECK, key=kv)
                c2.text_input("Notas", key=kn, label_visibility="hidden")

    notas_e, val_e = leer_checklist(ticker)
    informe = cual.exportar_markdown(datos, resultados, notas_e, val_e, texto_ia_completo(lista_ia),
                                     "\n".join(f"- **{m}**: " + (
                                         f"{fmt_precio(v.objetivo, divisa)} (valor estimado {fmt_precio(v.valor, divisa)}, "
                                         f"margen de seguridad {v_marg} %)" if pd.notna(v.objetivo) else v.motivo)
                                         for m, v in METODOS))
    st.download_button("⬇️ Descargar informe (Markdown)", informe, file_name=f"analisis_{ticker}.md",
                       mime="text/markdown")

# ---------------------------------------------------------------------------
# Competidores
# ---------------------------------------------------------------------------
with tab_comp:
    if not lista_comp:
        st.info("Escribe los tickers de los competidores en la barra lateral para comparar márgenes, "
                "rentabilidad, deuda y múltiplos (puntos 3, 13 y entorno micro).")
    else:
        filas = [rt.tabla_comparativa(datos)]
        for t in comp_sin_datos:
            st.warning(f"Sin datos para {t}.")
        filas += [rt.tabla_comparativa(d) for d in comparables]
        comp = pd.DataFrame(filas).set_index("Empresa")
        pct = ["CAGR ventas 5a", "Margen operativo", "Margen neto", "ROE", "ROIC", "I+D / ventas"]
        formato = {c_: "{:.1%}" for c_ in pct}
        formato.update({"Ventas (M)": "{:,.0f}", "Deuda neta/EBITDA": "{:.2f}",
                        "PER": "{:.1f}x", "EV/EBITDA": "{:.1f}x", "EV/FCF": "{:.1f}x"})
        st.dataframe(comp.style.format(formato, na_rep="—"), use_container_width=True)
        st.caption("Datos del último ejercicio de cada empresa. Las ventas están en la divisa de cada una.")

# ---------------------------------------------------------------------------
# Historial
# ---------------------------------------------------------------------------
RANGO = {"mal": 0, "aviso": 1, "ok": 2, "info": None}

with tab_hist:
    st.caption(ALMACEN.comprobar() if ALMACEN.persistente else
               "⚠️ Guardado temporal: configura GITHUB_TOKEN y GITHUB_REPO_DATOS para conservar el historial.")
    todos = tickers_guardados()
    if not todos:
        st.info("Aún no has guardado ningún análisis. Pulsa «💾 Guardar análisis» arriba.")
    else:
        tk_h = st.selectbox("Empresa", todos, index=todos.index(ticker) if ticker in todos else 0)
        vers = versiones_guardadas(tk_h)[:15]
        regs = []
        for v in vers:
            try:
                regs.append(registro_guardado(tk_h, v))
            except Exception:
                pass
        if not regs:
            st.warning("No se han podido leer los análisis guardados.")
        else:
            # Evolución
            st.markdown("**Evolución**")
            filas = []
            for r_ in regs:
                m_ = r_.get("metricas", {})
                rs = r_.get("resumen", {})
                filas.append({
                    "Fecha": r_["fecha"], "Precio": r_.get("precio"),
                    "Objetivo múltiplos": (r_.get("valoracion") or {}).get("objetivo_multiplos"),
                    "Objetivo comparables": (r_.get("valoracion") or {}).get("objetivo_comparables"),
                    "Objetivo flujos": (r_.get("valoracion") or {}).get("objetivo_dcf"),
                    "Puntuación": (rs.get("puntuacion") or 0) * 100 if rs.get("puntuacion") is not None else None,
                    "✅": rs.get("ok"), "🟡": rs.get("aviso"), "❌": rs.get("mal"),
                    "PER": m_.get("PER"), "EV/EBITDA": m_.get("EV/EBITDA"), "ROIC": m_.get("ROIC"),
                    "Margen neto": m_.get("Margen neto"), "Deuda neta/EBITDA": m_.get("Deuda neta/EBITDA"),
                    "IA": len(r_.get("ia") or []) if isinstance(r_.get("ia"), list) else int(bool(r_.get("ia"))),
                })
            evo = pd.DataFrame(filas).set_index("Fecha")
            st.dataframe(evo.style.format({"Precio": "{:,.2f}", "Objetivo múltiplos": "{:,.2f}",
                                           "Objetivo comparables": "{:,.2f}",
                                           "Objetivo flujos": "{:,.2f}", "Puntuación": "{:.0f}", "PER": "{:.1f}x",
                                           "EV/EBITDA": "{:.1f}x", "ROIC": "{:.1%}", "Margen neto": "{:.1%}",
                                           "Deuda neta/EBITDA": "{:.2f}"}, na_rep="—"),
                         use_container_width=True)

            # Comparar dos fechas
            fechas_h = [r_["fecha"] for r_ in regs]
            if len(regs) >= 2:
                st.markdown("**Comparar dos análisis**")
                x1, x2 = st.columns(2)
                fa = x1.selectbox("Antes", fechas_h, index=len(fechas_h) - 1)
                fb = x2.selectbox("Después", fechas_h, index=0)
                ra_ = next(r_ for r_ in regs if r_["fecha"] == fa)
                rb_ = next(r_ for r_ in regs if r_["fecha"] == fb)
                mapa_a = {(x["punto"], x["nombre"]): x for x in ra_.get("resultados", [])}
                comp_f = []
                for x in rb_.get("resultados", []):
                    y = mapa_a.get((x["punto"], x["nombre"]))
                    ea, eb = (RANGO.get(y["estado"]) if y else None), RANGO.get(x["estado"])
                    if ea is None or eb is None:
                        cambio = ""
                    else:
                        cambio = "⬆️ mejora" if eb > ea else ("⬇️ empeora" if eb < ea else "=")
                    comp_f.append({"N.º": x["punto"], "Ratio": x["nombre"],
                                   f"Antes ({fa[:10]})": (ICONOS[y["estado"]] + " " + y["valor"]) if y else "—",
                                   f"Después ({fb[:10]})": ICONOS[x["estado"]] + " " + x["valor"],
                                   "Cambio": cambio})
                comp_df = pd.DataFrame(comp_f)
                solo_cambios = st.toggle("Ver solo lo que ha cambiado de estado", value=False)
                if solo_cambios:
                    comp_df = comp_df[comp_df["Cambio"].isin(["⬆️ mejora", "⬇️ empeora"])]
                st.dataframe(comp_df, use_container_width=True, hide_index=True)

            # Ver un análisis concreto
            st.markdown("**Ver un análisis guardado**")
            fv = st.selectbox("Fecha", fechas_h, key="hist_ver")
            rv = next(r_ for r_ in regs if r_["fecha"] == fv)
            vals = {k: v for k, v in (rv.get("valoraciones") or {}).items()}
            notas_v = rv.get("notas") or {}
            if vals or notas_v:
                with st.expander("Checklist y notas"):
                    for k in sorted(set(vals) | set(notas_v)):
                        bloque, it = k.split("|", 1)
                        st.markdown(f"- **{it}** ({bloque}): {vals.get(k, '—')}"
                                    + (f" — {notas_v[k]}" if notas_v.get(k) else ""))
            ia_v = rv.get("ia") or []
            ia_v = [ia_v] if isinstance(ia_v, dict) else ia_v
            for ia in ia_v:
                with st.expander(f"IA · {ia.get('fecha', '')} — {' · '.join(ia.get('seleccion', {}).keys())}"):
                    st.markdown(ia.get("texto", ""))
                    for t_, u_ in ia.get("fuentes") or []:
                        st.markdown(f"- [{t_}]({u_})")

# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
with tab_datos:
    st.caption(f"Fuente: {datos.fuente}. Cifras en {divisa_ctas}.")
    nombres = {
        "revenue": "Ventas", "operating_income": "Operating income", "ebit": "EBIT", "ebitda": "EBITDA",
        "net_income": "Beneficio neto", "eps_diluted": "BPA diluido", "shares_diluted": "Acciones diluidas",
        "interest_expense": "Gasto por intereses", "rnd": "I+D", "income_tax": "Impuestos",
        "pretax_income": "Beneficio antes de impuestos", "total_assets": "Activo total",
        "total_liabilities": "Pasivo total", "total_debt": "Deuda total", "cash": "Caja",
        "equity": "Patrimonio neto", "current_assets": "Activo corriente",
        "current_liabilities": "Pasivo corriente", "inventory": "Inventario",
        "non_current_assets": "Activo no corriente", "cfo": "Flujo de caja operativo",
        "capex": "Capex", "fcf": "FCF", "change_wc": "Variación circulante",
        "short_term_investments": "Inversiones a corto plazo",
        "long_term_investments": "Inversiones a largo plazo", "interest_income": "Intereses cobrados",
        "sbc": "Retribución en acciones",
    }
    st.dataframe(datos.anual.rename(columns=nombres).T.style.format("{:,.2f}", na_rep="—"),
                 use_container_width=True)
    hist = rt.historico_multiplos(datos)
    if not hist.empty:
        st.markdown("**Múltiplos a cierre de cada ejercicio**")
        st.dataframe(hist.T.style.format("{:,.2f}", na_rep="—"), use_container_width=True)
