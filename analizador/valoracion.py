"""Precios objetivo de compra: valoración por múltiplos y por descuento de flujos (DCF).

Los cálculos se hacen en la divisa de las cuentas y el resultado por acción se pasa a la
divisa en la que cotiza la empresa.

    valor estimado   = lo que valdría hoy la acción según cada método
    precio objetivo  = valor estimado x (1 - margen de seguridad)
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .datos import DatosEmpresa
from .ratios import Parametros, _cero, _div, _ultimo, cagr, historico_multiplos, multiplos_actuales, ultimos, wacc

ANIOS_DCF = 10          # años de flujos previstos
ANIOS_CRECIMIENTO = 5   # años al crecimiento inicial; después baja poco a poco hasta el perpetuo
MIN_COMPARABLES = 2     # empresas con un múltiplo válido necesarias para usarlo
MIN_ANIOS = 3           # años de histórico necesarios para fiarse de una mediana
WACC_MINIMO = 0.07      # un WACC más bajo (betas muy pequeñas) dispara el valor
DIFERENCIA_MINIMA = 0.02  # entre la tasa de descuento y el crecimiento perpetuo
LIMITES_CRECIMIENTO = (-0.05, 0.12)
BETAS_HABITUALES = (0.7, 1.5)     # según Pablo Fernández, cerca del 80 % de las que se usan
RANGO_IMPLICITO = (-0.30, 0.60)   # dónde buscar el crecimiento que descuenta el precio
# Cambio en (crecimiento, tasa) respecto a tus supuestos
ESCENARIOS = {"Malo": (-0.03, 0.01), "Base": (0.0, 0.0), "Bueno": (0.03, -0.01)}

# Actividades en las que la deuda es parte del negocio: ni el EV ni el FCF sirven para valorarlas
_FINANCIERAS = ("bank", "insurance", "mortgage")


@dataclass
class Supuestos:
    fcf_base: float       # flujo de partida del DCF (ver flujo_empresa), en la divisa de las cuentas
    crecimiento: float    # anual, primeros 5 años
    perpetuo: float = 0.025
    tasa: float = 0.09    # tasa de descuento (WACC)
    margen: float = 0.20  # margen de seguridad


@dataclass
class Valoracion:
    valor: float = np.nan     # valor estimado por acción, en la divisa de cotización
    objetivo: float = np.nan  # precio objetivo de compra (con margen de seguridad)
    motivo: str = ""          # por qué no se ha podido calcular
    detalle: pd.DataFrame = field(default_factory=pd.DataFrame)
    extra: dict = field(default_factory=dict)


def es_financiera(datos: DatosEmpresa) -> bool:
    industria = str(datos.perfil.get("industria") or "").lower()
    return any(x in industria for x in _FINANCIERAS)


def fcf_normalizado(df: pd.DataFrame) -> float:
    """Ventas del último año x margen de FCF conjunto de los últimos 5 años.

    Evita partir de un año anormal, por ejemplo uno con una inversión extraordinaria."""
    d = df[["revenue", "fcf"]].dropna().iloc[-5:]
    return _div(d["fcf"].sum(), d["revenue"].sum()) * _ultimo(df, "revenue") if not d.empty else np.nan


def flujo_empresa(df: pd.DataFrame) -> pd.DataFrame:
    """Flujo de cada año para accionistas y acreedores: el que corresponde descontar al WACC.

    El FCF publicado ya tiene pagados los intereses. Si se descuenta y después se resta la deuda,
    la deuda cuenta dos veces: hay que sumarle los intereses netos de impuestos (Fernández, IESE,
    fórmula 13). Por lo mismo se quitan los cobrados, porque la caja se suma aparte.
    La retribución en acciones se resta: no sale de la caja, pero la pagan los accionistas."""
    t = (df["income_tax"] / df["pretax_income"].where(df["pretax_income"] > 0))
    t = t.where(t.between(0, 0.4), 0.21)
    r = pd.DataFrame({
        "fcf": df["fcf"],
        "intereses": (df["interest_expense"].fillna(0) - df["interest_income"].fillna(0)) * (1 - t),
        "acciones": -df["sbc"].fillna(0).abs(),
    })
    r["flujo"] = r.sum(axis=1, skipna=False)
    return r


def flujo_normalizado(df: pd.DataFrame) -> float:
    """Como fcf_normalizado, con el flujo para accionistas y acreedores."""
    return fcf_normalizado(df.assign(fcf=flujo_empresa(df)["flujo"]))


def supuestos_dudosos(df: pd.DataFrame) -> bool:
    """True si el pasado es mala guía: FCF negativo o muy irregular, o ventas en descenso."""
    fcf = ultimos(df["fcf"], 5)
    if fcf.empty:
        return False
    return bool(fcf.min() <= 0 or fcf.max() > 2 * fcf.min() or cagr(ultimos(df["revenue"], 6)) < 0)


def supuestos_automaticos(datos: DatosEmpresa, p: Parametros, beta: float | None = None) -> Supuestos:
    df = datos.anual
    crec = cagr(ultimos(df["revenue"], 6))
    crec = 0.0 if pd.isna(crec) else float(np.clip(crec, *LIMITES_CRECIMIENTO))
    w, _ = wacc(datos, p, beta)
    w = p.tasa_libre_riesgo + p.prima_mercado if pd.isna(w) else w
    return Supuestos(fcf_base=flujo_normalizado(df), crecimiento=crec, tasa=max(w, WACC_MINIMO))


def _a_cotizacion(datos: DatosEmpresa, x: float) -> float:
    """De la divisa de las cuentas a la de cotización."""
    return x * _div(datos.precio, datos.precio_cuentas)


def _acciones(df: pd.DataFrame) -> float:
    n = _ultimo(df, "shares_diluted")
    return n if n > 0 else np.nan


def valorar_multiplos(datos: DatosEmpresa, s: Supuestos) -> Valoracion:
    """Lo que valdría la acción si cotizara a la mediana de sus propios múltiplos.

    Usa PER, EV/EBITDA y EV/FCF, y se queda con la mediana de los tres para que un
    resultado extremo no arrastre a los demás."""
    df = datos.anual
    hist = historico_multiplos(datos)
    if hist.empty:
        return Valoracion(motivo="No hay histórico de precios para calcular sus múltiplos.")
    acciones = _acciones(df)
    # La misma deuda neta que en los múltiplos históricos: la caja se resta una sola vez
    deuda_neta = _cero(_ultimo(df, "total_debt")) - _cero(_ultimo(df, "cash"))
    metodos = [("PER", _ultimo(df, "eps_diluted"))]
    if not es_financiera(datos):
        metodos += [("EV/EBITDA", _ultimo(df, "ebitda")), ("EV/FCF", fcf_normalizado(df))]

    filas = []
    for nombre, base in metodos:
        serie = hist[nombre].dropna()
        if len(serie) < MIN_ANIOS or not base > 0:
            continue
        mediana = float(serie.median())
        valor = mediana * base if nombre == "PER" else _div(mediana * base - deuda_neta, acciones)
        if pd.notna(valor):
            filas.append({"Múltiplo": nombre, "Mediana histórica": mediana, "Años": len(serie),
                          "Valor por acción": _a_cotizacion(datos, valor)})
    if not filas:
        return Valoracion(motivo=f"Hacen falta al menos {MIN_ANIOS} años con beneficios y precio.")
    detalle = pd.DataFrame(filas).set_index("Múltiplo")
    valor = float(detalle["Valor por acción"].median())
    if not valor > 0:
        return Valoracion(motivo="La deuda supera el valor estimado del negocio.", detalle=detalle)
    return Valoracion(valor, valor * (1 - s.margen), detalle=detalle)


def tabla_comparables(comparables: list[DatosEmpresa]) -> pd.DataFrame:
    """Múltiplos actuales de cada comparable y su crecimiento, para juzgar si de verdad se parecen."""
    filas = []
    for c in comparables:
        m = multiplos_actuales(c)
        filas.append({"Empresa": c.nombre, "Crecimiento ventas 5a": cagr(ultimos(c.anual["revenue"], 6)),
                      **{k: m[k] for k in ("PER", "EV/EBITDA", "EV/FCF")}})
        if es_financiera(c):
            filas[-1].update({"EV/EBITDA": np.nan, "EV/FCF": np.nan})
    return pd.DataFrame(filas).set_index("Empresa") if filas else pd.DataFrame()


def valorar_comparables(datos: DatosEmpresa, comparables: list[DatosEmpresa], s: Supuestos) -> Valoracion:
    """Lo que valdría la acción si cotizara a la mediana de los múltiplos actuales de sus comparables.

    Las cifras de la empresa son las de su último ejercicio, igual que las de los comparables."""
    if len(comparables) < MIN_COMPARABLES:
        return Valoracion(motivo=f"Hacen falta al menos {MIN_COMPARABLES} competidores con datos.")
    df = datos.anual
    tabla = tabla_comparables(comparables)
    acciones = _acciones(df)
    deuda_neta = _cero(_ultimo(df, "total_debt")) - _cero(_ultimo(df, "cash"))
    metodos = [("PER", _ultimo(df, "eps_diluted"))]
    if not es_financiera(datos):
        metodos += [("EV/EBITDA", _ultimo(df, "ebitda")), ("EV/FCF", _ultimo(df, "fcf"))]

    filas = []
    for nombre, base in metodos:
        serie = tabla[nombre].dropna()
        if len(serie) < MIN_COMPARABLES or not base > 0:
            continue
        mediana = float(serie.median())
        valor = mediana * base if nombre == "PER" else _div(mediana * base - deuda_neta, acciones)
        valor = _a_cotizacion(datos, valor)
        if pd.notna(valor):
            filas.append({"Múltiplo": nombre, "Mediana comparables": mediana, "Empresas": len(serie),
                          "Valor por acción": valor})
    if not filas:
        return Valoracion(motivo="No hay múltiplos válidos: la empresa o sus competidores tienen pérdidas o faltan datos.")
    detalle = pd.DataFrame(filas).set_index("Múltiplo")
    valor = float(detalle["Valor por acción"].median())
    if not valor > 0:
        return Valoracion(motivo="La deuda supera el valor estimado del negocio.", detalle=detalle)
    return Valoracion(valor, valor * (1 - s.margen), detalle=detalle)


def valorar_dcf(datos: DatosEmpresa, s: Supuestos) -> Valoracion:
    """Descuento de 10 años de flujos para accionistas y acreedores más un valor terminal."""
    df = datos.anual
    if es_financiera(datos):
        return Valoracion(motivo="No se aplica a bancos y aseguradoras: su flujo de caja libre no es comparable.")
    if not s.fcf_base > 0:
        return Valoracion(motivo="El flujo de caja libre de partida es negativo o no hay datos.")
    if s.tasa - s.perpetuo < DIFERENCIA_MINIMA - 1e-9:
        return Valoracion(motivo="La tasa de descuento debe superar al crecimiento perpetuo en al menos 2 puntos.")

    anios = np.arange(1, ANIOS_DCF + 1)
    # Crecimiento constante al principio y descenso lineal hasta el perpetuo en el último año
    avance = np.clip((anios - ANIOS_CRECIMIENTO) / (ANIOS_DCF - ANIOS_CRECIMIENTO), 0, 1)
    crec = s.crecimiento + (s.perpetuo - s.crecimiento) * avance
    flujos = s.fcf_base * np.cumprod(1 + crec)
    descontados = flujos / (1 + s.tasa) ** anios
    # El valor terminal está fechado en el último año previsto, así que se descuenta esos mismos años
    terminal = flujos[-1] * (1 + s.perpetuo) / (s.tasa - s.perpetuo) / (1 + s.tasa) ** ANIOS_DCF

    negocio = float(descontados.sum() + terminal)
    caja = sum(_cero(_ultimo(df, c)) for c in ("cash", "short_term_investments", "long_term_investments"))
    deuda = _cero(_ultimo(df, "total_debt"))
    detalle = pd.DataFrame({"Crecimiento": crec, "FCF previsto": flujos, "FCF descontado": descontados},
                           index=pd.Index(df.index[-1] + anios, name="Año"))
    extra = {"negocio": negocio, "terminal": terminal, "peso_terminal": terminal / negocio,
             "caja": caja, "deuda": deuda}
    valor = _a_cotizacion(datos, _div(negocio + caja - deuda, _acciones(df)))
    if pd.isna(valor):
        return Valoracion(motivo="Falta el número de acciones, el precio o el tipo de cambio.")
    if valor <= 0:
        return Valoracion(motivo="La deuda supera el valor estimado del negocio.", detalle=detalle, extra=extra)
    return Valoracion(valor, valor * (1 - s.margen), detalle=detalle, extra=extra)


def escenarios_dcf(datos: DatosEmpresa, s: Supuestos) -> pd.DataFrame:
    """Valor y precio objetivo si las cosas van peor o mejor que en tus supuestos."""
    filas = []
    for nombre, (dc, dt) in ESCENARIOS.items():
        e = replace(s, crecimiento=s.crecimiento + dc, tasa=s.tasa + dt)
        x = valorar_dcf(datos, e)
        filas.append({"Escenario": nombre, "Crecimiento": e.crecimiento, "Tasa": e.tasa,
                      "Valor estimado": x.valor, "Precio objetivo": x.objetivo})
    return pd.DataFrame(filas).set_index("Escenario")


def crecimiento_implicito(datos: DatosEmpresa, s: Supuestos) -> float:
    """Crecimiento anual de los 5 primeros años con el que el DCF da justo el precio actual.

    Devuelve ±infinito si queda fuera de RANGO_IMPLICITO y NaN si no se puede calcular."""
    precio = datos.precio
    lo, hi = RANGO_IMPLICITO
    maximo = valorar_dcf(datos, replace(s, crecimiento=hi))
    if not precio or (pd.isna(maximo.valor) and not maximo.extra):
        return np.nan

    def llega(g: float) -> bool:  # sin valor = la deuda supera al negocio: no llega
        v = valorar_dcf(datos, replace(s, crecimiento=g)).valor
        return bool(v >= precio)

    if not llega(hi):
        return np.inf
    if llega(lo):
        return -np.inf
    while hi - lo > 1e-5:
        medio = (lo + hi) / 2
        lo, hi = (lo, medio) if llega(medio) else (medio, hi)
    return hi


def sensibilidad_dcf(datos: DatosEmpresa, s: Supuestos) -> pd.DataFrame:
    """Precio objetivo por DCF al mover la tasa de descuento un punto y el crecimiento dos."""
    filas = {}
    for dt in (-0.01, 0, 0.01):
        filas[s.tasa + dt] = {
            s.crecimiento + dc: valorar_dcf(datos, Supuestos(s.fcf_base, s.crecimiento + dc, s.perpetuo,
                                                             s.tasa + dt, s.margen)).objetivo
            for dc in (-0.02, 0, 0.02)}
    return pd.DataFrame.from_dict(filas, orient="index")
