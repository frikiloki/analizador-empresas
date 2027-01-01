"""Análisis técnico descriptivo: tendencia (media de 200 sesiones), soportes y resistencias.

Resume dónde está el precio respecto a su pasado. No predice ni da señales de compra o venta.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SESIONES_MEDIA = 200
SESIONES_PENDIENTE = 21   # la media «sube» si está por encima de la de hace un mes
SESIONES_ZONAS = 504      # dos años de cotización para buscar zonas
VENTANA_GIRO = 10         # un giro es el mínimo (o máximo) de las 10 sesiones anteriores y posteriores
ANCHO_ZONA = 0.03         # los giros a menos de un 3 % se agrupan en la misma zona
DIAS_ENTRE_GIROS = 30     # los giros más juntos que esto cuentan como uno
MIN_GIROS = 2


@dataclass
class Zona:
    centro: float
    minimo: float
    maximo: float
    veces: int
    giros: pd.Series  # precio de cada giro, índice fecha

    def contiene(self, precio: float) -> bool:
        return self.minimo <= precio <= self.maximo


@dataclass
class Tecnico:
    precio: float = np.nan
    media: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    tendencia: str | None = None           # "alcista", "bajista", "sin dirección clara" o None si falta historia
    media_sube: bool | None = None
    soportes: list[Zona] = field(default_factory=list)      # del más cercano al más lejano
    resistencias: list[Zona] = field(default_factory=list)  # igual


def zonas(precios: pd.Series, tipo: str) -> list[Zona]:
    """Zonas donde el precio se ha girado al menos dos veces. tipo: "soporte" o "resistencia"."""
    movil = precios.rolling(2 * VENTANA_GIRO + 1, center=True)
    giros = precios[precios == (movil.min() if tipo == "soporte" else movil.max())].sort_values()
    grupos: list[list] = []
    for fecha, p in giros.items():
        if grupos and p / np.mean([q for _, q in grupos[-1]]) - 1 <= ANCHO_ZONA:
            grupos[-1].append((fecha, p))
        else:
            grupos.append([(fecha, p)])
    salida = []
    for g in grupos:
        s = pd.Series(dict(g)).sort_index()
        veces, ultima = 0, None
        for fecha in s.index:
            if ultima is None or (fecha - ultima).days >= DIAS_ENTRE_GIROS:
                veces, ultima = veces + 1, fecha
        if veces >= MIN_GIROS:
            salida.append(Zona(float(s.mean()), float(s.min()), float(s.max()), veces, s))
    return salida


def analizar(precios: pd.Series, precio: float | None = None) -> Tecnico:
    """precio: el actual, si es más reciente que el último cierre."""
    p = precios.dropna()
    if p.empty:
        return Tecnico()
    precio = float(precio or p.iloc[-1])
    media = p.rolling(SESIONES_MEDIA).mean()
    t = Tecnico(precio=precio, media=media)
    if len(p) >= SESIONES_MEDIA + SESIONES_PENDIENTE:
        t.media_sube = bool(media.iloc[-1] > media.iloc[-1 - SESIONES_PENDIENTE])
        encima = precio > media.iloc[-1]
        t.tendencia = ("alcista" if encima and t.media_sube
                       else "bajista" if not encima and not t.media_sube else "sin dirección clara")
    reciente = p.iloc[-SESIONES_ZONAS:]
    t.soportes = sorted((z for z in zonas(reciente, "soporte") if z.minimo <= precio),
                        key=lambda z: -z.centro)
    t.resistencias = sorted((z for z in zonas(reciente, "resistencia") if z.maximo >= precio),
                            key=lambda z: z.centro)
    return t
