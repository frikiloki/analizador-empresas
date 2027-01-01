"""Pruebas del análisis técnico con precios inventados (sin internet)."""
import numpy as np
import pandas as pd
import pytest

from analizador import tecnico as t


def serie(valores):
    return pd.Series(np.asarray(valores, float), pd.bdate_range("2024-01-01", periods=len(valores)))


def onda(n=504):
    # Sube y baja entre 90 y 110 cada 80 sesiones
    return serie(100 + 10 * np.sin(np.arange(n) * 2 * np.pi / 80))


def test_onda_encuentra_su_suelo_y_su_techo():
    x = t.analizar(onda(), 100)
    assert [z.centro for z in x.soportes] == pytest.approx([90])
    assert [z.centro for z in x.resistencias] == pytest.approx([110])
    assert x.soportes[0].veces == 6


def test_un_solo_giro_no_es_zona():
    assert t.zonas(onda(100), "soporte") == []


def test_zona_perdida_deja_de_ser_soporte():
    assert t.analizar(onda(), 80).soportes == []
    assert t.analizar(onda(), 120).resistencias == []


@pytest.mark.parametrize("valores, precio, esperado", [
    (np.linspace(50, 100, 300), None, "alcista"),
    (np.linspace(100, 50, 300), None, "bajista"),
    (np.linspace(50, 100, 300), 60, "sin dirección clara"),
    (np.linspace(50, 100, 150), None, None),  # falta historia para la media de 200
])
def test_tendencia(valores, precio, esperado):
    assert t.analizar(serie(valores), precio).tendencia == esperado


def test_sin_precios():
    x = t.analizar(pd.Series(dtype=float))
    assert x.tendencia is None and not x.soportes and not x.resistencias
