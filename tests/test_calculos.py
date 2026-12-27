"""Pruebas de los cálculos con datos inventados (sin internet).

Ejecutar desde la carpeta del proyecto:  python -m pytest
"""
import numpy as np
import pandas as pd
import pytest

from analizador import datos as d
from analizador import ratios as r


def empresa(divisa="EUR", divisa_cuentas="EUR", **cambios) -> d.DatosEmpresa:
    anios = range(2021, 2026)
    base = dict.fromkeys(d.COLUMNAS, 100.0) | {
        "revenue": 1000.0, "ebitda": 200.0, "ebit": 150.0, "net_income": 100.0, "eps_diluted": 1.0,
        "shares_diluted": 100.0, "equity": 500.0, "total_debt": 300.0, "cash": 100.0, "fcf": 90.0,
        "total_assets": 1200.0, "total_liabilities": 700.0,
        "long_term_investments": 0.0, "interest_income": 0.0, "sbc": 0.0,
    } | cambios
    dias = pd.bdate_range("2020-06-01", "2026-06-30")
    e = d.DatosEmpresa("X", "Prueba", {"divisa": divisa, "divisa_cuentas": divisa_cuentas, "precio": 20.0})
    e.anual = pd.DataFrame(base, index=anios)
    e.precios = pd.Series(np.linspace(10, 20, len(dias)), dias)
    return e


def punto(e, numero, texto=""):
    return next(x for x in r.analizar(e, e.precios) if x.punto == numero and texto in x.nombre)


def test_misma_divisa():
    e = empresa()
    d._ajustar_divisas(e, None)
    assert e.cambio is None and r.multiplos_actuales(e)["PER"] == 20


def test_cuentas_en_otra_divisa(monkeypatch):
    e = empresa("USD", "TWD")
    monkeypatch.setattr(d, "_tipo_cambio", lambda *a: pd.Series(30.0, e.precios.index))
    d._ajustar_divisas(e, None)
    m = r.multiplos_actuales(e)
    assert m["PER"] == 600
    assert m["EV"] == 20 * 100 * 30 + 300 - 100
    assert e.precio == 20  # el precio que se muestra no cambia


def test_londres_en_peniques(monkeypatch):
    e = empresa("GBp", "USD")
    e.perfil["market_cap"] = 2000.0  # también en peniques
    monkeypatch.setattr(d, "_tipo_cambio", lambda *a: pd.Series(1.25, e.precios.index))
    d._ajustar_divisas(e, None)
    assert e.perfil["divisa"] == "GBP" and e.precio == pytest.approx(0.20) and e.market_cap == pytest.approx(20)
    assert r.multiplos_actuales(e)["PER"] == pytest.approx(0.25)


def test_sin_tipo_de_cambio_no_inventa_multiplos(monkeypatch):
    e = empresa("USD", "TWD")
    monkeypatch.setattr(d, "_tipo_cambio", lambda *a: pd.Series(dtype=float))
    d._ajustar_divisas(e, None)
    assert np.isnan(r.multiplos_actuales(e)["PER"]) and np.isnan(r.multiplos_actuales(e)["EV"])
    assert r.historico_multiplos(e).empty and not e.completo
    assert punto(e, "13", "PER").estado == r.INFO


def test_ebitda_negativo_con_deuda():
    e = empresa(ebitda=-50.0, fcf=-80.0)
    assert punto(e, "8", "EBITDA").estado == r.MAL
    assert punto(e, "14").estado == r.MAL


def test_ebitda_negativo_con_caja():
    assert punto(empresa(ebitda=-50.0, cash=900.0), "8", "EBITDA").estado == r.AVISO


def test_patrimonio_y_beneficio_negativos():
    e = empresa(equity=-100.0, net_income=-200.0)
    assert punto(e, "3", "ROE").estado == r.MAL
    assert punto(e, "18").estado == r.MAL


def test_precio_en_la_fecha_de_cierre():
    e = empresa()
    e.cierres = pd.Series({a: pd.Timestamp(a, 1, 31) for a in e.anual.index})
    precios = r.precio_cierre_ejercicio(e)
    assert precios[2025] == e.precios[:"2025-01-31"].iloc[-1]
    assert precios[2025] < e.precios[:"2025-12-31"].iloc[-1]
