"""Pruebas de los precios objetivo con datos inventados (sin internet)."""
import numpy as np
import pandas as pd
import pytest

from analizador import datos as d
from analizador import ratios as r
from analizador import valoracion as v
from tests.test_calculos import empresa


def supuestos(**cambios):
    return v.Supuestos(**(dict(fcf_base=100.0, crecimiento=0.03, perpetuo=0.03, tasa=0.10, margen=0.20) | cambios))


def test_dcf_crecimiento_constante_es_gordon():
    # Con el mismo crecimiento siempre, el DCF equivale a FCF1 / (tasa - g): si el valor terminal
    # se descontara un año de más, no coincidiría
    e = empresa(cash=0.0, short_term_investments=0.0, total_debt=0.0)
    x = v.valorar_dcf(e, supuestos())
    assert x.valor == pytest.approx(100 * 1.03 / 0.07 / 100)
    assert x.objetivo == pytest.approx(x.valor * 0.8)


def test_dcf_suma_caja_e_inversiones_y_resta_deuda():
    e = empresa(cash=50.0, short_term_investments=150.0, total_debt=300.0)
    assert v.valorar_dcf(e, supuestos()).valor == pytest.approx((100 * 1.03 / 0.07 + 200 - 300) / 100)


def test_multiplos_a_su_precio_historico_devuelven_ese_precio():
    # Precio y cuentas constantes: la mediana histórica es la actual y el valor es el propio precio.
    # Falla si la caja se resta dos veces
    e = empresa()
    e.precios = pd.Series(20.0, e.precios.index)
    x = v.valorar_multiplos(e, supuestos(fcf_base=90.0))
    assert len(x.detalle) == 3
    assert x.detalle["Valor por acción"].tolist() == pytest.approx([20, 20, 20])


def test_fcf_normalizado_no_depende_de_un_anio_anormal():
    e = empresa()
    e.anual["fcf"] = [100.0, 100.0, 100.0, 100.0, 0.0]
    assert v.fcf_normalizado(e.anual) == pytest.approx(80)


def test_resultado_en_la_divisa_de_cotizacion():
    igual, otra = empresa(), empresa("USD", "TWD")
    otra.cambio = pd.Series(30.0, otra.precios.index)
    assert v.valorar_dcf(otra, supuestos()).valor == pytest.approx(v.valorar_dcf(igual, supuestos()).valor / 30)


def test_sin_tipo_de_cambio_no_hay_precio():
    e = empresa("USD", "TWD")
    e.cambio = pd.Series(dtype=float)
    assert np.isnan(v.valorar_dcf(e, supuestos()).objetivo)
    assert np.isnan(v.valorar_multiplos(e, supuestos()).objetivo)


@pytest.mark.parametrize("cambios", [dict(fcf_base=-10.0), dict(fcf_base=np.nan), dict(tasa=0.04)])
def test_dcf_no_inventa_precio(cambios):
    x = v.valorar_dcf(empresa(), supuestos(**cambios))
    assert np.isnan(x.objetivo) and x.motivo


def test_deuda_mayor_que_el_negocio():
    x = v.valorar_dcf(empresa(total_debt=1e6), supuestos())
    assert np.isnan(x.objetivo) and x.motivo


def test_bancos_solo_per():
    e = empresa()
    e.perfil["industria"] = "Banks - Diversified"
    assert v.valorar_multiplos(e, supuestos()).detalle.index.tolist() == ["PER"]
    assert np.isnan(v.valorar_dcf(e, supuestos()).objetivo)


def test_supuestos_automaticos_con_limites():
    e = empresa()
    e.anual["revenue"] = [100.0, 200.0, 400.0, 800.0, 1600.0]
    e.perfil["beta"] = 0.1
    s = v.supuestos_automaticos(e, r.Parametros())
    assert s.crecimiento == 0.12 and s.tasa == v.WACC_MINIMO
    assert "short_term_investments" in d.COLUMNAS


def test_avisa_si_el_flujo_de_caja_es_irregular():
    e = empresa()
    assert not v.supuestos_dudosos(e.anual)
    e.anual["fcf"] = [90.0, 90.0, 90.0, 90.0, 20.0]
    assert v.supuestos_dudosos(e.anual)


def test_crecimiento_implicito_devuelve_el_precio_actual():
    e = empresa()
    g = v.crecimiento_implicito(e, supuestos())
    assert v.valorar_dcf(e, supuestos(crecimiento=g)).valor == pytest.approx(e.precio, rel=1e-6)
    e.perfil["precio"] = 1e6
    assert np.isnan(v.crecimiento_implicito(e, supuestos()))


def test_objetivo_medio():
    x = lambda n: v.Valoracion(objetivo=n)
    assert v.objetivo_medio(x(100.0), x(110.0)) == (105, False)
    assert v.objetivo_medio(x(250.0), x(120.0)) == (185, True)
    assert np.isnan(v.objetivo_medio(x(100.0), x(np.nan))[0])
