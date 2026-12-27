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


def comparable(precio, **cambios):
    e = empresa(**cambios)
    e.perfil.update(precio=precio, market_cap=None)
    return e


def test_comparables_identicos_devuelven_su_precio():
    x = v.valorar_comparables(empresa(), [comparable(30.0), comparable(30.0)], supuestos())
    assert x.detalle["Valor por acción"].tolist() == pytest.approx([30, 30, 30])
    assert x.objetivo == pytest.approx(24)


def test_comparables_usa_la_mediana_y_no_la_media():
    x = v.valorar_comparables(empresa(), [comparable(p) for p in (10.0, 20.0, 300.0)], supuestos())
    assert x.valor == pytest.approx(20)


def test_comparables_en_la_divisa_de_cotizacion():
    e = empresa("USD", "TWD")
    e.cambio = pd.Series(30.0, e.precios.index)
    x = v.valorar_comparables(e, [comparable(30.0), comparable(30.0)], supuestos())
    assert x.valor == pytest.approx(1)


def test_comparables_insuficientes_o_con_perdidas():
    pierde = [comparable(30.0, eps_diluted=-1.0, ebitda=-1.0, fcf=-1.0) for _ in range(2)]
    for lista in ([], [comparable(30.0)], pierde):
        x = v.valorar_comparables(empresa(), lista, supuestos())
        assert np.isnan(x.objetivo) and x.motivo


def test_comparables_bancos_solo_per():
    e = empresa()
    e.perfil["industria"] = "Banks - Diversified"
    x = v.valorar_comparables(e, [comparable(30.0), comparable(30.0)], supuestos())
    assert x.detalle.index.tolist() == ["PER"]


def test_ejemplo_abc_de_pablo_fernandez():
    # "Valoración de empresas por descuento de flujos" (IESE, 2019): las acciones de ABC valen 1.642,86.
    # Su FCF (140) resta el aumento de caja (1) y no suma la caja inicial; se hace igual para comparar.
    e = empresa(fcf=135.0 + 150 - 9 - 180 - 1, interest_expense=60.0, pretax_income=180.0, income_tax=45.0,
                total_debt=1000.0, cash=0.0, short_term_investments=0.0)
    flujo = v.flujo_normalizado(e.anual)
    assert flujo == pytest.approx(140)
    e.perfil.update(market_cap=1642.857, beta=1.0)
    w, _ = r.wacc(e, r.Parametros(tasa_libre_riesgo=0.04, prima_mercado=0.05))
    assert w == pytest.approx(0.072973, abs=1e-6)
    x = v.valorar_dcf(e, supuestos(fcf_base=flujo / 1.02, crecimiento=0.02, perpetuo=0.02, tasa=w))
    assert x.valor * 100 == pytest.approx(1642.86, abs=0.1)


def test_flujo_quita_intereses_cobrados_y_retribucion_en_acciones():
    e = empresa(interest_expense=20.0, interest_income=60.0, sbc=10.0, pretax_income=100.0, income_tax=25.0)
    assert v.flujo_normalizado(e.anual) == pytest.approx(90 - 30 - 10)


def test_flujo_sin_esos_datos_es_el_fcf():
    e = empresa(interest_expense=np.nan, interest_income=np.nan, sbc=np.nan)
    assert v.flujo_normalizado(e.anual) == pytest.approx(v.fcf_normalizado(e.anual))


def test_dcf_suma_inversiones_a_largo_plazo():
    con, sin = empresa(long_term_investments=200.0), empresa()
    assert v.valorar_dcf(con, supuestos()).valor - v.valorar_dcf(sin, supuestos()).valor == pytest.approx(2)


def test_multiplos_no_dependen_del_flujo_del_dcf():
    e = empresa()
    a, b = (v.valorar_multiplos(e, supuestos(fcf_base=x)).valor for x in (90.0, 500.0))
    assert a == pytest.approx(b)


def test_crecimiento_implicito_reproduce_el_precio():
    e = empresa()
    s = supuestos()
    g = v.crecimiento_implicito(e, s)
    assert v.valorar_dcf(e, supuestos(crecimiento=g)).valor == pytest.approx(e.precio, rel=1e-3)
    e.perfil["precio"] = 1e6
    assert v.crecimiento_implicito(e, s) == np.inf
    e.perfil["precio"] = 0.01
    assert v.crecimiento_implicito(e, s) == -np.inf
    assert np.isnan(v.crecimiento_implicito(e, supuestos(fcf_base=-1.0)))


def test_escenarios_ordenados():
    x = v.escenarios_dcf(empresa(), supuestos())["Valor estimado"]
    assert x["Malo"] < x["Base"] < x["Bueno"]


def test_beta_editable_cambia_la_tasa():
    e = empresa()
    tasas = [v.supuestos_automaticos(e, r.Parametros(), b).tasa for b in (1.0, 1.5)]
    assert tasas[0] < tasas[1]
