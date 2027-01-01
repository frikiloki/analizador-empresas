# Analizador de empresas

App de Streamlit que revisa una empresa a partir de su ticker con mi tabla de valoración:

- **Análisis cuantitativo**: los 20 puntos de la tabla, cada uno marcado como ✅ cumple, 🟡 a vigilar o ❌ no cumple.
- **Precio objetivo**: precios máximos de compra por múltiplos históricos, por comparables (si escribes 2 o más competidores) y por descuento de flujos de caja, con margen de seguridad y supuestos editables.
- **Análisis técnico**: tendencia (media de 200 sesiones), soportes y resistencias más cercanos. Es descriptivo: no da señales ni influye en el precio objetivo.
- **Gráficos**: precio frente a BPA, magnitudes principales, márgenes, ROIC, acciones diluidas y múltiplos históricos.
- **Análisis cualitativo**: modelo de negocio, ciclicidad, I+D, *skin in the game*, compras y ventas de insiders, accionistas institucionales y la checklist completa (macro, micro, equipo directivo y moat), con informe descargable.
- **Competidores**: comparativa de márgenes, rentabilidad, deuda y múltiplos.
- **Historial**: guarda cada análisis con su fecha y compara cómo ha cambiado cada ratio entre dos fechas.

## Fuentes de datos

- **Financial Modeling Prep** (si hay clave): estados financieros, precios, perfil y directivos.
- **Yahoo Finance** (siempre): respaldo cuando FMP no cubre el ticker (por ejemplo, empresas europeas en el plan gratuito), y datos de insiders y accionistas.

Para acciones fuera de EE. UU. usa el sufijo de Yahoo: `ITX.MC`, `MC.PA`, `SAP.DE`…

## Secretos (Streamlit Cloud → Settings → Secrets)

```toml
FMP_API_KEY = "tu_clave"
# Opcional, para el análisis cualitativo con IA (por bloques o criterios):
ANTHROPIC_API_KEY = "tu_clave"
# Opcional, para guardar el historial de análisis en un repositorio PRIVADO:
GITHUB_TOKEN = "github_pat_..."
GITHUB_REPO_DATOS = "usuario/analizador-datos"
```

Nunca subas las claves al repositorio.

## Notas sobre los cálculos

- Punto 8: la tabla dice «Net debt / interest expenses», pero por los umbrales (< 0, < 2, > 3) se calcula **deuda neta / EBITDA**.
- Punto 16: el alfa es la rentabilidad anual de la acción menos la del índice elegido en 5 años (solo precio).
- Punto 19: «deuda total» se interpreta como **pasivo total**.
- Punto 20: «activo fijo» = activo no corriente.
- Divisas: si la acción cotiza en una divisa distinta a la de sus cuentas, el precio se convierte con el tipo de cambio de cada fecha.
- Múltiplos históricos: usan el precio del día en que cerró cada ejercicio.
- WACC: CAPM con la beta de la empresa; la tasa libre de riesgo y la prima de mercado se ajustan en la barra lateral.
- Precio objetivo por múltiplos: mediana de lo que saldría con la mediana histórica de PER, EV/EBITDA y EV/FCF (mínimo 3 años). Sin proyectar crecimiento.
- Precio objetivo por comparables: mediana de lo que saldría con la mediana actual de PER, EV/EBITDA y EV/FCF de los competidores (mínimo 2 con dato válido), aplicada al último ejercicio de la empresa. En bancos y aseguradoras, solo PER.
- Precio objetivo por flujos descontados: 10 años de flujos más valor terminal, más caja e inversiones (a corto y largo plazo) y menos deuda. El flujo es el FCF más los intereses netos de impuestos (si no, la deuda se contaría dos veces) menos la retribución en acciones. El de partida son las ventas del último año × el margen conjunto de 5 años; crece al ritmo de las ventas (entre −5 % y 12 %) durante 5 años y baja hasta el 2,5 % perpetuo. Tasa: WACC, mínimo 7 %, con beta editable. Muestra además tres escenarios y el crecimiento que descuenta el precio actual.
- Soportes y resistencias: mínimos y máximos de ±10 sesiones en los cierres de 2 años, agrupados a menos de un 3 %. Hacen falta 2 giros separados 30 días o más.
- Tendencia: alcista si el precio supera la media de 200 sesiones y esta es mayor que hace 21 sesiones; bajista si ocurre lo contrario en las dos.
- El margen de seguridad es del 20 % por defecto. En bancos y aseguradoras solo se usa el PER.

Herramienta de apoyo al análisis. No es una recomendación de inversión.

## Ejecutar en local

```bash
pip install -r requirements.txt
streamlit run app.py
```
