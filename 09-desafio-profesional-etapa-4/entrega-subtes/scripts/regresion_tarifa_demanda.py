#!/usr/bin/env python
"""Elasticidad precio de la demanda de subte, 2014 a abril de 2019.

Cubre el tercer objetivo especifico del enunciado: "relacionar la demanda de viajes y
tarifas usando modelos de regresion". Produce las cifras de
elasticidad que se usan en las notebooks y en la presentacion.

EL PROBLEMA Y COMO SE RESUELVE SIN IPC

La tarifa esta en pesos nominales y el periodo es de inflacion alta: entre enero de 2014
y abril de 2019 la tarifa nominal se multiplico por 5,43 mientras la demanda subio 83%.
Correlacionar esas dos series directamente no mide nada. Deflactar exige una serie de
IPC que no esta en el material del caso.

La salida es que la tarifa no se mueve de forma continua: se mantiene fija durante meses
y despues salta de golpe. En una ventana de dos meses alrededor de un salto la inflacion
acumulada es chica, asi que el salto nominal se aproxima al salto real. Eso se explota de
dos formas independientes:

  regresion    log(demanda) ~ log(tarifa nominal) + estacionalidad + (tendencia | año).
               Los efectos fijos de año absorben la inflacion anual y la macro, asi que
               el coeficiente se identifica con la variacion de tarifa dentro de cada
               año, que es justamente la que ocurre en pocas semanas. Errores estandar
               HAC con 3 rezagos, porque la serie es mensual y autocorrelacionada.
  eventos      cambio de demanda desestacionalizada en los dos meses posteriores al
               salto contra los dos anteriores, dividido por el cambio de tarifa.
               Solo se interpretan los saltos AISLADOS, sin otro salto a menos de dos
               meses: si dos aumentos se pisan, la ventana "despues" de uno es la
               ventana "antes" del otro y el cociente no mide nada.

Limites: la serie oficial de tarifa termina en abril de 2019, asi que la elasticidad es
pre-pandemia y no se puede usar para el periodo que analiza el resto del trabajo. Y es
una elasticidad de corto plazo, de dos meses: no capta la respuesta de largo plazo, que
en transporte urbano suele ser mayor.

REGLA: el script reporta lo que da. No se eligen especificaciones para acercar el
resultado al publicado.

Uso:
  python scripts/regresion_tarifa_demanda.py
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

BASE = Path(__file__).resolve().parent.parent / "datasets" / "subtes.db"
VENTANA = 2  # meses a cada lado del salto


def datos():
    """Demanda mensual (pax por dia habil) cruzada con la tarifa nominal del mes."""
    with sqlite3.connect(BASE) as con:
        dem = pd.read_sql_query("""
            SELECT c.anio, c.mes, SUM(f.pax) * 1.0 / COUNT(DISTINCT f.fecha) AS pax_dia
            FROM hecho_flujo_diario f JOIN dim_calendario c USING (fecha)
            WHERE c.dia_semana <= 4 AND c.es_feriado = 0 AND c.anio <= 2019
            GROUP BY c.anio, c.mes""", con)
        tar = pd.read_sql_query("SELECT anio, mes, tarifa_nominal FROM dim_tarifa", con)
    d = (dem.merge(tar, on=["anio", "mes"])
            .query("anio >= 2014").sort_values(["anio", "mes"]).reset_index(drop=True))
    d["lq"] = np.log(d.pax_dia)
    d["lp"] = np.log(d.tarifa_nominal)
    d["t"] = np.arange(len(d))
    d["salto"] = d.tarifa_nominal.pct_change()
    return d


def regresiones(d):
    print("\nREGRESION LOG-LOG\n")
    especificaciones = {
        "A. tendencia lineal + estacionalidad": "lq ~ lp + t + C(mes)",
        "B. efectos fijos de año + estacionalidad": "lq ~ lp + C(anio) + C(mes)",
    }
    for nombre, formula in especificaciones.items():
        m = smf.ols(formula, data=d).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        b, se, p = m.params["lp"], m.bse["lp"], m.pvalues["lp"]
        print(f"  {nombre}")
        print(f"    elasticidad {b:+.3f}   EE {se:.3f}   p {p:.4f}   "
              f"IC95% [{b - 1.96 * se:+.3f}, {b + 1.96 * se:+.3f}]   R2 {m.rsquared:.3f}")
    return m


def eventos(d):
    print("\nESTUDIO DE EVENTOS, DEMANDA DESESTACIONALIZADA\n")
    # efectos de mes estimados sobre toda la muestra, para restarlos antes de comparar
    aux = smf.ols("lq ~ C(mes) + t", data=d).fit()
    efecto = {m: aux.params.get(f"C(mes)[T.{m}]", 0.0) for m in range(1, 13)}
    d = d.assign(lq_sa=d.lq - d.mes.map(efecto))

    saltos = list(d.index[d.salto > 0.001])
    filas = []
    for i in saltos:
        if i - VENTANA < 0 or i + VENTANA >= len(d):
            continue
        otros = [j for j in saltos if j != i and abs(j - i) <= VENTANA]
        antes = d.loc[i - VENTANA:i - 1, "lq_sa"].mean()
        despues = d.loc[i + 1:i + VENTANA, "lq_sa"].mean()
        dq = np.exp(despues - antes) - 1
        dp = d.loc[i, "salto"]
        filas.append(dict(anio=int(d.anio[i]), mes=int(d.mes[i]),
                          tarifa=d.tarifa_nominal[i], d_tarifa_pct=100 * dp,
                          d_demanda_pct=100 * dq, elasticidad=dq / dp,
                          aislado="si" if not otros else "no"))
    e = pd.DataFrame(filas)
    print(e.round(3).to_string(index=False))
    limpios = e[e.aislado == "si"]
    print(f"\n  saltos aislados: {len(limpios)} de {len(e)}")
    print(f"  elasticidad mediana de los aislados: {limpios.elasticidad.median():+.3f}")
    print(f"  rango: [{limpios.elasticidad.min():+.3f}, {limpios.elasticidad.max():+.3f}]")
    print(f"  mediana de TODOS los saltos, para contraste: {e.elasticidad.median():+.3f}")
    return e


def main():
    pd.set_option("display.width", 160)
    d = datos()
    print(f"Periodo: {d.anio.iloc[0]}-{d.mes.iloc[0]:02d} a {d.anio.iloc[-1]}-{d.mes.iloc[-1]:02d}"
          f"  ({len(d)} meses)")
    print(f"Tarifa nominal: ${d.tarifa_nominal.iloc[0]:.2f} -> ${d.tarifa_nominal.iloc[-1]:.2f}"
          f"  (x{d.tarifa_nominal.iloc[-1] / d.tarifa_nominal.iloc[0]:.2f})")
    print(f"Demanda: {100 * (d.pax_dia.iloc[-1] / d.pax_dia.iloc[0] - 1):+.1f}% "
          f"(nominal contra nominal, no interpretable: ver el docstring)")
    regresiones(d)
    eventos(d)


if __name__ == "__main__":
    main()
