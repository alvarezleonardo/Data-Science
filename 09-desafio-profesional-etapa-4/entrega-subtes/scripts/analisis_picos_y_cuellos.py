#!/usr/bin/env python
"""Picos de demanda y cuellos de botella de la red, por hora y por estacion.

Cubre el primer objetivo especifico del enunciado: "identificar picos de demanda y
cuellos de botella". Produce las cifras de picos y cuellos de botella de la notebook y la presentacion.

Tareas:
  1. Perfil horario de la red en un dia habil tipico, 2019 contra 2026, con la hora
     punta y el factor de punta de cada año.
  2. Hora punta y factor de punta por grupo funcional de estacion.
  3. Ranking de cuellos de botella: estaciones ordenadas por pasajeros en su propia
     hora punta, con la concentracion y el corrimiento respecto de 2019.
  4. Estaciones que cambiaron su hora punta de la mañana a la tarde.

DEFINICIONES, que son toda la sustancia de este analisis:

  dia habil tipico   lunes a viernes, sin feriados, enero a junio. Se compara ene-jun
                     de 2019 contra ene-jun de 2026 porque 2026 solo esta publicado
                     hasta junio: recortar 2019 igual evita mezclar estacionalidades.
  pax/h              pasajeros de esa hora divididos por la cantidad de dias habiles
                     del periodo, o sea el promedio de un dia habil cualquiera.
  hora punta         la hora del dia con mas pax/h.
  factor de punta    pax/h de la hora punta dividido por el promedio de las 24 horas.
                     Mide concentracion: 1,0 seria demanda perfectamente plana. Es
                     adimensional, asi que una estacion chica y una grande se comparan.
  cuello de botella  estacion con muchos pasajeros en su hora punta. El dato no tiene
                     capacidad instalada (ni molinetes por estacion ni frecuencia de
                     trenes), asi que esto mide la carga que la infraestructura tiene
                     que absorber, no la saturacion. Es una limitacion del analisis.

El molinete registra entradas, no salidas. En una estacion de oficinas el pico de la
tarde son los que entran para volver a casa, no los que llegan a trabajar.

Uso:
  python scripts/analisis_picos_y_cuellos.py
  python scripts/analisis_picos_y_cuellos.py --tarea 3 --top 20
"""
import argparse
import sqlite3
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent / "datasets" / "subtes.db"
FILTRO = "c.mes <= 6 AND c.dia_semana <= 4 AND c.es_feriado = 0 AND c.anio IN (2019, 2026)"


def consultar(sql):
    with sqlite3.connect(BASE) as con:
        return pd.read_sql_query(sql, con)


def punta(sub, col="pax_h"):
    """Devuelve (hora punta, pax/h en la punta, factor de punta) de un perfil de 24 horas."""
    i = sub[col].idxmax()
    total = sub[col].sum()
    return int(sub.loc[i, "hora"]), sub.loc[i, col], sub.loc[i, col] / (total / 24)


def tarea_1():
    print("\n1. PERFIL HORARIO DE LA RED, DIA HABIL TIPICO\n")
    d = consultar(f"""
        SELECT c.anio, h.hora, SUM(h.pax) * 1.0 / COUNT(DISTINCT h.fecha) AS pax_h
        FROM hecho_flujo_horario h JOIN dim_calendario c USING (fecha)
        WHERE {FILTRO} GROUP BY c.anio, h.hora""")
    t = d.pivot(index="hora", columns="anio", values="pax_h")
    t["var_pct"] = 100 * (t[2026] / t[2019] - 1)
    print(t.loc[5:23].round(1).to_string())
    for anio in (2019, 2026):
        h, p, f = punta(d[d.anio == anio])
        conc = 100 * p / d[d.anio == anio].pax_h.sum()
        print(f"\n  {anio}: hora punta {h}:00 · {p:,.0f} pax/h · {conc:.1f}% del dia "
              f"· factor de punta {f:.2f}")


def tarea_2():
    print("\n2. HORA PUNTA POR GRUPO FUNCIONAL\n")
    d = consultar(f"""
        SELECT c.anio, e.grupo_funcional AS grupo, h.hora,
               SUM(h.pax) * 1.0 / COUNT(DISTINCT h.fecha) AS pax_h
        FROM hecho_flujo_horario h JOIN dim_calendario c USING (fecha)
        JOIN dim_estacion e USING (clave)
        WHERE {FILTRO} GROUP BY c.anio, e.grupo_funcional, h.hora""")
    filas = []
    for (anio, grupo), sub in d.groupby(["anio", "grupo"]):
        h, p, f = punta(sub)
        filas.append(dict(anio=anio, grupo=grupo, hora_punta=h, pax_punta=round(p),
                          factor_de_punta=round(f, 2)))
    print(pd.DataFrame(filas).pivot(index="grupo", columns="anio",
                                    values=["hora_punta", "pax_punta", "factor_de_punta"])
          .to_string())


def _por_estacion():
    d = consultar(f"""
        SELECT c.anio, e.nombre_oficial AS estacion, e.lineas, e.grupo_funcional AS grupo,
               h.hora, SUM(h.pax) * 1.0 / COUNT(DISTINCT h.fecha) AS pax_h
        FROM hecho_flujo_horario h JOIN dim_calendario c USING (fecha)
        JOIN dim_estacion e USING (clave)
        WHERE {FILTRO} GROUP BY c.anio, e.nombre_oficial, h.hora""")
    filas = []
    for (anio, est), sub in d.groupby(["anio", "estacion"]):
        h, p, f = punta(sub)
        filas.append(dict(anio=anio, estacion=est, lineas=sub.lineas.iloc[0],
                          grupo=sub.grupo.iloc[0], hora_punta=h, pax_punta=p,
                          factor_de_punta=f, concentracion_pct=100 * p / sub.pax_h.sum()))
    return pd.DataFrame(filas)


def tarea_3(top):
    print(f"\n3. CUELLOS DE BOTELLA: TOP {top} POR CARGA EN SU HORA PUNTA (2026)\n")
    r = _por_estacion()
    a26 = r[r.anio == 2026].set_index("estacion")
    a19 = r[r.anio == 2019].set_index("estacion")
    t = a26.nlargest(top, "pax_punta")[["lineas", "grupo", "hora_punta", "pax_punta",
                                        "factor_de_punta", "concentracion_pct"]].copy()
    t["punta_2019"] = a19.pax_punta.reindex(t.index)
    t["hora_2019"] = a19.hora_punta.reindex(t.index)
    t["var_pct"] = 100 * (t.pax_punta / t.punta_2019 - 1)
    print(t.round(1).to_string())


def tarea_4():
    print("\n4. ESTACIONES QUE CORRIERON SU HORA PUNTA DE LA MAÑANA A LA TARDE\n")
    r = _por_estacion()
    a26 = r[r.anio == 2026].set_index("estacion")
    a19 = r[r.anio == 2019].set_index("estacion")
    m = pd.DataFrame({"hora_2019": a19.hora_punta, "hora_2026": a26.hora_punta,
                      "grupo": a26.grupo, "pax_punta_2026": a26.pax_punta}).dropna()
    mov = m[(m.hora_2019 <= 10) & (m.hora_2026 >= 16)]
    print(f"  {len(mov)} de {len(m)} estaciones\n")
    print(mov.sort_values("pax_punta_2026", ascending=False).round(0).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tarea", type=int, choices=[1, 2, 3, 4])
    p.add_argument("--top", type=int, default=12, help="estaciones en el ranking (tarea 3)")
    a = p.parse_args()
    pd.set_option("display.width", 160)
    if a.tarea in (None, 1):
        tarea_1()
    if a.tarea in (None, 2):
        tarea_2()
    if a.tarea in (None, 3):
        tarea_3(a.top)
    if a.tarea in (None, 4):
        tarea_4()


if __name__ == "__main__":
    main()
