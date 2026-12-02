#!/usr/bin/env python3
"""
Construye la base analitica del caso Subtes en SQLite, con esquema en estrella.

Entrada : los CSV de datasets/ (salida del ETL y fuentes externas)
Salida  : datasets/subtes.db

Por que SQLite: viene con Python, no hay servidor que administrar y el archivo es
portable. Para los 6,7 millones de filas del hecho horario rinde de sobra.

El ETL de los 14 GB crudos sigue en etl_agregado_horario.py: SQLite no puede
parsear seis formatos de archivo ni corregir fechas invertidas por bloques. Esta
base arranca donde termina ese ETL.

Uso:
    python3 construir_base_sqlite.py
"""

import json
import os
import re
import sqlite3
import unicodedata

import holidays
import pandas as pd
from shapely.geometry import Point, shape

AQUI = os.path.dirname(os.path.abspath(__file__))
DATOS = os.environ.get("SUBTES_DATASETS", os.path.join(AQUI, "..", "datasets"))
BASE = os.path.join(DATOS, "subtes.db")

# --- Normalizacion de nombres de estacion -----------------------------------
# Las tres fuentes usan ortografias distintas para la misma estacion:
#   historicos        -> "LEANDRO ALEM"
#   padron oficial    -> "Leandro N. Alem"
#   bocas de acceso   -> "LEANDRO N. ALEM"
# Lo que ninguna regla automatica resuelve va en esta tabla de alias explicitos.
ALIAS = {
    "AV DE MAYO": "AVENIDA DE MAYO",
    "AV LA PLATA": "AVENIDA LA PLATA",
    "C PELLEGRINI": "CARLOS PELLEGRINI",
    "DE LOS INCAS": "LOS INCAS",
    "LEANDRO N ALEM": "LEANDRO ALEM",
    "PLAZA DE MISERERE": "PLAZA MISERERE",
    "R SCALABRINI ORTIZ": "SCALABRINI ORTIZ",
    "ALMAGRO": "MEDRANO",          # el padron oficial la llama "Almagro - Medrano"
    "SAENZ PENA": "SAENZ PEÑA",
    "AGUERO": "AGÜERO",
    "HUMBERTO 1": "HUMBERTO 1°",
}
# Valores basura que el ETL deja pasar a proposito, para que el descarte quede
# documentado aca en vez de enterrado en el script de carga
BASURA = {"N D", "NAN", ""}

GRUPOS = {
    "oficinas": {"CATEDRAL", "PERU", "PLAZA DE MAYO", "BOLIVAR", "FLORIDA", "LEANDRO ALEM",
                 "LAVALLE", "DIAGONAL NORTE", "CARLOS PELLEGRINI", "9 DE JULIO", "TRIBUNALES",
                 "SAN MARTIN", "CORREO CENTRAL", "CATALINAS", "AVENIDA DE MAYO", "PIEDRAS", "LIMA"},
    "nodo": {"CONSTITUCION", "RETIRO", "FEDERICO LACROZE", "ONCE", "PLAZA MISERERE"},
    # Corredor de Santa Fe, Palermo, Villa Crespo, Abasto y Barrio Norte: uso mixto con
    # actividad de tarde y de noche. La etiqueta describe el MOTIVO del viaje (ocio frente a
    # trabajo), no el rubro de los locales de la zona.
    "ocio": {"PLAZA ITALIA", "SCALABRINI ORTIZ", "PALERMO", "BULNES", "MALABIA", "DORREGO",
             "CARLOS GARDEL", "MEDRANO", "ANGEL GALLARDO", "SANTA FE", "LAS HERAS",
             "CORDOBA", "AGÜERO"},
}


def normalizar(nombre):
    """Lleva cualquiera de las tres ortografias a una clave canonica."""
    s = str(nombre).strip().upper()
    s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")
    s = s.split(" - ")[0]                                  # saca el nombre ampliado
    s = re.sub(r"\.([A-Z])$", "", s)                       # sufijo de linea: .B .C .D .E .H
    if re.search(r"\s+[CE]$", s):                          # "RETIRO E", "INDEPENDENCIA C"
        s = re.sub(r"\s+[A-Z]$", "", s)
    s = re.sub(r"^(GRAL|GENERAL|MINISTRO)\.?\s+", "", s)
    if s.startswith("R.") or s.startswith("R SCAL"):
        s = re.sub(r"^R\.?\s*", "", s)
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return ALIAS.get(s, s)


def grupo_funcional(clave):
    for grupo, miembros in GRUPOS.items():
        if clave in miembros:
            return grupo
    return "residencial"


def ubicar(lon, lat, poligonos):
    """Comuna o barrio que contiene al punto; si cae en un borde, el mas cercano."""
    p = Point(lon, lat)
    for nombre, geo in poligonos:
        if geo.contains(p):
            return nombre, True
    nombre = min(poligonos, key=lambda x: x[1].distance(p))[0]
    return nombre, False


def dim_estacion():
    ofi = pd.read_csv(f"{DATOS}/externos/estaciones_de_subte.csv", encoding="utf-8-sig")
    ofi["clave"] = ofi.estacion.map(normalizar)
    ofi[["lon", "lat"]] = ofi.geometry.str.extract(r"POINT \(([-\d.]+) ([-\d.]+)\)").astype(float)

    dim = (ofi.groupby("clave")
              .agg(nombre_oficial=("estacion", "first"),
                   lineas=("linea", lambda s: ",".join(sorted(set(s)))),
                   lon=("lon", "mean"), lat=("lat", "mean"))
              .reset_index())

    comunas = [(f["properties"]["comuna"], shape(f["geometry"]))
               for f in json.load(open(f"{DATOS}/externos/caba-comunas.geojson",
                                       encoding="utf-8"))["features"]]
    barrios = [(f["properties"]["nombre"], shape(f["geometry"]))
               for f in json.load(open(f"{DATOS}/externos/caba-barrios.geojson",
                                       encoding="utf-8"))["features"]]

    asignadas = [ubicar(r.lon, r.lat, comunas) for r in dim.itertuples()]
    dim["comuna"] = [f"Comuna {c}" for c, _ in asignadas]
    dim["comuna_exacta"] = [int(dentro) for _, dentro in asignadas]
    dim["barrio"] = [ubicar(r.lon, r.lat, barrios)[0] for r in dim.itertuples()]
    dim["grupo_funcional"] = dim.clave.map(grupo_funcional)

    # Comuna segun la mayoria de las bocas de acceso, para validacion cruzada
    bocas = pd.read_csv(f"{DATOS}/externos/bocas-de-subte.csv")
    bocas["clave"] = bocas.estacion.map(normalizar)
    con_dato = bocas[bocas.comuna.notna()]
    conteo = con_dato.groupby(["clave", "comuna"]).size().rename("bocas").reset_index()
    conteo["orden"] = conteo.groupby("clave").bocas.rank(method="first", ascending=False)
    conteo["comunas_distintas"] = conteo.groupby("clave").comuna.transform("nunique")
    mayoria = (conteo[conteo.orden == 1][["clave", "comuna", "comunas_distintas"]]
               .rename(columns={"comuna": "comuna_bocas"}))
    dim = dim.merge(mayoria, on="clave", how="left")
    dim["en_frontera"] = (dim.comunas_distintas.fillna(1) > 1).astype(int)

    # Clusters de la Etapa 3, si estan disponibles
    ruta_cl = f"{DATOS}/clusters-estaciones.csv"
    if os.path.exists(ruta_cl):
        cl = pd.read_csv(ruta_cl)
        cl["clave"] = cl.iloc[:, 0].map(normalizar)
        cols = [c for c in cl.columns if c.startswith("perfil_")]
        dim = dim.merge(cl.groupby("clave")[cols].first().reset_index(), on="clave", how="left")

    return dim.drop(columns=["comunas_distintas"])


def dim_calendario(fechas):
    cal = pd.DataFrame({"fecha": sorted(fechas)})
    cal["fecha_dt"] = pd.to_datetime(cal.fecha)
    feriados = holidays.Argentina(years=range(2014, 2027))
    cal["anio"] = cal.fecha_dt.dt.year
    cal["mes"] = cal.fecha_dt.dt.month
    cal["dia"] = cal.fecha_dt.dt.day
    cal["dia_semana"] = cal.fecha_dt.dt.dayofweek
    cal["dia_del_anio"] = cal.fecha_dt.dt.dayofyear
    cal["semana"] = cal.fecha_dt.dt.isocalendar().week.astype(int)
    cal["es_feriado"] = cal.fecha_dt.dt.date.map(lambda x: int(x in feriados))
    cal["es_finde"] = (cal.dia_semana >= 5).astype(int)
    # Los subperiodos salen de los quiebres de la serie, no del calendario administrativo
    cal["regimen"] = pd.cut(cal.anio, bins=[2013, 2019, 2022, 2026],
                            labels=["pre-pandemia", "pandemia", "nuevo regimen"]).astype(str)
    return cal.drop(columns=["fecha_dt"])


def main():
    if os.path.exists(BASE):
        os.remove(BASE)
    con = sqlite3.connect(BASE)

    print("dim_estacion ...", end=" ", flush=True)
    dim_e = dim_estacion()
    dim_e.to_sql("dim_estacion", con, index=False)
    print(f"{len(dim_e)} filas")

    print("hechos de flujo ...", end=" ", flush=True)
    horario = pd.read_csv(f"{DATOS}/agregado-horario.csv")
    horario["clave"] = horario.estacion.map(normalizar)
    descartadas = horario.clave.isin(BASURA).sum()
    horario = horario[~horario.clave.isin(BASURA)]

    horario[["fecha", "hora", "clave", "linea", "pax"]].to_sql(
        "hecho_flujo_horario", con, index=False, chunksize=200_000)
    diario = (horario.groupby(["fecha", "clave", "linea"], as_index=False)["pax"].sum())
    diario.to_sql("hecho_flujo_diario", con, index=False, chunksize=200_000)
    print(f"{len(horario):,} horarias y {len(diario):,} diarias "
          f"({descartadas} descartadas por nombre invalido)".replace(",", "."))

    print("dim_calendario ...", end=" ", flush=True)
    cal = dim_calendario(horario.fecha.unique())
    cal.to_sql("dim_calendario", con, index=False)
    print(f"{len(cal)} fechas")

    print("dim_tarifa ...", end=" ", flush=True)
    t = pd.read_csv(f"{DATOS}/registro-historico-del-precio-del-boleto.csv")
    t = (t.drop(columns=["mes"])
          .rename(columns={"año": "anio", "mes_numero": "mes", "precio": "tarifa_nominal"})
          .dropna(subset=["tarifa_nominal"])
          .drop_duplicates(subset=["anio", "mes"]))
    t[t.anio >= 2014].to_sql("dim_tarifa", con, index=False)
    print(f"{len(t[t.anio >= 2014])} meses (hasta {int(t.anio.max())})")

    print("hecho_modo_transporte ...", end=" ", flush=True)
    ruta_modo = f"{DATOS}/externos/sube-amba-viajes-mensuales-por-modo-2013-2026.csv"
    if os.path.exists(ruta_modo):
        m = pd.read_csv(ruta_modo)
        m["anio"] = m.mes.str[:4].astype(int)
        m["mes_n"] = m.mes.str[5:7].astype(int)
        (m.rename(columns={"COLECTIVO": "colectivo", "SUBTE": "subte", "TREN": "tren"})
          [["anio", "mes_n", "colectivo", "subte", "tren", "fuente"]]
          .rename(columns={"mes_n": "mes"})
          .to_sql("hecho_modo_transporte", con, index=False))
        print(f"{len(m)} meses")
    else:
        print("no disponible")

    print("indices ...", end=" ", flush=True)
    for sql in [
        "CREATE INDEX ix_fh_fecha ON hecho_flujo_horario(fecha)",
        "CREATE INDEX ix_fh_clave ON hecho_flujo_horario(clave)",
        "CREATE INDEX ix_fd_fecha ON hecho_flujo_diario(fecha)",
        "CREATE INDEX ix_fd_clave ON hecho_flujo_diario(clave)",
        "CREATE INDEX ix_cal_fecha ON dim_calendario(fecha)",
        "CREATE UNIQUE INDEX ix_est_clave ON dim_estacion(clave)",
    ]:
        con.execute(sql)
    con.commit()
    print("listos")

    tam = os.path.getsize(BASE) / 1024**2
    print(f"\nbase creada: {BASE}  ({tam:,.0f} MB)".replace(",", "."))
    for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"):
        n = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        print(f"  {t:<24} {n:>10,}".replace(",", "."))
    con.close()


if __name__ == "__main__":
    main()
