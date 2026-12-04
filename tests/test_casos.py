"""Pruebas de src/casos.py (solo pandas/numpy):  pytest tests/test_casos.py"""
import numpy as np
import pandas as pd
import pytest

from src.casos import (CLASES, CLASES_AMPLIACION, COLUMNAS_CLASES, asignar_cuotas, estrato,
                       seleccionar_casos, seleccionar_casos_clases, tabla_recuentos)


def _tabla(n_mel_fn=80, n_mel_tp=60, seed=0):
    rng = np.random.default_rng(seed)
    filas = []
    destinos = rng.choice(["nv", "bkl", "bcc", "akiec", "df"], size=n_mel_fn, p=[.5, .3, .1, .05, .05])
    for i, d in enumerate(destinos):
        filas.append((f"FN{i:03d}", f"L{i // 2:03d}", "mel", d))      # dos imágenes por lesión
    for i in range(n_mel_tp):
        filas.append((f"TP{i:03d}", f"T{i:03d}", "mel", "mel"))
    for i in range(50):
        filas.append((f"NV{i:03d}", f"N{i:03d}", "nv", "nv"))
    df = pd.DataFrame(filas, columns=["image_id", "lesion_id", "y_true", "y_pred"])
    p = rng.dirichlet(np.ones(7), size=len(df))
    for j, c in enumerate(CLASES):
        df[f"p_{c}"] = p[:, j]
    return df


def _fn(df):
    f = df[(df.y_true == "mel") & (df.y_pred != "mel")]
    return f[["image_id", "lesion_id", "y_pred", "p_mel"]]


def test_estrato():
    assert [estrato(c) for c in ("nv", "bkl", "bcc", "mel")] == ["nv", "bkl", "otras", "otras"]


def test_cuotas_suman_n_y_respetan_minimo_y_disponibilidad():
    c = asignar_cuotas({"nv": 100, "bkl": 40, "otras": 3}, n=30, minimo=5)
    assert sum(c.values()) == 30 and c["otras"] == 3 and c["bkl"] >= 5 and c["nv"] > c["bkl"]


def test_cuotas_toma_todo_si_hay_menos_de_n():
    assert asignar_cuotas({"nv": 10, "bkl": 4, "otras": 2}) == {"nv": 10, "bkl": 4, "otras": 2}


@pytest.mark.parametrize("arch,n_fn", [("densenet121", 30), ("efficientnetb0", 30)])
def test_muestra_30_por_red_sin_lesiones_repetidas_y_determinista(arch, n_fn):
    df = _tabla()
    a = seleccionar_casos(arch, df, _fn(df), semilla=42)
    b = seleccionar_casos(arch, df, _fn(df), semilla=42)
    assert a.equals(b)
    assert (a.tipo_caso == "FN").sum() == n_fn and (a.tipo_caso == "TP").sum() == 30
    assert not a[a.tipo_caso == "FN"].lesion_id.duplicated().any()
    assert set(a[a.tipo_caso == "FN"].estrato) <= {"nv", "bkl", "otras"}
    assert set(a[a.tipo_caso == "FN"].clase_predicha) != {"mel"}
    assert (a[a.tipo_caso == "TP"].clase_predicha == "mel").all()


def test_resnet50_incluye_todos_los_fn():
    df = _tabla()
    fn = _fn(df)
    r = seleccionar_casos("resnet50", df, fn, semilla=42)
    assert set(r[r.tipo_caso == "FN"].image_id) == set(fn.image_id)
    assert (r.tipo_caso == "TP").sum() == 30


def test_columnas_de_anotacion_vacias_y_p_pred():
    df = _tabla()
    r = seleccionar_casos("densenet121", df, _fn(df), semilla=1)
    assert (r[["zona_atencion", "criterios_abcde", "comentario"]] == "").all().all()
    fila = r.iloc[0]
    assert fila.p_pred == df.set_index("image_id").loc[fila.image_id, f"p_{fila.clase_predicha}"]


def test_falla_si_los_fn_no_coinciden():
    df = _tabla()
    with pytest.raises(RuntimeError):
        seleccionar_casos("resnet50", df, _fn(df).iloc[1:], semilla=1)


# ---------------------------------------------------------------------------
# Ampliación para OE5: clases distintas de mel
# ---------------------------------------------------------------------------

def _tabla_clases(seed=0):
    """25 aciertos y 14 errores por clase (dos imágenes por lesión); df solo tiene 2 errores."""
    rng = np.random.default_rng(seed)
    filas = []
    for c in CLASES_AMPLIACION:
        for i in range(25):
            filas.append((f"{c}_ok{i:02d}", f"{c}_L{i // 2:02d}", c, c))
        otros = [k for k in CLASES if k != c]
        for i in range(2 if c == "df" else 14):
            lesion = i if c == "df" else i // 2          # df: dos errores de lesiones distintas
            filas.append((f"{c}_er{i:02d}", f"{c}_E{lesion:02d}", c, str(rng.choice(otros))))
    for i in range(40):
        filas.append((f"mel_tp{i:02d}", f"M{i:03d}", "mel", "mel"))
    for i in range(10):
        filas.append((f"mel_fn{i:02d}", f"F{i:03d}", "mel", "nv"))
    df = pd.DataFrame(filas, columns=["image_id", "lesion_id", "y_true", "y_pred"])
    p = rng.dirichlet(np.ones(7), size=len(df))
    for j, c in enumerate(CLASES):
        df[f"p_{c}"] = p[:, j]
    return df


def test_clases_excluye_mel_y_respeta_los_maximos():
    c = seleccionar_casos_clases("resnet50", _tabla_clases(), semilla=42)
    assert list(c.columns) == COLUMNAS_CLASES
    assert "mel" not in set(c.clase_real) and set(c.clase_real) == set(CLASES_AMPLIACION)
    assert set(c.resultado) == {"acierto", "error"}
    assert c.groupby(["clase_real", "resultado"]).size().max() <= 10


def test_clases_una_imagen_por_lesion_y_determinista():
    df = _tabla_clases()
    a = seleccionar_casos_clases("resnet50", df, semilla=42)
    b = seleccionar_casos_clases("resnet50", df, semilla=42)
    assert a.equals(b)
    assert not a.lesion_id.duplicated().any()


def test_clases_toma_todas_las_lesiones_si_hay_menos_de_las_pedidas():
    c = seleccionar_casos_clases("resnet50", _tabla_clases(), semilla=42)
    n = c.groupby(["clase_real", "resultado"]).size()
    assert n[("df", "error")] == 2                      # solo hay 2 errores de df
    assert n[("akiec", "error")] == 7                   # 14 imágenes = 7 lesiones
    assert n[("akiec", "acierto")] == 10                # 13 lesiones, se piden 10


def test_clases_acierto_y_error_son_coherentes_con_la_prediccion():
    c = seleccionar_casos_clases("densenet121", _tabla_clases(), semilla=7)
    ok, er = c[c.resultado == "acierto"], c[c.resultado == "error"]
    assert (ok.clase_predicha == ok.clase_real).all()
    assert (er.clase_predicha != er.clase_real).all()


def test_clases_p_real_y_p_pred_vienen_de_la_tabla():
    df = _tabla_clases()
    c = seleccionar_casos_clases("efficientnetb0", df, semilla=3)
    indexada = df.set_index("image_id")
    for _, f in c.iterrows():
        assert f.p_real == indexada.loc[f.image_id, f"p_{f.clase_real}"]
        assert f.p_pred == indexada.loc[f.image_id, f"p_{f.clase_predicha}"]


def test_clases_no_comparte_imagenes_con_los_casos_de_mel():
    df = _tabla_clases()
    mel = seleccionar_casos("densenet121", df, _fn(df), semilla=42)
    otras = seleccionar_casos_clases("densenet121", df, semilla=42)
    assert not set(mel.image_id) & set(otras.image_id)


def test_clases_respeta_n_personalizado_y_devuelve_vacio_sin_casos():
    c = seleccionar_casos_clases("resnet50", _tabla_clases(), semilla=1, n_acierto=3, n_error=2)
    n = c.groupby(["clase_real", "resultado"]).size()
    assert (n.xs("acierto", level="resultado") == 3).all() and n.xs("error", level="resultado").max() == 2
    solo_mel = _tabla_clases()
    solo_mel = solo_mel[solo_mel.y_true == "mel"]
    vacio = seleccionar_casos_clases("resnet50", solo_mel, semilla=1)
    assert vacio.empty and list(vacio.columns) == COLUMNAS_CLASES


def test_tabla_recuentos():
    df = _tabla_clases()
    c = seleccionar_casos_clases("resnet50", df, semilla=42)
    r = tabla_recuentos(df, c).set_index(["clase", "resultado"])
    assert len(r) == 2 * len(CLASES_AMPLIACION)
    assert r.loc[("df", "error"), "imagenes"] == 2 and r.loc[("df", "error"), "seleccionados"] == 2
    assert r.loc[("akiec", "error"), "imagenes"] == 14 and r.loc[("akiec", "error"), "lesiones"] == 7
    assert r.loc[("akiec", "acierto"), "imagenes"] == 25 and r.loc[("akiec", "acierto"), "seleccionados"] == 10
    assert r.seleccionados.sum() == len(c)
