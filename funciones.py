"""Funciones reproducibles para el TFI de Probabilidad y Estadística."""
from math import comb, factorial, exp
import numpy as np
import pandas as pd


def preparar(datos, parametros):
    """Limpia roles, deriva categorías y devuelve la población df_pob."""
    salida = datos.copy()
    salida["date"] = pd.to_datetime(salida["date"], errors="coerce")
    for columna in ["actual_productivity", "targeted_productivity", "idle_men", "team"]:
        salida[columna] = pd.to_numeric(salida[columna], errors="coerce")
    salida["department_clean"] = (
        salida["department"].astype("string").str.strip().str.lower()
        .replace({"sweing": "sewing"})
    )
    orden = parametros["ordinalidad"]["orden_original"]
    salida["quarter"] = pd.Categorical(salida["quarter"], categories=orden, ordered=True)
    mapa = parametros["ordinalidad"]["agrupacion_o_3"]
    salida["o_3"] = pd.Categorical(
        salida["quarter"].astype("string").map(mapa),
        categories=parametros["ordinalidad"]["categorias_o_3"], ordered=True
    )
    real = salida["actual_productivity"]
    meta = salida["targeted_productivity"]
    salida["B"] = (real < meta).where(real.notna() & meta.notna()).astype("boolean")
    salida["X"] = salida["actual_productivity"]
    salida["W"] = salida["idle_men"]
    salida["G"] = salida["department_clean"]
    salida["O"] = salida["o_3"]
    salida["U"] = salida["team"]
    cortes = parametros["variables_derivadas"]["w_grupo_cortes"]
    salida["w_grupo"] = pd.cut(
        salida["W"], bins=[-np.inf, *cortes, np.inf],
        labels=parametros["variables_derivadas"]["w_grupo_etiquetas"],
        include_lowest=True, ordered=True
    )
    roles = [parametros["roles"][r] for r in ["X", "W", "G", "O", "B", "U"]]
    salida = salida.dropna(subset=roles).drop_duplicates().reset_index(drop=True)
    return salida


def media(valores):
    """Media aritmética propia, calculada sin NumPy ni pandas."""
    datos = [float(v) for v in valores]
    if not datos:
        raise ValueError("No se puede calcular la media de una lista vacía.")
    return sum(datos) / len(datos)


def varianza_pob(valores):
    """Varianza poblacional propia, con divisor N (ddof=0)."""
    datos = [float(v) for v in valores]
    if not datos:
        raise ValueError("No se puede calcular la varianza de una lista vacía.")
    m = media(datos)
    return sum((v - m) ** 2 for v in datos) / len(datos)


def mediana(valores):
    """Mediana propia, calculada ordenando los datos."""
    datos = sorted(float(v) for v in valores)
    if not datos:
        raise ValueError("No se puede calcular la mediana de una lista vacía.")
    mitad = len(datos) // 2
    if len(datos) % 2:
        return datos[mitad]
    return (datos[mitad - 1] + datos[mitad]) / 2


def bayes(priori, verosimilitud):
    """Devuelve P(E_i|B) a partir de priors y P(B|E_i)."""
    numeradores = np.asarray(priori, dtype=float) * np.asarray(verosimilitud, dtype=float)
    total = numeradores.sum()
    if total <= 0:
        raise ValueError("La evidencia debe tener probabilidad positiva.")
    return numeradores / total


def pmf_binomial(k, n, p):
    """P(X=k) para X~Binomial(n,p), calculada con math.comb."""
    if k < 0 or k > n:
        return 0.0
    return comb(n, k) * p**k * (1-p)**(n-k)


def pmf_hipergeometrica(k, N, K, n):
    """P(X=k) hipergeométrica: N población, K éxitos, n extracciones."""
    minimo = max(0, n - (N-K))
    maximo = min(n, K)
    if k < minimo or k > maximo:
        return 0.0
    return comb(K, k) * comb(N-K, n-k) / comb(N, n)


def pmf_poisson(k, lam):
    """P(Y=k) para una Poisson de parámetro lambda."""
    if k < 0 or lam < 0:
        return 0.0
    return exp(-lam) * lam**k / factorial(k)


def pmf_empirica(valores):
    """Construye una PMF empírica normalizada a partir de conteos observados."""
    conteos = pd.Series(valores).value_counts().sort_index()
    return conteos / conteos.sum()


def resumen_poblacional(serie):
    """Calcula resumen numérico poblacional, incluidos cuantiles y asimetría."""
    from scipy import stats
    valores = pd.Series(serie).dropna().to_numpy(dtype=float)
    if len(valores) == 0:
        raise ValueError("La serie no contiene valores válidos.")
    cuantiles = np.quantile(valores, [0.10, 0.25, 0.50, 0.75, 0.90])
    desviacion = valores.std(ddof=0)
    return {
        "n": len(valores), "media": valores.mean(), "mediana": np.median(valores),
        "moda": pd.Series(valores).mode().tolist()[:3],
        "P10": cuantiles[0], "Q1": cuantiles[1], "Q2": cuantiles[2],
        "Q3": cuantiles[3], "P90": cuantiles[4], "rango": np.ptp(valores),
        "RIC": cuantiles[3]-cuantiles[1], "varianza poblacional": valores.var(ddof=0),
        "desvío poblacional": desviacion, "CV (%)": 100*desviacion/valores.mean(),
        "asimetría": stats.skew(valores, bias=True)
    }


def probabilidad_conjunto(evento, espacio_muestral):
    """Calcula P(evento) como razón de cardinalidades para una población finita."""
    if not espacio_muestral:
        raise ValueError("El espacio muestral no puede estar vacío.")
    if not set(evento).issubset(set(espacio_muestral)):
        raise ValueError("El evento debe ser un subconjunto del espacio muestral.")
    return len(evento) / len(espacio_muestral)
