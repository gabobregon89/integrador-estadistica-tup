# TFI de Probabilidad y Estadística

**Proyecto:** productividad laboral en equipos de confección  
**Estudiante:** Gabriel Andrés Obregón · **Legajo y semilla:** 31299 · **Comisión:** 3 ·

## Ficha de la base

| Campo | Información |
|---|---|
| Nombre | *Productivity Prediction of Garment Employees* (`garments_worker_productivity.csv`) |
| Fuente | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/597/productivity) · DOI [10.24432/C51S6D](https://doi.org/10.24432/C51S6D) |
| Licencia | CC BY 4.0, según la ficha UCI |
| Fecha de descarga | **05/10/2026** |
| Período | Enero–marzo de 2015 |
| Dimensiones originales | 1.197 filas × 15 columnas |
| Unidad de análisis | Registro agregado de productividad de un equipo para una jornada/fecha. Una fila no equivale a una persona. |
| Población de análisis | `df_pob`: 1.197 registros; cero duplicados exactos; sin faltantes en los seis roles. |
| Calidad relevante | `wip` conserva 506 ausencias; 37 valores de productividad real superan 1 y se conservan documentados, sin recorte automático. |

UCI informa que los datos fueron recolectados manualmente y validados por especialistas de la industria. La ficha no establece un muestreo probabilístico; las inferencias no se generalizan automáticamente a toda la industria.

### Pregunta de investigación

**¿Cómo se relacionan el departamento y el tramo del período con la probabilidad de que un registro equipo-jornada no alcance su meta de productividad?** El análisis describe asociaciones de la base, no causas ni el desempeño de trabajadores individuales.

### Roles

| Rol | Variable | Tipo estadístico | Uso |
|---|---|---|---|
| X | `actual_productivity` | Cuantitativa continua | Distribuciones, medidas resumen y comparación por grupo. |
| W | `idle_men` | Cuantitativa discreta | Conteo de trabajadores ociosos; frecuencias por valor y bandas. |
| G | `department_clean` | Cualitativa nominal, dos grupos | Contingencia, comparación y Bayes. Normaliza `sweing`/espacios a `sewing` y `finishing`. |
| O | `o_3` | Cualitativa ordinal, tres categorías | Ordena Inicio, Medio y Cierre para frecuencias acumuladas y partición de Bayes. Derivada de `quarter` (Q1–2, Q3, Q4–5). |
| B | `B` | Evento binario booleano | **No alcanzar la meta:** productividad real < meta. K=322 y P(B)=322/1.197=0,2690 (26,90%). |
| U | `team` | Unidad de agrupamiento | Equipo; 12 equipos, cada uno con varias filas, usado para los conteos empíricos de B. |

## Preparación y reproducibilidad

- `funciones.py` reúne las funciones propias: `preparar`, `media`, `varianza_pob`, `mediana`, `resumen_poblacional`, `bayes`, `probabilidad_conjunto` y las PMF empíricas, binomial, hipergeométrica y Poisson.
- `datos/parametros.json` registra roles, definición de B, orden ordinal, filtros y derivaciones, fecha de descarga, legajo/semilla y parámetros de simulación.
- `datos/df_pob.csv` es la base limpia generada por el notebook integrado; el CSV original permanece en `datos/garments_worker_productivity.csv`.
- Los muestreos aleatorios usan `numpy.random.default_rng(31299)`. Las funciones descriptivas poblacionales calculan varianza y desvío con `ddof=0`.

## Estructura del proyecto

```text
TP_FINAL/
├── datos/
│   ├── garments_worker_productivity.csv
│   ├── df_pob.csv
│   └── parametros.json
├── funciones.py
├── notebooks/
│   └── tfi_legajo_31299.ipynb
├── requirements.txt
├── README.md             # instrucciones para la versión conectada a GitHub
└── informe/
    ├── Informe_Integrador_Final.docx
    └── graficos/                 # PNG exportados desde Python con plt.savefig(dpi=150)
```

La versión conectada a GitHub se guarda como `notebooks/tfi_legajo_31299-copia.ipynb`; el notebook original `notebooks/tfi_legajo_31299.ipynb` permanece intacto y contiene una sección Markdown para cada Parte 1–5 del TFI. El informe en `informe/` integra además los TP6 y TP7 de la materia. Se conservaron en la raíz de `TP_FINAL` los archivos anteriores, incluidas las versiones previas del notebook y del informe.

El informe final contiene **8 tablas y 9 figuras**, por debajo de los máximos de 8 tablas y 10 gráficos de la guía. Cada elemento tiene título, unidades y fuente; los gráficos se exportaron con `matplotlib.pyplot.savefig(..., dpi=150)`, no son capturas de pantalla.

## Cómo ejecutar en Google Colab (copia conectada al repositorio)

1. Subir al repositorio la copia `notebooks/tfi_legajo_31299.ipynb` y guardar este archivo como `README.md` si se decide adoptar esta modalidad. No se modifica ni se reemplaza el notebook original.
2. Confirmar que el repositorio sea público y que contenga `datos/garments_worker_productivity.csv`, `datos/parametros.json` y `funciones.py` en la raíz del proyecto.
3. Abrir la copia desde GitHub con **Open in Colab** o desde Google Colab mediante **Archivo → Abrir notebook → GitHub**, buscando `gabobregon89/integrador-estadistica-tup` y seleccionando `notebooks/tfi_legajo_31299.ipynb`.
4. En Colab, seleccionar **Entorno de ejecución → Ejecutar todas**. La primera celda clona automáticamente el repositorio y carga el CSV, las funciones y los parámetros; no se requiere subirlos manualmente.
5. El notebook prepara `df_pob`, ejecuta las Partes 1–5, verifica resultados con `assert` y genera la base limpia y los gráficos en el espacio temporal de Colab. Para conservar esos resultados, descargarlos antes de cerrar la sesión.

La conexión usa la URL pública del repositorio, no requiere token ni credenciales. Si el repositorio se vuelve privado, la clonación automática fallará y habrá que cambiar la forma de acceso.

Dependencias probadas con Python 3.12.14: pandas, NumPy, matplotlib y SciPy; las versiones se encuentran en `requirements.txt`. Colab incluye estas bibliotecas habitualmente. Si se instala el entorno localmente, ejecutar `pip install -r requirements.txt`.

## Alcance para la exposición

El notebook conserva el desarrollo completo de las Partes 1–5. En todas las partes B mantiene el mismo significado —no alcanzar la meta— para que las probabilidades, simulaciones y conclusiones sean comparables.

