import unicodedata
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def limpiar_texto(texto: str) -> str:
    texto = str(texto).strip()
    sin_acentos = "".join(
        c for c in unicodedata.normalize("NFD", texto)
        if unicodedata.category(c) != "Mn"
    )
    return sin_acentos.title()


def normalizar_nacionalidad(nac: str) -> str:
    mapa = {
        "Cuba": "Cubana",
        "Colombia": "Colombiana",
        "Haiti": "Haitiana",
        "Peru": "Peruana",
        "Ecuador": "Ecuatoriana",
        "Nicaragua": "Nicaraguense",
        "Bolivia": "Boliviana",
        "Uruguay": "Uruguaya",
        "Nigeria": "Nigeriana",
        "Republica Dominicana": "Dominicana",
    }
    return mapa.get(nac, nac)


# 1. Carga y limpieza de datos
df = pd.read_csv("total_alumnos_4to_tri_25.csv")

cols_texto = ["campus", "grado_academico", "postgrado", "orientacion", "nacionalidad"]
for col in cols_texto:
    df[col] = df[col].apply(limpiar_texto)

df["nacionalidad"] = df["nacionalidad"].apply(normalizar_nacionalidad)
df = df.drop(columns=["periodicidad"], errors="ignore").dropna()

# 2. Variable objetivo (y): 1 = Posgrado (Maestría/Doctorado/Especialidad), 0 = Pregrado/Técnico
df["es_posgrado"] = df["grado_academico"].apply(
    lambda g: 1 if any(k in g for k in ["Doctorado", "Maestria", "Especial"]) else 0
)

# 3. Variables de entrada (X - 5 variables) y salida (y)
features = ["campus", "postgrado", "orientacion", "nacionalidad", "total"]
X = df[features]
y = df["es_posgrado"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 4. Pipeline de preprocesamiento + Random Forest
preprocesador = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            ["campus", "postgrado", "orientacion", "nacionalidad"],
        ),
        ("num", "passthrough", ["total"]),
    ]
)

modelo = Pipeline(
    steps=[
        ("preprocesador", preprocesador),
        ("clasificador", RandomForestClassifier(n_estimators=200, random_state=42)),
    ]
)

modelo.fit(X_train, y_train)

# 5. Evaluación
y_pred = modelo.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Precisión del modelo (Accuracy): {acc * 100:.2f}%")
print("\nReporte de Clasificación:\n", classification_report(y_test, y_pred))

# 6. Guardar modelo, métricas y catálogos limpios para Streamlit
campus_totales = df.groupby("campus")["total"].first().to_dict()

artefacto = {
    "modelo": modelo,
    "accuracy": acc,
    "campus_totales": campus_totales,
    "postgrados": sorted(df["postgrado"].unique().tolist()),
    "orientaciones": sorted(df["orientacion"].unique().tolist()),
    "nacionalidades": sorted(df["nacionalidad"].unique().tolist()),
    "df_limpio": df,
}

joblib.dump(artefacto, "modelo_educacion.pkl")
print("Archivo 'modelo_educacion.pkl' exportado correctamente.")