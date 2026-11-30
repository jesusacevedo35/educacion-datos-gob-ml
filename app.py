import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from groq import Groq

st.set_page_config(
    page_title="Educación Predictiva • datos.gob.mx",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource
def cargar_artefacto():
    return joblib.load("modelo_educacion.pkl")


def obtener_modelo_groq_activo(client: Groq) -> str:
    """Detecta dinámicamente un modelo de chat activo en Groq."""
    modelos = client.models.list().data
    ids_disponibles = [
        m.id for m in modelos
        if "whisper" not in m.id.lower()
        and "guard" not in m.id.lower()
        and "tts" not in m.id.lower()
    ]
    preferidos = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768"]
    for pref in preferidos:
        if pref in ids_disponibles:
            return pref
    return ids_disponibles[0] if ids_disponibles else "llama-3.3-70b-versatile"


artefacto = cargar_artefacto()
modelo = artefacto["modelo"]
accuracy = artefacto["accuracy"]
campus_totales = artefacto["campus_totales"]
df_limpio = artefacto["df_limpio"]

# Encabezado
st.title("🎓 Predicción de Perfil Académico y Estrategia Educativa (COLPOS)")
st.markdown(
    "Análisis predictivo con datos abiertos de **datos.gob.mx** (*4to Trimestre 2025*) "
    "para optimizar becas de posgrado, movilidad internacional e infraestructura científica."
)

# Métricas superiores
col1, col2, col3, col4 = st.columns(4)
col1.metric("Precisión del Modelo (ML)", f"{accuracy * 100:.2f}%", "Meta: ≥ 80%")
col2.metric("Registros Analizados", f"{len(df_limpio):,}")
col3.metric("Campus Evaluados", len(campus_totales))
col4.metric("Programas Académicos", len(artefacto["postgrados"]))

st.divider()

# Panel lateral con controles de entrada (X)
st.sidebar.header("⚙️ Parámetros de Consulta (Variables X)")
campus_sel = st.sidebar.selectbox("Campus", sorted(campus_totales.keys()))
total_sel = st.sidebar.number_input(
    "Matrícula Total del Campus",
    min_value=10,
    max_value=2000,
    value=int(campus_totales[campus_sel]),
    step=5,
)
postgrado_sel = st.sidebar.selectbox("Programa / Postgrado", artefacto["postgrados"])
orientacion_sel = st.sidebar.selectbox("Orientación / Línea", artefacto["orientaciones"])
nacionalidad_sel = st.sidebar.selectbox("Nacionalidad", artefacto["nacionalidades"])

# Predicción en tiempo real
entrada = pd.DataFrame(
    [
        {
            "campus": campus_sel,
            "postgrado": postgrado_sel,
            "orientacion": orientacion_sel,
            "nacionalidad": nacionalidad_sel,
            "total": total_sel,
        }
    ]
)

prediccion = modelo.predict(entrada)[0]
probabilidades = modelo.predict_proba(entrada)[0]
prob_posgrado = probabilidades[1] * 100
prob_pregrado = probabilidades[0] * 100

etiqueta_pred = (
    "Posgrado / Investigación (Maestría o Doctorado)"
    if prediccion == 1
    else "Pregrado / Técnico / Licenciatura"
)

# Resultados de ML y Gráficas
izq, der = st.columns([1.1, 1.4])

with izq:
    st.subheader("🔮 Resultado del Modelo Predictivo")
    st.success(f"**Perfil Predicho:** {etiqueta_pred}")

    m1, m2 = st.columns(2)
    m1.metric("Prob. Posgrado", f"{prob_posgrado:.1f}%")
    m2.metric("Prob. Pregrado/Técnico", f"{prob_pregrado:.1f}%")

    fig_prob = px.bar(
        x=["Pregrado / Técnico", "Posgrado / Investigación"],
        y=[prob_pregrado, prob_posgrado],
        labels={"x": "Nivel de Formación", "y": "Probabilidad (%)"},
        title="Distribución de Probabilidad (predict_proba)",
        color=["Pregrado / Técnico", "Posgrado / Investigación"],
        color_discrete_sequence=["#60a5fa", "#8b5cf6"],
    )
    fig_prob.update_layout(showlegend=False, height=300)
    st.plotly_chart(fig_prob, use_container_width=True)

with der:
    st.subheader("📊 Panorama Nacional en datos.gob.mx")
    resumen_campus = (
        df_limpio.groupby(["campus", "es_posgrado"])
        .size()
        .reset_index(name="registros")
    )
    resumen_campus["Nivel"] = resumen_campus["es_posgrado"].map(
        {1: "Posgrado", 0: "Pregrado/Técnico"}
    )
    fig_campus = px.bar(
        resumen_campus,
        x="campus",
        y="registros",
        color="Nivel",
        barmode="group",
        title="Registros por Campus y Nivel Académico",
        color_discrete_sequence=["#8b5cf6", "#34d399"],
    )
    fig_campus.update_layout(height=395)
    st.plotly_chart(fig_campus, use_container_width=True)

st.divider()

# Integración con Groq API
st.subheader("🤖 Recomendaciones Estratégicas y de Impacto Social (Groq AI)")

if st.button("✨ Generar Estrategia Educativa con IA", type="primary"):
    api_key = st.secrets.get("GROQ_API_KEY", "")
    if not api_key:
        st.error("Falta configurar 'GROQ_API_KEY' en .streamlit/secrets.toml o en Streamlit Cloud.")
    else:
        with st.spinner("Consultando modelo activo en Groq..."):
            try:
                client = Groq(api_key=api_key)
                modelo_activo = obtener_modelo_groq_activo(client)

                prompt = f"""
                Eres un asesor de políticas públicas educativas en México especializado en datos abiertos (datos.gob.mx).
                Con base en la siguiente predicción de Machine Learning sobre matrícula del Colegio de Postgraduados (COLPOS):
                - Campus: {campus_sel} (Matrícula: {total_sel} alumnos)
                - Programa: {postgrado_sel}
                - Orientación: {orientacion_sel}
                - Nacionalidad del estudiante: {nacionalidad_sel}
                - Predicción del modelo: {etiqueta_pred} (Confianza: {max(prob_posgrado, prob_pregrado):.1f}%)

                Genera una propuesta ejecutiva breve en español con 3 puntos concretos:
                1. Asignación de becas y apoyos económicos (ej. CONAHCYT o movilidad internacional si es extranjero).
                2. Fortalecimiento de infraestructura y vinculación científica según la orientación agrícola/tecnológica.
                3. Impacto social regional esperado en la zona del campus {campus_sel}.
                """

                respuesta = client.chat.completions.create(
                    model=modelo_activo,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.5,
                )

                st.caption(f"Modelo Groq detectado dinámicamente: `{modelo_activo}`")
                st.markdown(respuesta.choices[0].message.content)
            except Exception as e:
                st.error(f"Error al conectar con Groq API: {e}")