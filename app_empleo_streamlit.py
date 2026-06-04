import streamlit as st
import pandas as pd
from joblib import load
import numpy as np

# -------------------------PROCESO DE DESPLIEGUE------------------------------
# En consola:
# pip install scikit-learn==1.3.2

# 01 --------------------------Cargar el modelo-------------------------------------------
clf = load('modelo_rfempleo_tunning.joblib')

# 02 ---------------- Opciones para variables categóricas -----------------------
zona_geografica_options = [
    'Costa Norte', 'Costa Centro', 'Costa Sur',
    'Sierra Norte', 'Sierra Centro', 'Sierra Sur',
    'Selva', 'Lima Metropolitana'
]

estrato_options = [
    'De 500 000 a más habitantes',
    'De 100 000 a 499 999 habitantes',
    'De 50 000 a 99 999 habitantes',
    'De 20 000 a 49 999 habitantes',
    'De 2 000 a 19 999 habitantes',
    'De 500 a 1 999 habitantes',
    'Área de Empadronamiento Rural (AER) Compuesto',
    'Área de Empadronamiento Rural (AER) Simple'
]

parentesco_options = [
    'Jefe/Jefa', 'Esposo(a)/compañero(a)', 'Hijo(a)/Hijastro(a)',
    'Yerno/Nuera', 'Nieto(a)', 'Padres/Suegros',
    'Otros parientes', 'Trabajador Hogar', 'Pensionista',
    'Otros no parientes', 'Hermano(a)'
]

sexo_options = ['Hombre', 'Mujer']

estado_civil_options = [
    'Conviviente', 'Casado(a)', 'Viudo(a)',
    'Divorciado(a)', 'Separado(a)', 'Soltero(a)'
]

estudios_options = [
    'Sin nivel', 'Educación inicial',
    'Primaria incompleta', 'Primaria completa',
    'Secundaria incompleta', 'Secundaria completa',
    'Superior no universitaria Incompleta', 'Superior no universitaria completa',
    'Superior universitaria incompleta', 'Superior universitaria completa',
    'Maestria/Doctorado', 'Básica especial'
]

ultimo_anio_options = [
    'Sin nivel', 'Primer nivel', 'Segundo nivel', 'Tercer nivel',
    'Cuarto nivel', 'Quinto nivel', 'Sexto nivel', 'Séptimo nivel'
]

sector_estudios_options = ['No aplica', 'Estatal', 'No Estatal']

# 03 ------------- Variables globales y función de reseteo -------------------------
def reset_inputs():
    st.session_state['zona_geografica'] = zona_geografica_options[0]
    st.session_state['estrato'] = estrato_options[0]
    st.session_state['parentesco'] = parentesco_options[0]
    st.session_state['sexo'] = sexo_options[0]
    st.session_state['edad'] = 18
    st.session_state['estado_civil'] = estado_civil_options[0]
    st.session_state['estudios'] = estudios_options[0]
    st.session_state['ultimo_anio'] = ultimo_anio_options[0]
    st.session_state['sector_estudios'] = sector_estudios_options[0]

# Inicializar estado si no existe
if 'zona_geografica' not in st.session_state:
    reset_inputs()

# ------------------------ Título -------------------------------------------------
st.title("Modelo Predictivo de Empleo en Perú con Random Forest Classifier")
st.markdown(
    "Este modelo predice si una persona tiene o no empleo, "
    "basado en características sociodemográficas de la ENAHO 2025."
)
st.markdown("---")

# ------------------------------------ Formulario en dos columnas ------------------------------------
with st.form("empleo_form"):
    col1, col2 = st.columns(2)

    with col1:
        zona_geografica = st.selectbox(
            "**Zona Geográfica**",
            zona_geografica_options,
            index=zona_geografica_options.index(st.session_state['zona_geografica'])
        )
        estrato = st.selectbox(
            "**Estrato**",
            estrato_options,
            index=estrato_options.index(st.session_state['estrato'])
        )
        parentesco = st.selectbox(
            "**Parentesco con el Jefe del Hogar**",
            parentesco_options,
            index=parentesco_options.index(st.session_state['parentesco'])
        )
        sexo = st.selectbox(
            "**Sexo**",
            sexo_options,
            index=sexo_options.index(st.session_state['sexo'])
        )
        edad = st.number_input(
            "**Edad**",
            min_value=0,
            max_value=120,
            value=st.session_state['edad'],
            step=1
        )

    with col2:
        estado_civil = st.selectbox(
            "**Estado Civil**",
            estado_civil_options,
            index=estado_civil_options.index(st.session_state['estado_civil'])
        )
        estudios = st.selectbox(
            "**Nivel de Estudios**",
            estudios_options,
            index=estudios_options.index(st.session_state['estudios'])
        )
        ultimo_anio = st.selectbox(
            "**Último Año Aprobado**",
            ultimo_anio_options,
            index=ultimo_anio_options.index(st.session_state['ultimo_anio'])
        )
        sector_estudios = st.selectbox(
            "**Sector de Estudios**",
            sector_estudios_options,
            index=sector_estudios_options.index(st.session_state['sector_estudios'])
        )

    predict_button = st.form_submit_button("Predecir")

# ----------------------------------------- Predicción -------------------------------------------------
if predict_button:
    data = {
        'ZONA_GEOGRAFICA': [zona_geografica],
        'ESTRATO': [estrato],
        'PARENTESCO_CON_JEFE': [parentesco],
        'SEXO': [sexo],
        'EDAD': [edad],
        'ESTADO_CIVIL': [estado_civil],
        'ESTUDIOS': [estudios],
        'ULTIMO_AÑO_APROBADO': [ultimo_anio],
        'SECTOR_ESTUDIOS': [sector_estudios]
    }
    df = pd.DataFrame(data)

    # Realizar predicción
    probabilities_classes = clf.predict_proba(df)[0]
    class_predicted = np.argmax(probabilities_classes)

    # EMPLEO: 0 = Sin empleo, 1 = Con empleo
    if class_predicted == 1:
        outcome = "Con Empleo"
        probability = probabilities_classes[1]
        style_result = 'background-color: lightgreen; font-size: larger; padding: 10px;'
    else:
        outcome = "Sin Empleo"
        probability = probabilities_classes[0]
        style_result = 'background-color: lightcoral; font-size: larger; padding: 10px;'

    result_html = (
        f"<div style='{style_result}'>"
        f"La predicción fue: <strong>'{outcome}'</strong> "
        f"con una probabilidad de {round(float(probability), 4)}"
        f"</div>"
    )
    st.markdown(result_html, unsafe_allow_html=True)

# --------------------------- Botón de Resetear ------------------------------------
if st.button("Resetear"):
    reset_inputs()
    st.rerun()

# streamlit run app_empleo_streamlit.py       en la consola
# pip freeze > requirements.txt