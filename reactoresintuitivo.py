import re
import urllib.parse
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import linregress

# ==============================================================================
# CONFIGURACIÓN GLOBAL DE LA APP
# ==============================================================================
st.set_page_config(
    page_title="Reactores Lab — Simulador Didáctico",
    page_icon="⚗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# PALETA DE COLORES LLAMATIVA, MODERNA Y AMIGABLE
# ==============================================================================
PALETA = {
    "turquesa": "#00B4D8",
    "indigo": "#5E60CE",
    "violeta": "#7209B7",
    "coral": "#FF595E",
    "naranja": "#FF9F1C",
    "menta": "#06D6A0",
    "azul": "#3A86FF",
    "oscuro": "#1D3557",
}

st.markdown("""
<style>
/* Oculta los botones de la esquina superior derecha (GitHub, Share, estrella y lápiz) */
[data-testid="stToolbarActions"],
.stAppDeployButton {
    display: none !important;
}
    /* Encabezado principal vibrante y amigable */
    .hero-box {
        padding: 1.4rem 1.8rem;
        border-radius: 18px;
        background: linear-gradient(135deg, #00B4D8 0%, #5E60CE 55%, #FF6B6B 100%);
        color: white;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(94, 96, 206, 0.25);
    }
    .hero-box h1 {
        color: white;
        margin: 0;
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: -0.3px;
    }
    .hero-box p {
        color: #F4F9FF;
        margin-top: 0.45rem;
        margin-bottom: 0;
        font-size: 1.03rem;
    }

    /* Tarjetas didácticas con borde colorido */
    .tip-card {
        padding: 0.95rem 1.15rem;
        border-left: 5px solid #FF9F1C;
        background: linear-gradient(90deg, rgba(255, 159, 28, 0.13) 0%, rgba(0, 180, 216, 0.06) 100%);
        border-radius: 10px;
        margin-bottom: 1rem;
    }

    /* Tarjetas de módulo en el inicio */
    .module-card {
        padding: 1rem 1.15rem;
        border-radius: 14px;
        border-top: 5px solid #00B4D8;
        background-color: rgba(0, 180, 216, 0.06);
        height: 100%;
    }
    .module-card.indigo {
        border-top-color: #5E60CE;
        background-color: rgba(94, 96, 206, 0.06);
    }
    .module-card.coral {
        border-top-color: #FF595E;
        background-color: rgba(255, 89, 94, 0.06);
    }

    /* Botones primarios más llamativos y amigables */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #5E60CE 0%, #00B4D8 100%);
        color: white;
        border: none;
        border-radius: 12px;
        font-weight: 700;
        padding: 0.55rem 1.2rem;
        box-shadow: 0 4px 12px rgba(0, 180, 216, 0.28);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 16px rgba(94, 96, 206, 0.35);
    }

    /* Tarjetas de métricas con acento de color */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(94, 96, 206, 0.08) 0%, rgba(0, 180, 216, 0.08) 100%);
        border-left: 4px solid #5E60CE;
        border-radius: 12px;
        padding: 0.75rem 1rem;
    }

    /* Barra de unidades activa */
    .unit-badge {
        display: inline-block;
        padding: 0.32rem 0.75rem;
        border-radius: 20px;
        background: linear-gradient(90deg, rgba(6, 214, 160, 0.16), rgba(0, 180, 216, 0.16));
        border: 1px solid rgba(0, 180, 216, 0.45);
        font-size: 0.88rem;
        font-weight: 600;
        margin-bottom: 0.75rem;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# UTILIDADES DE UNIDADES (TIEMPO Y VOLUMEN: s, min, h | cm³, L, m³, gal US, gal UK)
# ==============================================================================
UNIDADES_TIEMPO = ["s", "min", "h"]
ETIQUETAS_TIEMPO = {
    "s": "Segundos (s)",
    "min": "Minutos (min)",
    "h": "Horas (h)"
}
TIME_TO_S = {
    "s": 1.0,
    "min": 60.0,
    "h": 3600.0,
}

UNIDADES_VOLUMEN = ["cm³ (mL)", "L", "m³", "gal US", "gal UK"]
ETIQUETAS_VOLUMEN = {
    "cm³ (mL)": "Centímetros cúbicos (cm³ / mL)",
    "L": "Litros (L)",
    "m³": "Metros cúbicos (m³)",
    "gal US": "Galones estadounidenses (gal US)",
    "gal UK": "Galones imperiales (gal UK)",
}
VOL_TO_L = {
    "cm³ (mL)": 0.001,
    "L": 1.0,
    "m³": 1000.0,
    "gal US": 3.785411784,
    "gal UK": 4.54609,
}


def conv_vol(valor, u_origen, u_destino):
    """Convierte un volumen entre cm³, L, m³, gal US y gal UK."""
    return valor * VOL_TO_L[u_origen] / VOL_TO_L[u_destino]


def conv_time(valor, u_origen, u_destino):
    """Convierte un tiempo entre s, min y h."""
    return valor * TIME_TO_S[u_origen] / TIME_TO_S[u_destino]


def mostrar_tabla_equivalencias(vol_L=None, tiempo_s=None, titulo="🔄 Ver equivalencias en todas las unidades"):
    """Despliega una tabla limpia con equivalencias automáticas en s, min, h y cm³, L, m³, gal US, gal UK."""
    with st.expander(titulo):
        cols = st.columns(2 if (vol_L is not None and tiempo_s is not None) else 1)
        idx = 0
        if tiempo_s is not None:
            with cols[idx]:
                st.markdown("**⏱️ Equivalencias de Tiempo**")
                df_t = pd.DataFrame({
                    "Unidad": [ETIQUETAS_TIEMPO[u] for u in UNIDADES_TIEMPO],
                    "Valor": [conv_time(tiempo_s, "s", u) for u in UNIDADES_TIEMPO]
                })
                st.dataframe(df_t.style.format({"Valor": "{:,.4f}"}), use_container_width=True, hide_index=True)
            idx += 1
        if vol_L is not None:
            with cols[idx]:
                st.markdown("**🧪 Equivalencias de Volumen**")
                df_v = pd.DataFrame({
                    "Unidad": [ETIQUETAS_VOLUMEN[u] for u in UNIDADES_VOLUMEN],
                    "Valor": [conv_vol(vol_L, "L", u) for u in UNIDADES_VOLUMEN]
                })
                st.dataframe(df_v.style.format({"Valor": "{:,.4f}"}), use_container_width=True, hide_index=True)


def estilizar_ax(ax):
    """Aplica estilo limpio y amigable a cualquier eje de Matplotlib."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#8D99AE")
    ax.spines["bottom"].set_color("#8D99AE")
    ax.grid(True, linestyle="--", alpha=0.35, color="#8D99AE")


# ==============================================================================
# CONSTANTES DE NAVEGACIÓN Y CONTROL DE ESTADO
# ==============================================================================
BLOQUE_INICIO = "🏠 Inicio y Asistente"
BLOQUE_LAB = "🔬 Lab de Reactores"
BLOQUE_CINETICA = "🧪 Bloque 1: Cinética Química"
BLOQUE_REACTORES = "🏭 Bloque 2: Diseño de Reactores"
BLOQUE_ARREGLOS = "🔗 Bloque 3: Arreglos de Reactores"

BLOQUES = [BLOQUE_INICIO, BLOQUE_LAB, BLOQUE_CINETICA, BLOQUE_REACTORES, BLOQUE_ARREGLOS]

MODULOS_CINETICA = [
    "Método Integral (1 reactivo y A+B)",
    "Método Diferencial (Diferencias finitas)",
    "Cinética de Reacciones Reversibles",
    "Reacciones Complejas (Paralelas y Serie)",
    "Presión k = f(P) y Arrhenius k = f(T)"
]

MODULOS_REACTORES = [
    "Reactor Batch (Intermitente / Lotes)",
    "Reactores Continuos: RTCA y RTFP"
]

MODULOS_ARREGLOS = [
    "Serie, Paralelo y Combinados (RTCA/RTFP)"
]

if "bloque_nav" not in st.session_state:
    st.session_state["bloque_nav"] = BLOQUE_INICIO


def ir_a_modulo(bloque_dest, key_sub=None, mod_dest=None):
    """Callback para navegar directamente al bloque y módulo recomendados."""
    st.session_state["bloque_nav"] = bloque_dest
    if key_sub and mod_dest:
        st.session_state[key_sub] = mod_dest


# ==============================================================================
# BARRA LATERAL: NAVEGACIÓN, UNIDADES GLOBALES Y COMPARTIR QR
# ==============================================================================
st.sidebar.title("⚗️ Reactores Lab")
st.sidebar.caption("Simulador interactivo para Ingeniería de Reactores")

bloque = st.sidebar.radio(
    "1. Elige la etapa del curso:",
    BLOQUES,
    key="bloque_nav"
)

modulo = None
if bloque == BLOQUE_INICIO:
    modulo = "inicio"
elif bloque == BLOQUE_LAB:
    modulo = "lab_reactores"
elif bloque == BLOQUE_CINETICA:
    modulo = st.sidebar.selectbox(
        "2. Elige el tema de Cinética:",
        MODULOS_CINETICA,
        key="mod_cinetica"
    )
elif bloque == BLOQUE_REACTORES:
    modulo = st.sidebar.selectbox(
        "2. Elige el tipo de reactor:",
        MODULOS_REACTORES,
        key="mod_reactores"
    )
elif bloque == BLOQUE_ARREGLOS:
    modulo = st.sidebar.selectbox(
        "2. Elige el análisis de arreglos:",
        MODULOS_ARREGLOS,
        key="mod_arreglos"
    )

if bloque != BLOQUE_INICIO:
    st.sidebar.button(
        "🧭 Volver al Asistente",
        use_container_width=True,
        on_click=ir_a_modulo,
        args=(BLOQUE_INICIO,)
    )

# --- BOTONES DE OPCIONES DE UNIDADES (SIEMPRE DISPONIBLES) ---
st.sidebar.divider()
st.sidebar.subheader("⚙️ Unidades de Resultados")
u_tiempo_out = st.sidebar.radio(
    "⏱️ Unidad de tiempo:",
    UNIDADES_TIEMPO,
    index=1,
    horizontal=True,
    help="Los tiempos de reacción, vida media y residencia se mostrarán en esta unidad."
)
u_vol_out = st.sidebar.radio(
    "🧪 Unidad de volumen:",
    UNIDADES_VOLUMEN,
    index=1,
    horizontal=True,
    help="Los volúmenes calculados se mostrarán automáticamente en esta unidad (incluye gal US y gal UK)."
)

# --- COMPARTIR APP Y CÓDIGO QR ---
st.sidebar.divider()
with st.sidebar.expander("📲 Compartir App (Link y QR)"):
    st.caption("Pega aquí tu link público de Streamlit Cloud para generar un código QR escaneable:")
    url_publica = st.text_input(
        "URL pública de la app",
        value="https://reactores-lab.streamlit.app",
        help="Cuando publiques tu app en share.streamlit.io, pega aquí tu enlace real."
    )
    if url_publica.strip():
        url_encoded = urllib.parse.quote(url_publica.strip(), safe="")
        qr_img_url = f"https://api.qrserver.com/v1/create-qr-code/?size=240x240&margin=10&color=1D3557&bgcolor=FFFFFF&data={url_encoded}"
        st.image(qr_img_url, caption="Escanea para abrir Reactores Lab", use_container_width=True)
        st.markdown(f"🔗 [Abrir enlace directo]({url_publica.strip()})")

# --- GLOSARIO ---
with st.sidebar.expander("📘 Glosario rápido de símbolos"):
    st.markdown("""
    - **Batch:** Reactor intermitente (por lotes).
    - **RTCA (CSTR):** Reactor de Tanque Continuo Agitado.
    - **RTFP (PFR):** Reactor Tubular de Flujo Pistón.
    - **$C_{A0}, C_A$:** Concentración inicial y al tiempo $t$.
    - **$X$:** Conversión ($0$ a $1$, o $0\%$ a $100\%$).
    - **$k$:** Constante de velocidad de reacción.
    - **$K_{eq}, K_p$:** Constante de equilibrio químico.
    - **$Q$ o $v_0$:** Flujo volumétrico de entrada.
    - **$\\theta$ o $\\tau$:** Tiempo de residencia ($V/Q$).
    - **$\\delta$:** Factor de expansión por cambio de moles en gas.
    - **1 gal US** = $3.7854\\text{ L}$ | **1 gal UK** = $4.5461\\text{ L}$.
    """)


def mostrar_encabezado(titulo, subtitulo):
    st.markdown(f"""
    <div class="hero-box">
        <h1>{titulo}</h1>
        <p>{subtitulo}</p>
    </div>
    <div class="unit-badge">
        ⚙️ Unidades activas de salida → ⏱️ Tiempo: <b>{u_tiempo_out}</b> &nbsp;|&nbsp; 🧪 Volumen: <b>{u_vol_out}</b> (cámbialas en el menú izquierdo)
    </div>
    """, unsafe_allow_html=True)




# ==============================================================================
# MOTOR INTELIGENTE DEL LAB DE REACTORES (INTERPRETA Y RESUELVE ENUNCIADOS)
# ==============================================================================
EJEMPLOS_LAB = {
    "— Elige un ejemplo o escribe el tuyo abajo —": "",
    "1. RTFP líquido A → B (10 L/min, k = 0.23 min⁻¹, X = 90%)": (
        "La reacción A → B se efectúa en un RTFP donde el flujo volumétrico de entrada es constante "
        "de 10 L/min. Determina el volumen del reactor requerido para obtener una conversión del 90% "
        "si k es igual a 0.23 min-1 y la reacción es de primer orden."
    ),
    "2. Gas con 50% inertes (6 L/s, 10 atm, 149 °C, X = 80%, RTCA y RTFP)": (
        "Una mezcla de gases consiste en 50% de A y 50% de gases inertes, ingresa a un reactor con una "
        "velocidad de flujo de 6 L/s a 10 atm y 149 °C. La reacción es de primer orden con constante "
        "k = 0.0434 s-1 (sin cambio neto de moles, delta = 0). Determine el volumen necesario para "
        "alcanzar el 80% de conversión en un RTCA y en un RTFP."
    ),
    "3. Reactor Batch con producción (Acetato de Butilo, 100 lb/h, tM = 30 min)": (
        "Se desea producir acetato de butilo en un reactor batch operando a 100 °C con una producción "
        "de 100 lb/h. Alimentación de 5 moles por cada mol de ácido acético. Ecuación de velocidad de "
        "segundo orden con k = 17.4 cm3/mol min y densidad de 0.75 g/cm3. El reactor permanece inactivo "
        "durante 30 min (tiempo muerto). Calcule el tiempo para una conversión del 50% y el tamaño del reactor."
    ),
    "4. Gas reversible A ⇌ 2B en RTFP (1 kmol/h, 1219 K, Kp = 1 atm, X = 40%)": (
        "Un compuesto A puro (1 kmol/h) se alimenta a un RTFP donde reacciona reversible isotérmicamente "
        "A ⇌ 2B a 1219 K y 1 atm con k1 = 200 h-1 y Kp = 1 atm. Calcule el tamaño del reactor para una "
        "conversión del 40% y la conversión al equilibrio."
    ),
    "5. Cascada de N RTCA en serie vs RTFP (Polimerización, 95% en 6 h)": (
        "En una reacción de polimerización usando RTCA en serie se alcanza el 95% de conversión. "
        "Experimentos en reactores batch muestran que la reacción es de primer orden y alcanza el 95% "
        "en 6 horas. Determine el tiempo total de residencia empleando 3 reactores, 5 reactores, "
        "8 reactores, 100 reactores y 1000 reactores frente a un RTFP."
    ),
    "6. Arreglos a volumen fijo (5 L, Q = 500 cm³/min, k = 0.158 min⁻¹)": (
        "Se tiene una reacción de primer orden con k = 0.158 min-1 y un flujo de 500 cm3/min en un "
        "reactor de 5 L. Compara los arreglos de 1 RTCA, 2 RTCA en paralelo, 2 RTCA en serie, "
        "combinado RTCA + RTFP y 1 RTFP."
    ),
    "7. Ley de Arrhenius (T₁ = 300 K, k₁ = 0.015; T₂ = 320 K, k₂ = 0.065 → T₃ = 340 K)": (
        "Determinar la energía de activación (Arrhenius) y proyectar k a T3 = 340 K sabiendo que "
        "a T1 = 300 K la constante es k1 = 0.015 y a T2 = 320 K la constante es k2 = 0.065."
    ),
    "8. Tabla experimental t vs CA (determinar orden de reacción y k)": (
        "Determine el orden de reacción y la constante k para los siguientes datos experimentales "
        "de tiempo t (min) y concentración CA (mol/L):\n"
        "0 1.00\n5 0.78\n10 0.61\n15 0.47\n20 0.37\n30 0.22"
    ),
    "⚠️ Prueba de validación: Error de unidades ('1000 pesos' en lugar de litros)": (
        "Se tiene un reactor RTCA de 1000 pesos con un flujo de 500 cm3/min y constante "
        "k = 0.158 min-1 de primer orden para alcanzar 80% de conversión."
    ),
}

TIPOS_LAB = {
    "continuo": "Diseño de Reactor Continuo (RTCA / RTFP)",
    "batch": "Diseño de Reactor Batch (Intermitente / Lotes)",
    "reversible_gas": "Reacción Reversible en Fase Gas (A ⇌ 2B con Kp)",
    "serie_n": "Cascada de N Reactores RTCA en Serie vs RTFP",
    "arreglos_fijo": "Comparación de Arreglos a Volumen Fijo (1er Orden)",
    "arrhenius": "Ley de Arrhenius (Efecto de la Temperatura)",
    "cinetica_tabla": "Cinética Experimental (Tabla t vs CA)",
}


def _norm_num(s):
    return float(s.replace(",", ".").strip())


def _extraer_u_tiempo(s):
    s = s.lower()
    if any(w in s for w in ["hora", "hr", "hrs", "/h", "h-1", "h^-1", "h⁻¹"]) or re.search(r'\bh\b', s):
        return "h"
    if any(w in s for w in ["seg", "sec", "/s", "s-1", "s^-1", "s⁻¹"]) or re.search(r'\bs\b', s):
        return "s"
    return "min"


def _extraer_u_vol(s):
    s = s.lower()
    if any(w in s for w in ["cm3", "cm³", "ml", "cc"]):
        return "cm³ (mL)"
    if any(w in s for w in ["m3", "m³"]):
        return "m³"
    if "gal uk" in s or "galon uk" in s or "galón uk" in s or "imperial" in s:
        return "gal UK"
    if "gal" in s:
        return "gal US"
    return "L"



def validar_enunciado_lab(texto):
    """
    Valida el enunciado ingresado en Lab de Reactores para detectar:
    - Unidades ajenas a ingeniería de reactores (ej. pesos, dólares, metros, watts, tacos, etc.)
    - Valores físicamente imposibles (conversión > 100%, T < -273.15 °C, volúmenes/flujos/k negativos, etc.)
    - Falta de datos mínimos de reactores.
    Retorna (errores_graves, advertencias).
    """
    t_raw = texto.strip()
    tn = t_raw.lower().translate(str.maketrans("áéíóúü", "aeiouu"))
    errores = []
    advertencias = []
    vistos = set()

    def agregar_err(clave, msg):
        if clave not in vistos:
            vistos.add(clave)
            errores.append(msg)

    def agregar_adv(clave, msg):
        if clave not in vistos:
            vistos.add(clave)
            advertencias.append(msg)

    # 1. MONEDAS (ej. "1000 pesos", "$500", "200 dólares", "1000 pesos/min")
    for m in re.finditer(r'(?<!\w)(\$\s*\d+(?:[.,]\d+)?|\d+(?:[.,]\d+)?\s*(?:pesos?|mxn|dolares?|dolar|usd|euros?|eur|centavos?|bolivares?|soles?|quincenas?)(?:\s*/\s*[a-z]+)?)', tn):
        frag = m.group(1).strip()
        agregar_err(
            f"moneda_{frag}",
            f"Unidad monetaria inválida detectada (**\"{frag}\"**): el dinero no es una magnitud de volumen, flujo ni concentración. "
            f"¿Quisiste escribir **L**, **cm³ (mL)**, **m³**, **gal US/UK** o **mol/L**?"
        )

    # 2. LONGITUD / ÁREA / VELOCIDAD MECÁNICA (sin confundir cm3, m3, g/cm3)
    for m in re.finditer(r'(?<![\d.,])(\d+(?:[.,]\d+)?)\s*(metros?|kilometros?|km/h|km\b|millas?|pulgadas?|pies\b|yardas?|hectareas?|mph|m/s|centimetros?(?!\s*cubicos?)|mm\b(?!\s*hg)|cm\b(?!\s*(?:3|³|cub)))', tn):
        frag = f"{m.group(1)} {m.group(2)}".strip()
        agregar_err(
            f"long_{frag}",
            f"Unidad de longitud/velocidad lineal detectada (**\"{frag}\"**): no corresponde a volumen ni flujo volumétrico en reactores. "
            f"Usa unidades de volumen (**L, m³, cm³, gal US, gal UK**) o flujo (**L/min, L/s, m³/h**)."
        )

    # 3. ELECTRICIDAD / SONIDO / INFORMÁTICA / OTROS AJENOS
    for m in re.finditer(r'(?<![\d.,])(\d+(?:[.,]\d+)?)\s*(voltios?|volts?|amperes?|amperios?|ohms?|watts?|kilowatts?|kw\b|hertz|hz\b|decibeles?|db\b|megabytes?|mb\b|gigabytes?|gb\b|pixeles?|caballos\s+de\s+fuerza|hp\b)', tn):
        frag = f"{m.group(1)} {m.group(2)}".strip()
        agregar_err(
            f"ajena_{frag}",
            f"Unidad ajena a cinética/reactores detectada (**\"{frag}\"**). Verifica que los datos estén en unidades de volumen, tiempo, concentración, presión o temperatura."
        )

    # 4. DETECTOR GENÉRICO DE UNIDADES O TÉRMINOS NO RECONOCIDOS TRAS UN NÚMERO
    palabras_permitidas = {
        # Unidades válidas de volumen, tiempo, masa, moles, presión, temperatura, energía
        "l", "lt", "lts", "litro", "litros", "ml", "cc", "cm3", "m3", "gal", "galon", "galones",
        "us", "uk", "imperial", "imperiales",
        "s", "seg", "segs", "segundo", "segundos", "sec", "min", "mins", "minuto", "minutos",
        "h", "hr", "hrs", "hora", "horas", "dia", "dias", "ano", "anos",
        "mol", "moles", "kmol", "kmoles", "mmol", "g", "gr", "gramo", "gramos",
        "kg", "kilogramo", "kilogramos", "lb", "lbs", "libra", "libras", "ton", "tonelada", "toneladas",
        "atm", "bar", "pa", "kpa", "mpa", "psi", "mmhg", "torr",
        "k", "kelvin", "c", "celsius", "f", "fahrenheit", "grado", "grados",
        "j", "kj", "cal", "kcal", "m", "n",
        # Términos propios de ingeniería de reactores y matemáticas
        "reactores", "reactor", "rtca", "rtfp", "cstr", "pfr", "batch", "tanque", "tanques",
        "tubular", "tubulares", "orden", "ordenes", "etapa", "etapas", "lote", "lotes",
        "punto", "puntos", "dato", "datos", "intervalo", "intervalos", "vez", "veces",
        "reactivo", "reactivos", "producto", "productos", "compuesto", "compuestos",
        "inertes", "inerte", "ejemplo", "ejemplos", "caso", "casos", "inciso", "incisos",
        "a", "b", "c", "d", "x", "xa", "ca", "cb", "cc", "cd", "ea", "kp", "kc", "keq",
        # Palabras gramaticales comunes que pueden seguir a un número
        "de", "del", "al", "en", "y", "o", "u", "e", "con", "sin", "para", "por", "si", "se",
        "el", "la", "los", "las", "un", "una", "es", "son", "fue", "sea", "que", "como",
        "mas", "menos", "entre", "hasta", "sobre", "desde", "hacia", "donde", "cuando",
        "frente", "respecto", "contra", "igual", "aproximadamente", "puro", "pura",
        "constante", "temperatura", "presion", "volumen", "flujo", "conversion", "tiempo",
        "densidad", "velocidad", "concentracion", "porciento", "ciento",
        "do", "er", "ro", "to", "vo", "mo", "nov", "oct", "sep", "dic", "ene", "feb", "mar", "abr", "may", "jun", "jul", "ago",
    }
    for line in tn.splitlines():
        if re.match(r'^\s*\d+(?:[.,]\d+)?\s+\d+(?:[.,]\d+)?\s*$', line):
            continue
        for m in re.finditer(r'(?<![a-z0-9_.,])(\d+(?:[.,]\d+)?)\s+([a-zñ]{2,})(?![0-9³²])', line):
            num_s, pal = m.group(1), m.group(2)
            if pal in palabras_permitidas:
                continue
            if pal.startswith(("cm", "m3", "mol", "kmol", "gal", "min", "seg", "hor", "lit")):
                continue
            frag = f"{num_s} {pal}"
            if any(frag in e.lower() for e in errores):
                continue
            agregar_err(
                f"desc_{frag}",
                f"Unidad o término no reconocido en Ingeniería de Reactores: **\"{frag}\"**. "
                f"Revisa si escribiste una unidad equivocada; las unidades válidas son **L, cm³ (mL), m³, gal US/UK, s, min, h, mol, kmol, atm, K, °C, lb/h, kg/h**."
            )

    # 5. CONVERSIÓN FUERA DE RANGO (> 100% o <= 0%)
    for m in re.finditer(r'(?:conversion|descomposicion|alcanzar|obtener|lograr)\s*(?:de|del|de un|de una)?\s*(?:el|la)?\s*(-?\d+(?:[.,]\d+)?)\s*%', tn):
        val = _norm_num(m.group(1))
        if val > 100.0 or val <= 0.0:
            agregar_err(f"conv_pct_{val}", f"Conversión físicamente imposible (**{val}%**): la conversión debe ser mayor a **0%** y menor o igual a **100%**.")
    for m in re.finditer(r'(?<![\d.,])(-?\d+(?:[.,]\d+)?)\s*%\s*(?:de\s*)?(?:conversion|descomposicion)', tn):
        val = _norm_num(m.group(1))
        if val > 100.0 or val <= 0.0:
            agregar_err(f"conv_pct_{val}", f"Conversión físicamente imposible (**{val}%**): la conversión debe estar entre **0% y 100%**.")
    for m in re.finditer(r'\bx[a]?\s*=\s*(-?\d+(?:[.,]\d+)?)(?!\s*%)', tn):
        val = _norm_num(m.group(1))
        if val <= 0.0 or val > 1.0:
            agregar_err(f"conv_x_{val}", f"Valor de conversión inválido (**X = {val}**): en fracción decimal debe estar entre **0 y 1** (o agrega el signo `%` si es porcentaje).")

    # 6. INERTES >= 100% o yA0 fuera de (0, 1]
    for m in re.finditer(r'(?<![\d.,])(-?\d+(?:[.,]\d+)?)\s*%\s*(?:de\s*)?(?:gases\s*(?:de\s*)?)?inertes', tn):
        val = _norm_num(m.group(1))
        if val >= 100.0 or val < 0.0:
            agregar_err(f"inertes_{val}", f"Porcentaje de inertes inválido (**{val}%**): debe ser menor al **100%** y no negativo para que exista reactivo A.")
    for m in re.finditer(r'ya0\s*=\s*(-?\d+(?:[.,]\d+)?)', tn):
        val = _norm_num(m.group(1))
        if val <= 0.0 or val > 1.0:
            agregar_err(f"ya0_{val}", f"Fracción molar inicial inválida (**yA0 = {val}**): debe estar entre **0 y 1**.")

    # 7. TEMPERATURA POR DEBAJO DEL CERO ABSOLUTO
    for m in re.finditer(r'(?<![\d.,])(-\d+(?:[.,]\d+)?)\s*(?:°\s*c|grados\s*c|celsius)', tn):
        val = _norm_num(m.group(1))
        if val < -273.15:
            agregar_err(f"tc_{val}", f"Temperatura físicamente imposible (**{val} °C**): está por debajo del cero absoluto (**-273.15 °C**).")
    for m in re.finditer(r'(?<![\d.,])(-\d+(?:[.,]\d+)?|0(?:[.,]0+)?)\s*(?:k\b|kelvin)', tn):
        val = _norm_num(m.group(1))
        if val <= 0.0:
            agregar_err(f"tk_{val}", f"Temperatura en Kelvin inválida (**{val} K**): la temperatura absoluta debe ser mayor a **0 K**.")

    # 8. VALORES NEGATIVOS O NULOS IMPOSIBLES (volumen, flujo, presión, tiempo, k, CA0)
    for m in re.finditer(r'(?<![a-z0-9.,])(-\d+(?:[.,]\d+)?)\s*(l\b|lts|litros?|cm3|cm³|ml\b|m3|m³|gal(?:\s*us|\s*uk)?|min|s\b|seg|h\b|hr|horas?|atm|mol|kmol|lb|kg)', tn):
        frag = f"{m.group(1)} {m.group(2)}"
        agregar_err(f"neg_{frag}", f"Valor negativo físicamente imposible (**{frag}**): el volumen, tiempo, flujo, presión y masa deben ser positivos.")
    for m in re.finditer(r'\b(k1?|ca0|kp)\s*=\s*(-\d+(?:[.,]\d+)?|0(?:[.,]0+)?)(?![0-9.])', tn):
        agregar_err(f"param_nonpos_{m.group(1)}_{m.group(2)}", f"Parámetro inválido (**{m.group(1).upper()} = {m.group(2)}**): debe ser un número estrictamente positivo (> 0).")
    for m in re.finditer(r'(?<![\d.,])(0(?:[.,]0+)?)\s*atm', tn):
        agregar_err("p_zero", "Presión inválida (**0 atm**): la presión de operación debe ser mayor a **0 atm**.")

    # 9. TEXTO SIN DATOS MÍNIMOS DE REACTORES
    tiene_numeros = bool(re.search(r'\d', tn))
    palabras_dominio = [
        "reactor", "rtca", "rtfp", "cstr", "pfr", "batch", "intermitente", "tubular",
        "conversion", "cinetica", "orden", "arrhenius", "constante", "flujo", "volumen",
        "reaccion", "equilibrio", "polimerizacion", "concentracion", "ca", "kp", "keq",
        "tiempo", "residencia", "litro", "galon", "atm", "mol"
    ]
    tiene_contexto = any(w in tn for w in palabras_dominio)
    if not tiene_numeros and not tiene_contexto:
        agregar_err(
            "sin_contexto",
            "El texto ingresado no parece describir un problema de Ingeniería de Reactores ni contiene valores numéricos. "
            "Incluye datos como tipo de reactor (Batch, RTCA, RTFP), orden de reacción, constante k, flujo Q o conversión X."
        )
    elif not tiene_numeros:
        agregar_adv(
            "sin_numeros",
            "No se encontraron datos numéricos en tu enunciado. Puedes escribirlos arriba (ej. `k = 0.23 min-1`, `Q = 10 L/min`, `90%`) o ingresarlos manualmente en el Paso 2."
        )
    elif not tiene_contexto and not errores:
        agregar_adv(
            "poco_contexto",
            "Se detectaron números pero pocos términos de reactores. Revisa en el Paso 1 si el tipo de problema seleccionado es el correcto."
        )

    return errores, advertencias


def analizar_enunciado_lab(texto):
    """Analiza un problema escrito en español y extrae tipo de problema y parámetros numéricos."""
    t_raw = texto.strip()
    tn = t_raw.lower().translate(str.maketrans("áéíóúü", "aeiouu"))

    detectados = []
    datos = {
        "tipo": "continuo",
        "subtipo_reactor": "Ambos (RTCA y RTFP)",
        "fase": "Líquida (δ = 0)",
        "n": 1.0,
        "k": 0.1,
        "u_tk": "min",
        "u_vk": "L",
        "X": 0.80,
        "Q": 10.0,
        "u_vq": "L",
        "u_tq": "min",
        "CA0": 1.0,
        "FA0": None,
        "u_mol": "mol",
        "u_tf": "min",
        "T": 298.15,
        "P": 1.0,
        "yA0": 1.0,
        "delta": 0.0,
        # Batch
        "usar_prod": False,
        "prod_val": 100.0,
        "u_prod": "lb/h",
        "PM_prod": 116.16,
        "t_muerto": 0.0,
        "u_tm": "min",
        "PM_A": 60.05,
        "PM_B": 74.12,
        "rel_BA": 5.0,
        "rho": 0.75,
        "usar_densidad": False,
        # Reversible gas
        "Kp": 1.0,
        # Serie N
        "X_batch_ref": 0.95,
        "t_batch_ref": 6.0,
        "u_t_ref": "h",
        "lista_N": "1, 3, 5, 8, 100, 1000",
        "tiene_ref_batch": False,
        # Arreglos volumen fijo
        "V_fijo": 5.0,
        "u_vfijo": "L",
        # Arrhenius
        "T1": 300.0,
        "k1": 0.015,
        "T2": 320.0,
        "k2": 0.065,
        "T3": 340.0,
        "Ea_kJ": None,
        # Tabla
        "tabla_t": [0.0, 5.0, 10.0, 15.0, 20.0, 30.0],
        "tabla_CA": [1.00, 0.78, 0.61, 0.47, 0.37, 0.22],
    }

    # 1. Detectar pares tabulares (t, CA)
    pares = []
    for line in t_raw.splitlines():
        nums = re.findall(r'(?<![a-zA-Z0-9_])(\d+(?:[.,]\d+)?(?:e[+-]?\d+)?)', line, re.I)
        if len(nums) == 2:
            if not re.search(r'(k\d|t\d|atm|°c|kelvin|reactores|%|lb|mol/h|l/min|l/s)', line.lower()):
                pares.append((_norm_num(nums[0]), _norm_num(nums[1])))
    if len(pares) >= 3:
        datos["tabla_t"] = [p[0] for p in pares]
        datos["tabla_CA"] = [p[1] for p in pares]
        detectados.append(f"Tabla experimental con {len(pares)} puntos (t, CA)")

    # 2. Clasificación del tipo de problema
    es_arrhenius = any(w in tn for w in ["arrhenius", "energia de activacion", "ea =", "ea=", "factor preexponencial"]) or (
        len(re.findall(r'\bt[12]\b', tn)) >= 2 and len(re.findall(r'\bk[12]\b', tn)) >= 2
    )
    es_rev_gas = ("kp" in tn or "reversible" in tn) and any(w in tn for w in ["2b", "rtfp", "pfr", "tubular", "atm", "gas", "kmol"])
    es_serie_n = any(w in tn for w in ["en serie", "polimerizacion", "cascada"]) and (
        len(re.findall(r'\b(\d+)\s*reactores', tn)) >= 2 or "empleando" in tn or "tanques en serie" in tn
    )
    es_arreglos_fijo = (
        any(w in tn for w in ["arreglos", "en paralelo", "combinado"]) or
        (any(w in tn for w in ["rtca", "cstr", "tanque"]) and re.search(r'reactor\s+de\s+\d+(?:[.,]\d+)?\s*(?:l|lts|litros|m3|gal)', tn))
    )
    es_batch = any(w in tn for w in ["batch", "intermitente", "por lotes", "lote", "tiempo muerto", "inactivo durante"])
    es_tabla = len(pares) >= 3

    if es_tabla:
        datos["tipo"] = "cinetica_tabla"
    elif es_arrhenius:
        datos["tipo"] = "arrhenius"
    elif es_rev_gas:
        datos["tipo"] = "reversible_gas"
    elif es_serie_n:
        datos["tipo"] = "serie_n"
    elif es_arreglos_fijo:
        datos["tipo"] = "arreglos_fijo"
    elif es_batch:
        datos["tipo"] = "batch"
    else:
        datos["tipo"] = "continuo"

    # 3. Orden de reacción n
    if re.search(r'(segundo\s+orden|2do\s+orden|orden\s*2|n\s*=\s*2|ca\s*\^\s*2|ca2|ca²)', tn):
        datos["n"] = 2.0
        detectados.append("Orden n = 2")
    elif re.search(r'(orden\s+cero|orden\s*0|n\s*=\s*0)', tn):
        datos["n"] = 0.0
        detectados.append("Orden n = 0")
    elif re.search(r'(orden\s*1/2|orden\s*0[.,]5|n\s*=\s*0[.,]5|n\s*=\s*1/2)', tn):
        datos["n"] = 0.5
        detectados.append("Orden n = 0.5")
    elif re.search(r'(primer\s+orden|1er\s+orden|orden\s*1|n\s*=\s*1)', tn):
        datos["n"] = 1.0
        detectados.append("Orden n = 1")
    else:
        m_n = re.search(r'\bn\s*=\s*(\d+(?:[.,]\d+)?)', tn)
        if m_n:
            datos["n"] = _norm_num(m_n.group(1))
            detectados.append(f"Orden n = {datos['n']}")

    # 4. Conversiones X
    convs = []
    for m in re.finditer(r'(?:conversion|descomposicion|alcanzar|obtener|lograr|para)\s*(?:de|del|de un|de una)?\s*(?:el|la)?\s*(\d+(?:[.,]\d+)?)\s*%', tn):
        convs.append(_norm_num(m.group(1)) / 100.0)
    for m in re.finditer(r'(\d+(?:[.,]\d+)?)\s*%\s*(?:de\s*)?(?:conversion|descomposicion|reaccion)', tn):
        convs.append(_norm_num(m.group(1)) / 100.0)
    for m in re.finditer(r'\bx[a]?\s*=\s*(0[.,]\d+|\d+(?:[.,]\d+)?\s*%)', tn):
        val_s = m.group(1)
        if "%" in val_s:
            convs.append(_norm_num(val_s.replace("%", "")) / 100.0)
        else:
            v = _norm_num(val_s)
            convs.append(v / 100.0 if v > 1 else v)
    convs_u = []
    for c in convs:
        if 0 < c < 1 and all(abs(c - x) > 1e-4 for x in convs_u):
            convs_u.append(c)

    if convs_u:
        datos["X"] = convs_u[0]
        detectados.append(f"Conversión X = {datos['X']*100:.1f}%")
        if datos["tipo"] == "serie_n":
            m_bref = re.search(r'batch[^.]{0,90}?(\d+(?:[.,]\d+)?)\s*%', tn)
            if m_bref:
                datos["X_batch_ref"] = _norm_num(m_bref.group(1)) / 100.0
                datos["tiene_ref_batch"] = True
            elif len(convs_u) >= 2:
                datos["X_batch_ref"] = convs_u[1]
                datos["tiene_ref_batch"] = True
            else:
                datos["X_batch_ref"] = convs_u[0]

    # 5. Arrhenius específico vs k general
    if datos["tipo"] == "arrhenius":
        m_t1 = re.search(r't1\s*[=:]?\s*(\d+(?:[.,]\d+)?)\s*(k|°c|c)?', tn)
        m_t2 = re.search(r't2\s*[=:]?\s*(\d+(?:[.,]\d+)?)\s*(k|°c|c)?', tn)
        m_t3 = re.search(r't3\s*[=:]?\s*(\d+(?:[.,]\d+)?)\s*(k|°c|c)?', tn)
        m_k1 = re.search(r'k1\s*[=:]?\s*(\d+(?:[.,]\d+)?(?:e[+-]?\d+)?)', tn)
        m_k2 = re.search(r'k2\s*[=:]?\s*(\d+(?:[.,]\d+)?(?:e[+-]?\d+)?)', tn)
        m_ea = re.search(r'(?:ea|energia de activacion)\s*(?:de|=|:)?\s*(\d+(?:[.,]\d+)?)\s*(kj|j)?', tn)
        if m_t1:
            val = _norm_num(m_t1.group(1))
            datos["T1"] = val + 273.15 if (m_t1.group(2) and "c" in m_t1.group(2)) else val
            detectados.append(f"T₁ = {datos['T1']:.2f} K")
        if m_t2:
            val = _norm_num(m_t2.group(1))
            datos["T2"] = val + 273.15 if (m_t2.group(2) and "c" in m_t2.group(2)) else val
            detectados.append(f"T₂ = {datos['T2']:.2f} K")
        if m_t3:
            val = _norm_num(m_t3.group(1))
            datos["T3"] = val + 273.15 if (m_t3.group(2) and "c" in m_t3.group(2)) else val
            detectados.append(f"T₃ = {datos['T3']:.2f} K")
        else:
            m_proy = re.search(r'(?:proyectar|calcular|estimar)\s+(?:k\s+)?(?:a\s+)?(\d+(?:[.,]\d+)?)\s*(k\b|°\s*c)', tn)
            if m_proy:
                val = _norm_num(m_proy.group(1))
                datos["T3"] = val + 273.15 if "c" in m_proy.group(2) else val
                detectados.append(f"T₃ = {datos['T3']:.2f} K")
        if m_k1:
            datos["k1"] = _norm_num(m_k1.group(1))
            detectados.append(f"k₁ = {datos['k1']}")
        if m_k2:
            datos["k2"] = _norm_num(m_k2.group(1))
            detectados.append(f"k₂ = {datos['k2']}")
        if m_ea:
            ea_v = _norm_num(m_ea.group(1))
            datos["Ea_kJ"] = ea_v / 1000.0 if (m_ea.group(2) == "j" and ea_v > 500) else ea_v
            detectados.append(f"Ea = {datos['Ea_kJ']:.2f} kJ/mol")
    else:
        k_patterns = [
            r'\bk1?\s*(?:es\s+igual\s+a|es\s+de|=|:)\s*(\d+(?:[.,]\d+)?(?:e[+-]?\d+)?)\s*([a-z0-9³/·\^\-\*\s\(\)]*)',
            r'constante\s*(?:de\s+velocidad|cinetica)?\s*(?:k1?)?\s*(?:es\s+igual\s+a|es\s+de|de|=|:)\s*(\d+(?:[.,]\d+)?(?:e[+-]?\d+)?)\s*([a-z0-9³/·\^\-\*\s\(\)]*)',
            r'ra\s*=\s*(\d+(?:[.,]\d+)?(?:e[+-]?\d+)?)\s*\*?\s*ca',
        ]
        for pat in k_patterns:
            m_k = re.search(pat, tn)
            if m_k:
                k_val = _norm_num(m_k.group(1))
                u_tail = m_k.group(2)[:25] if m_k.lastindex >= 2 and m_k.group(2) else ""
                datos["k"] = k_val
                datos["k1"] = k_val
                if u_tail.strip():
                    datos["u_tk"] = _extraer_u_tiempo(u_tail)
                    if any(w in u_tail for w in ["cm3", "cm³", "ml", "m3", "m³", "gal"]):
                        datos["u_vk"] = _extraer_u_vol(u_tail)
                detectados.append(f"k = {k_val} ({datos['u_vk']}, {datos['u_tk']})")
                break

    # 6. Temperatura, Presión, Inertes y Expansión (Gas)
    if datos["tipo"] != "arrhenius":
        m_tc = re.search(r'(\d+(?:[.,]\d+)?)\s*(?:°\s*c|grados\s*c|celsius)', tn)
        m_tk = re.search(r'(\d+(?:[.,]\d+)?)\s*(?:k\b|kelvin)', tn)
        if m_tc:
            tc_val = _norm_num(m_tc.group(1))
            datos["T"] = tc_val + 273.15
            detectados.append(f"T = {tc_val} °C ({datos['T']:.2f} K)")
        elif m_tk:
            datos["T"] = _norm_num(m_tk.group(1))
            detectados.append(f"T = {datos['T']:.2f} K")

    m_p = re.search(r'(\d+(?:[.,]\d+)?)\s*atm', tn)
    if m_p:
        datos["P"] = _norm_num(m_p.group(1))
        detectados.append(f"P = {datos['P']} atm")

    if any(w in tn for w in ["gas", "gaseosa", "atm", "inertes", "acetaldehido", "etano", "c2h6", "ch3cho"]) or m_p:
        datos["fase"] = "Gaseosa (gas ideal con expansión δ)"
        if datos["tipo"] in ("continuo", "reversible_gas"):
            detectados.append("Fase gaseosa")

    m_inertes = re.search(r'(\d+(?:[.,]\d+)?)\s*%\s*(?:de\s*)?(?:gases\s*(?:de\s*)?)?inertes', tn)
    if m_inertes:
        y_in = _norm_num(m_inertes.group(1)) / 100.0
        datos["yA0"] = max(0.01, 1.0 - y_in)
        detectados.append(f"Inertes {y_in*100:.0f}% → yA0 = {datos['yA0']:.2f}")
    else:
        m_ya = re.search(r'ya0\s*=\s*(\d+(?:[.,]\d+)?)', tn)
        if m_ya:
            datos["yA0"] = _norm_num(m_ya.group(1))
            detectados.append(f"yA0 = {datos['yA0']}")

    m_del = re.search(r'(?:delta|δ|εa|eps)\s*=\s*(-?\d+(?:[.,]\d+)?)', tn)
    if m_del:
        datos["delta"] = _norm_num(m_del.group(1))
        detectados.append(f"δ = {datos['delta']}")
    elif re.search(r'2\s*a\s*(?:->|→|=>)\s*4\s*b', tn):
        datos["delta"] = 1.0
        detectados.append("Estequiometría 2A → 4B (δ = 1)")
    elif any(w in tn for w in ["ch3cho", "acetaldehido", "c2h6", "etano", "a -> b + c", "a → b + c", "a ⇌ 2b", "a <-> 2b", "a <=> 2b"]):
        datos["delta"] = 1.0
        detectados.append("Expansión δ = 1")

    # 7. Flujo Q, FA0 y CA0
    m_q = re.search(r'(\d+(?:[.,]\d+)?)\s*(l|lts|litros|cm3|cm³|ml|m3|m³|gal(?:\s*us|\s*uk)?)\s*(?:/|por)\s*(min|s|seg|h|hr|hora)', tn)
    if m_q:
        datos["Q"] = _norm_num(m_q.group(1))
        datos["u_vq"] = _extraer_u_vol(m_q.group(2))
        datos["u_tq"] = _extraer_u_tiempo(m_q.group(3))
        detectados.append(f"Flujo Q = {datos['Q']} {datos['u_vq']}/{datos['u_tq']}")

    m_fa = re.search(r'(\d+(?:[.,]\d+)?)\s*(kmol|mol)\s*(?:/|por)\s*(min|s|seg|h|hr|hora)', tn)
    if m_fa:
        datos["FA0"] = _norm_num(m_fa.group(1))
        datos["u_mol"] = m_fa.group(2)
        datos["u_tf"] = _extraer_u_tiempo(m_fa.group(3))
        if datos["u_mol"] == "kmol":
            datos["u_vk"] = "m³"
        detectados.append(f"Flujo molar FA0 = {datos['FA0']} {datos['u_mol']}/{datos['u_tf']}")

    m_ca0 = re.search(r'ca0\s*=\s*(\d+(?:[.,]\d+)?)', tn)
    if m_ca0:
        datos["CA0"] = _norm_num(m_ca0.group(1))
        detectados.append(f"CA0 = {datos['CA0']}")

    # 8. Específicos de Batch
    if datos["tipo"] == "batch":
        m_prod = re.search(r'(\d+(?:[.,]\d+)?)\s*(lb|kg|mol)\s*(?:/|por)\s*(?:h|hr|hora)', tn)
        if m_prod:
            datos["usar_prod"] = True
            datos["prod_val"] = _norm_num(m_prod.group(1))
            datos["u_prod"] = f"{m_prod.group(2)}/h"
            detectados.append(f"Producción = {datos['prod_val']} {datos['u_prod']}")
        m_tm = re.search(r'(?:tiempo\s+muerto|inactivo|limpiar|vaciado)[^0-9]{0,30}(\d+(?:[.,]\d+)?)\s*(min|s|seg|h|hr)', tn)
        if m_tm:
            datos["usar_prod"] = True
            datos["t_muerto"] = _norm_num(m_tm.group(1))
            datos["u_tm"] = _extraer_u_tiempo(m_tm.group(2))
            detectados.append(f"Tiempo muerto tM = {datos['t_muerto']} {datos['u_tm']}")
        m_rho = re.search(r'(?:densidad|rho|ρ)[^0-9]{0,25}(\d+(?:[.,]\d+)?)\s*g/cm', tn)
        if m_rho:
            datos["rho"] = _norm_num(m_rho.group(1))
            datos["usar_densidad"] = True
            detectados.append(f"Densidad ρ = {datos['rho']} g/cm³")
        m_rel = re.search(r'(\d+(?:[.,]\d+)?)\s*moles?\s*(?:de\s+\w+\s*)?por\s*cada\s*mol', tn)
        if m_rel:
            datos["rel_BA"] = _norm_num(m_rel.group(1))
            datos["usar_densidad"] = True
            detectados.append(f"Relación B/A = {datos['rel_BA']}")
        if "acetato de butilo" in tn:
            datos["PM_A"], datos["PM_B"], datos["PM_prod"] = 60.05, 74.12, 116.16
            if datos["u_vk"] == "L" and datos["k"] > 1:
                datos["u_vk"] = "cm³ (mL)"

    # 9. Reversible gas Kp
    if datos["tipo"] == "reversible_gas":
        m_kp = re.search(r'kp\s*=\s*(\d+(?:[.,]\d+)?)\s*atm?', tn)
        if m_kp:
            datos["Kp"] = _norm_num(m_kp.group(1))
            detectados.append(f"Kp = {datos['Kp']} atm")

    # 10. Serie N
    if datos["tipo"] == "serie_n":
        m_tref = re.search(r'en\s*(\d+(?:[.,]\d+)?)\s*(h|hr|hrs|horas|min|s|seg)', tn)
        if m_tref:
            datos["t_batch_ref"] = _norm_num(m_tref.group(1))
            datos["u_t_ref"] = _extraer_u_tiempo(m_tref.group(2))
            datos["tiene_ref_batch"] = True
            detectados.append(f"Prueba Batch: {datos['X_batch_ref']*100:.0f}% en {datos['t_batch_ref']} {datos['u_t_ref']}")
        ns_found = re.findall(r'\b(\d+)\s*reactores', tn)
        if ns_found:
            datos["lista_N"] = ", ".join(ns_found)
            detectados.append(f"N reactores = {datos['lista_N']}")

    # 11. Arreglos volumen fijo
    if datos["tipo"] == "arreglos_fijo":
        m_vf = re.search(r'(?:reactor|volumen)\s*(?:de|total)?\s*(\d+(?:[.,]\d+)?)\s*(l|lts|litros|m3|m³|cm3|cm³|gal(?:\s*us|\s*uk)?)', tn)
        if m_vf:
            datos["V_fijo"] = _norm_num(m_vf.group(1))
            datos["u_vfijo"] = _extraer_u_vol(m_vf.group(2))
            detectados.append(f"Volumen total V = {datos['V_fijo']} {datos['u_vfijo']}")

    # Subtipo de reactor continuo
    if datos["tipo"] == "continuo":
        has_rtca = any(w in tn for w in ["rtca", "cstr", "tanque agitado"])
        has_rtfp = any(w in tn for w in ["rtfp", "pfr", "tubular", "flujo piston"])
        if has_rtca and not has_rtfp:
            datos["subtipo_reactor"] = "RTCA (CSTR)"
        elif has_rtfp and not has_rtca:
            datos["subtipo_reactor"] = "RTFP (PFR)"
        else:
            datos["subtipo_reactor"] = "Ambos (RTCA y RTFP)"

    errores_val, adv_val = validar_enunciado_lab(texto)
    datos["detectados"] = detectados
    datos["errores"] = errores_val
    datos["advertencias"] = adv_val
    return datos




# ==============================================================================
# MÓDULO 0: INICIO, ASISTENTE Y CONVERSOR RÁPIDO
# ==============================================================================
if modulo == "inicio":
    mostrar_encabezado(
        "⚗️ Reactores Lab — Simulador Didáctico",
        "Tu compañero interactivo para Ingeniería de Reactores: resuelve paso a paso, cambia unidades en un clic y practica con ejemplos de clase."
    )

    col_cta1, col_cta2 = st.columns([2.2, 1])
    with col_cta1:
        st.info("✨ **¿Tienes el enunciado de tu problema listo?** Pégalo o descríbelo en **Lab de Reactores** para que la app identifique los datos y lo resuelva automáticamente paso a paso.")
    with col_cta2:
        st.button(
            "🔬 Abrir Lab de Reactores",
            type="primary",
            use_container_width=True,
            on_click=ir_a_modulo,
            args=(BLOQUE_LAB,)
        )

    tab_asist, tab_conv = st.tabs([
        "🧭 Asistente: ¿No sabes qué módulo usar?",
        "🔄 Conversor Rápido (Tiempo y Volumen)"
    ])

    with tab_asist:
        st.write("Responde estas preguntas sencillas y presiona el botón para ir directo a resolver tu problema:")

        col_q1, col_q2 = st.columns(2)
        with col_q1:
            objetivo = st.radio(
                "¿Qué te pide calcular el problema?",
                [
                    "Encontrar el orden de reacción (n) o la constante de velocidad (k) a partir de una tabla de datos",
                    "Ver cómo cambian las concentraciones en el tiempo para reacciones paralelas o en serie",
                    "Calcular cómo cambia k con la temperatura (Arrhenius) o con la presión de un gas",
                    "Calcular el volumen (V), tiempo de reacción (t) o conversión (X) de UN solo reactor",
                    "Comparar varios reactores conectados en serie, paralelo o combinados"
                ]
            )

        bloque_dest, key_sub, mod_dest = None, None, None

        with col_q2:
            if "tabla de datos" in objetivo:
                tipo_datos = st.radio(
                    "¿Qué características tienen tus datos?",
                    [
                        "Reacción irreversible (1 reactivo o A+B) — quiero probar órdenes por regresión/fórmulas",
                        "Reacción irreversible — quiero usar diferencias finitas (ΔCA/Δt) por intervalos",
                        "Reacción reversible (tiene flecha doble ⇌ y concentración de equilibrio CAeq o Keq)"
                    ]
                )
                bloque_dest, key_sub = BLOQUE_CINETICA, "mod_cinetica"
                if "regresión" in tipo_datos:
                    mod_dest = MODULOS_CINETICA[0]
                elif "diferencias" in tipo_datos:
                    mod_dest = MODULOS_CINETICA[1]
                else:
                    mod_dest = MODULOS_CINETICA[2]

            elif "paralelas" in objetivo:
                bloque_dest, key_sub, mod_dest = BLOQUE_CINETICA, "mod_cinetica", MODULOS_CINETICA[3]

            elif "temperatura" in objetivo:
                bloque_dest, key_sub, mod_dest = BLOQUE_CINETICA, "mod_cinetica", MODULOS_CINETICA[4]

            elif "UN solo reactor" in objetivo:
                operacion = st.radio(
                    "¿Cómo opera el reactor del enunciado?",
                    [
                        "Por lotes: se carga, reacciona un tiempo, se descarga y se limpia (Batch / Intermitente)",
                        "Continuo: entran reactivos y salen productos todo el tiempo (RTCA/CSTR o RTFP/PFR)"
                    ]
                )
                bloque_dest, key_sub = BLOQUE_REACTORES, "mod_reactores"
                if "Por lotes" in operacion:
                    mod_dest = MODULOS_REACTORES[0]
                else:
                    mod_dest = MODULOS_REACTORES[1]
            else:
                bloque_dest, key_sub, mod_dest = BLOQUE_ARREGLOS, "mod_arreglos", MODULOS_ARREGLOS[0]

            st.success(f"✨ Módulo recomendado: **{bloque_dest} → {mod_dest}**")
            st.button(
                f"🚀 Ir a resolver: {mod_dest}",
                type="primary",
                use_container_width=True,
                on_click=ir_a_modulo,
                args=(bloque_dest, key_sub, mod_dest)
            )

    with tab_conv:
        st.write("Convierte rápidamente entre segundos, minutos, horas, cm³, litros, m³, galones US y galones UK:")
        cv1, cv2 = st.columns(2)
        with cv1:
            st.markdown("#### ⏱️ Conversor de Tiempo")
            val_t_c = st.number_input("Cantidad de tiempo", value=1.0, min_value=0.0, format="%.4f", key="conv_t_val")
            u_t_orig = st.radio("Unidad de origen (tiempo):", UNIDADES_TIEMPO, index=2, horizontal=True, key="conv_t_u")
            df_ct = pd.DataFrame({
                "Unidad": [ETIQUETAS_TIEMPO[u] for u in UNIDADES_TIEMPO],
                "Equivalente": [conv_time(val_t_c, u_t_orig, u) for u in UNIDADES_TIEMPO]
            })
            st.dataframe(df_ct.style.format({"Equivalente": "{:,.4f}"}), use_container_width=True, hide_index=True)

        with cv2:
            st.markdown("#### 🧪 Conversor de Volumen")
            val_v_c = st.number_input("Cantidad de volumen", value=100.0, min_value=0.0, format="%.4f", key="conv_v_val")
            u_v_orig = st.radio("Unidad de origen (volumen):", UNIDADES_VOLUMEN, index=3, horizontal=True, key="conv_v_u")
            df_cv = pd.DataFrame({
                "Unidad": [ETIQUETAS_VOLUMEN[u] for u in UNIDADES_VOLUMEN],
                "Equivalente": [conv_vol(val_v_c, u_v_orig, u) for u in UNIDADES_VOLUMEN]
            })
            st.dataframe(df_cv.style.format({"Equivalente": "{:,.4f}"}), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("📚 Mapa completo de herramientas incluidas")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="module-card">
        <h4>🧪 Bloque 1: Cinética</h4>
        <ul>
            <li>Método integral (n = 0, 1/2, 1, 3/2, 2, 3 y vida media t₁/₂).</li>
            <li>Bimoleculares A + B → P con CA0 ≠ CB0.</li>
            <li>Método diferencial por intervalos (ΔCA/Δt).</li>
            <li>Reversibles A ⇌ B y A + B ⇌ C + D.</li>
            <li>Reacciones paralelas y en serie (t_max).</li>
            <li>Presión k = f(P) y Arrhenius k = f(T).</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="module-card indigo">
        <h4>🏭 Bloque 2: Reactores</h4>
        <ul>
            <li><b>Batch irreversible:</b> tiempo de reacción, tiempo muerto, meta de producción y masa de carga.</li>
            <li><b>Batch reversible</b> (A+B ⇌ C+D): Xeq y conversión a tiempo t.</li>
            <li><b>RTCA y RTFP:</b> fase líquida y gas con inertes (yA0) y expansión (δ).</li>
            <li><b>RTFP reversible en gas</b> (A ⇌ 2B con Kp).</li>
            <li>Gráficos de Levenspiel comparativos.</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="module-card coral">
        <h4>🔗 Bloque 3: Arreglos</h4>
        <ul>
            <li>Comparación a volumen fijo: 1 RTCA, 2 RTCA paralelo, 2 RTCA serie, RTCA + RTFP y 1 RTFP.</li>
            <li>Cascada de N RTCA en serie vs 1 RTFP.</li>
            <li>Selector rápido de unidades: <b>s, min, h</b> y <b>cm³, L, m³, gal US, gal UK</b>.</li>
            <li>Ejemplos de clase precargados en cada tema.</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)


# ==============================================================================
# MÓDULO ESPECIAL: 🔬 LAB DE REACTORES (DESCRIBE TU PROBLEMA Y RESUÉLVELO)
# ==============================================================================
elif modulo == "lab_reactores":
    mostrar_encabezado(
        "🔬 Lab de Reactores — Describe o Pega tu Problema",
        "Escribe el enunciado con tus palabras (o pégalo de tus apuntes), revisa los datos que el Lab detectó automáticamente y obtén la solución paso a paso con gráfica."
    )

    st.markdown("""
    <div class="tip-card">
    <b>💡 Cómo funciona el Lab de Reactores:</b><br>
    1️⃣ Escribe o pega el enunciado de tu problema (o prueba uno de los 8 ejemplos reales del curso).<br>
    2️⃣ Presiona <b>Analizar y Resolver Problema</b>: el Lab identifica el tipo de reactor/método y extrae los valores automáticamente.<br>
    3️⃣ Si algún dato quedó distinto o faltó en el texto, ajústalo en las casillas y el resultado se actualiza al instante en tus unidades elegidas.
    </div>
    """, unsafe_allow_html=True)

    # Selector de ejemplo rápido para principiantes
    ej_sel = st.selectbox("🎓 ¿Quieres probar rápido? Carga un problema de ejemplo:", list(EJEMPLOS_LAB.keys()))
    if "lab_texto" not in st.session_state:
        st.session_state["lab_texto"] = ""
    if "lab_ultimo_ej" not in st.session_state:
        st.session_state["lab_ultimo_ej"] = list(EJEMPLOS_LAB.keys())[0]
    if ej_sel != st.session_state["lab_ultimo_ej"]:
        st.session_state["lab_ultimo_ej"] = ej_sel
        if EJEMPLOS_LAB[ej_sel]:
            st.session_state["lab_texto"] = EJEMPLOS_LAB[ej_sel]
            st.session_state["lab_parsed"] = analizar_enunciado_lab(EJEMPLOS_LAB[ej_sel])
            st.session_state["lab_run_id"] = st.session_state.get("lab_run_id", 0) + 1

    texto_usuario = st.text_area(
        "📝 Describe o pega aquí el enunciado completo de tu problema:",
        key="lab_texto",
        height=140,
        placeholder=(
            "Ejemplo: La reacción A → B de primer orden con k = 0.23 min-1 se realiza en un RTFP "
            "con un flujo de 10 L/min. Calcula el volumen necesario para alcanzar 90% de conversión."
        )
    )

    col_btn1, col_btn2 = st.columns([2, 1])
    analizar_click = col_btn1.button("🔍 Analizar y Resolver Problema", type="primary", use_container_width=True)
    if col_btn2.button("🧹 Limpiar enunciado", use_container_width=True):
        st.session_state["lab_texto"] = ""
        st.session_state.pop("lab_parsed", None)
        st.rerun()

    if analizar_click:
        if not texto_usuario.strip():
            st.warning("Por favor escribe o pega un problema antes de presionar Analizar.")
        else:
            st.session_state["lab_parsed"] = analizar_enunciado_lab(texto_usuario)
            st.session_state["lab_run_id"] = st.session_state.get("lab_run_id", 0) + 1

    # Si ya se analizó un enunciado, mostramos diagnóstico + parámetros editables + solución
    if "lab_parsed" in st.session_state:
        d = st.session_state["lab_parsed"]
        rid = st.session_state.get("lab_run_id", 0)

        st.divider()
        st.subheader("🔎 Paso 1: Validación y diagnóstico automático del enunciado")

        errores_lab = d.get("errores", [])
        adv_lab = d.get("advertencias", [])

        if errores_lab:
            lista_err_md = "\n".join([f"- ❌ {e}" for e in errores_lab])
            st.error(
                f"🚨 **Se detectaron datos o unidades incorrectas en tu enunciado:**\n\n{lista_err_md}\n\n"
                f"👉 **Corrige el texto de arriba y vuelve a presionar _Analizar y Resolver Problema_** "
                f"(o activa la casilla de abajo si prefieres ingresar los datos manualmente)."
            )

        if adv_lab:
            lista_adv_md = "\n".join([f"- ⚠️ {a}" for a in adv_lab])
            st.warning(f"⚠️ **Observaciones sobre tu enunciado:**\n\n{lista_adv_md}")

        continuar_lab = True
        if errores_lab:
            continuar_lab = st.checkbox(
                "Ignorar advertencias del enunciado y ajustar parámetros manualmente",
                value=False,
                key=f"lab_ign_{rid}"
            )

        if continuar_lab:
            c_diag1, c_diag2 = st.columns([1.4, 1])
            with c_diag1:
                if d["detectados"]:
                    chips = " &nbsp;•&nbsp; ".join([f"**{item}**" for item in d["detectados"]])
                    st.success(f"✅ **Datos extraídos del texto:** {chips}")
                else:
                    st.info("ℹ️ No se detectaron suficientes números específicos en el texto; puedes completar o ajustar las casillas abajo.")
            with c_diag2:
                tipos_keys = list(TIPOS_LAB.keys())
                tipo_elegido = st.selectbox(
                    "Tipo de problema detectado (puedes cambiarlo si gustas):",
                    tipos_keys,
                    index=tipos_keys.index(d["tipo"]),
                    format_func=lambda k: TIPOS_LAB[k],
                    key=f"lab_tipo_{rid}"
                )

            st.subheader("🛠️ Paso 2: Verifica o ajusta los parámetros")
        else:
            tipo_elegido = None

        # ------------------------------------------------------------------
        # SOLVER 1: REACTOR CONTINUO (RTCA / RTFP)
        # ------------------------------------------------------------------
        if tipo_elegido == "continuo":
            col1, col2, col3 = st.columns(3)
            fase_l = col1.radio(
                "Fase de reacción:",
                ["Líquida (δ = 0)", "Gaseosa (gas ideal con expansión δ)"],
                index=0 if "Líquida" in d["fase"] else 1,
                key=f"lc_fase_{rid}"
            )
            n_l = col1.number_input("Orden de reacción (n)", value=float(d["n"]), step=0.5, key=f"lc_n_{rid}")
            X_l = col1.slider("Conversión deseada (X)", 0.01, 0.99, float(d["X"]), 0.01, key=f"lc_X_{rid}")

            k_l = col2.number_input("Constante cinética k", value=float(d["k"]), min_value=1e-9, format="%.6f", key=f"lc_k_{rid}")
            u_vk_l = col2.selectbox("Unidad de volumen de k", UNIDADES_VOLUMEN, index=UNIDADES_VOLUMEN.index(d["u_vk"]), key=f"lc_uvk_{rid}")
            u_tk_l = col2.selectbox("Unidad de tiempo de k", UNIDADES_TIEMPO, index=UNIDADES_TIEMPO.index(d["u_tk"]), key=f"lc_utk_{rid}")

            if "Líquida" in fase_l:
                Q_l = col3.number_input("Flujo volumétrico Q", value=float(d["Q"]), min_value=1e-9, format="%.4f", key=f"lc_Q_{rid}")
                u_vq_l = col3.selectbox("Volumen de Q", UNIDADES_VOLUMEN, index=UNIDADES_VOLUMEN.index(d["u_vq"]), key=f"lc_uvq_{rid}")
                u_tq_l = col3.selectbox("Tiempo de Q", UNIDADES_TIEMPO, index=UNIDADES_TIEMPO.index(d["u_tq"]), key=f"lc_utq_{rid}")
                CA0_l = col3.number_input(f"CA0 (mol/{u_vk_l})", value=float(d["CA0"]), min_value=1e-9, format="%.5f", key=f"lc_ca0_{rid}")
                eps_l = 0.0
            else:
                T_l = col3.number_input("Temperatura T (K)", value=float(d["T"]), min_value=1.0, key=f"lc_T_{rid}")
                P_l = col3.number_input("Presión P (atm)", value=float(d["P"]), min_value=0.001, key=f"lc_P_{rid}")
                yA0_l = col3.number_input("Fracción inicial yA0 (1 - inertes)", value=float(d["yA0"]), min_value=0.01, max_value=1.0, key=f"lc_yA0_{rid}")
                delta_l = col3.number_input("Cambio de moles δ", value=float(d["delta"]), step=0.5, key=f"lc_del_{rid}")
                eps_l = yA0_l * delta_l
                CA0_mol_L = (yA0_l * P_l) / (0.08206 * T_l)
                CA0_l = CA0_mol_L if u_vk_l == "m³" else CA0_mol_L * VOL_TO_L[u_vk_l]

                usa_fa0_def = d["FA0"] is not None
                g_c1, g_c2, g_c3 = st.columns(3)
                modo_fl = g_c1.radio(
                    "Dato de flujo disponible:",
                    ["Flujo volumétrico Q", "Flujo molar FA0"],
                    index=1 if usa_fa0_def else 0,
                    horizontal=True,
                    key=f"lc_mf_{rid}"
                )
                if modo_fl == "Flujo volumétrico Q":
                    Q_l = g_c2.number_input("Flujo volumétrico Q", value=float(d["Q"]), min_value=1e-9, format="%.4f", key=f"lc_Qg_{rid}")
                    u_vq_l = g_c3.selectbox("Volumen de Q", UNIDADES_VOLUMEN, index=UNIDADES_VOLUMEN.index(d["u_vq"]), key=f"lc_uvqg_{rid}")
                    u_tq_l = g_c3.selectbox("Tiempo de Q", UNIDADES_TIEMPO, index=UNIDADES_TIEMPO.index(d["u_tq"]), key=f"lc_utqg_{rid}")
                    FA0_directo = None
                else:
                    FA0_directo = g_c2.number_input("Flujo molar FA0", value=float(d["FA0"] or 1.0), min_value=1e-9, format="%.6f", key=f"lc_FA0_{rid}")
                    u_mol_l = g_c3.selectbox("Unidad molar FA0", ["mol", "kmol"], index=1 if d["u_mol"] == "kmol" else 0, key=f"lc_umol_{rid}")
                    u_tf_l = g_c3.selectbox("Unidad tiempo FA0", UNIDADES_TIEMPO, index=UNIDADES_TIEMPO.index(d["u_tf"]), key=f"lc_utf_{rid}")

            # Normalizar todo a la base de k (u_vk_l, u_tk_l)
            if "Líquida" in fase_l or FA0_directo is None:
                Q_base = conv_vol(Q_l, u_vq_l, u_vk_l) * (TIME_TO_S[u_tk_l] / TIME_TO_S[u_tq_l])
                FA0_base = Q_base * CA0_l
            else:
                # Si u_vk_l == m³, CA0_l está en kmol/m³; si no, en mol/u_vk_l
                es_kmol_base = (u_vk_l == "m³")
                fa0_conv_mol = FA0_directo
                if es_kmol_base and u_mol_l == "mol":
                    fa0_conv_mol = FA0_directo / 1000.0
                elif (not es_kmol_base) and u_mol_l == "kmol":
                    fa0_conv_mol = FA0_directo * 1000.0
                FA0_base = fa0_conv_mol * (TIME_TO_S[u_tk_l] / TIME_TO_S[u_tf_l])
                Q_base = FA0_base / CA0_l

            def rA_lab(x):
                ca = CA0_l * (1.0 - x) / (1.0 + eps_l * x)
                return k_l * (ca ** n_l)

            rA_sal = rA_lab(X_l)
            V_rtca_base = (FA0_base * X_l) / rA_sal
            V_rtfp_base, _ = quad(lambda x: FA0_base / rA_lab(x), 0.0, X_l)
            th_rtca_base = V_rtca_base / Q_base
            th_rtfp_base = V_rtfp_base / Q_base

            V_rtca_L = conv_vol(V_rtca_base, u_vk_l, "L")
            V_rtfp_L = conv_vol(V_rtfp_base, u_vk_l, "L")
            V_rtca_out = conv_vol(V_rtca_L, "L", u_vol_out)
            V_rtfp_out = conv_vol(V_rtfp_L, "L", u_vol_out)
            th_rtca_out = conv_time(th_rtca_base, u_tk_l, u_tiempo_out)
            th_rtfp_out = conv_time(th_rtfp_base, u_tk_l, u_tiempo_out)

            st.divider()
            st.subheader("✅ Paso 3: Solución del Lab de Reactores")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(f"Volumen RTCA ({u_vol_out})", f"{V_rtca_out:.3f} {u_vol_out}", f"US: {conv_vol(V_rtca_L,'L','gal US'):.2f} gal | UK: {conv_vol(V_rtca_L,'L','gal UK'):.2f} gal")
            m2.metric(f"Residencia θ RTCA ({u_tiempo_out})", f"{th_rtca_out:.3f} {u_tiempo_out}")
            m3.metric(f"Volumen RTFP ({u_vol_out})", f"{V_rtfp_out:.3f} {u_vol_out}", f"US: {conv_vol(V_rtfp_L,'L','gal US'):.2f} gal | UK: {conv_vol(V_rtfp_L,'L','gal UK'):.2f} gal")
            m4.metric(f"Residencia θ RTFP ({u_tiempo_out})", f"{th_rtfp_out:.3f} {u_tiempo_out}")

            with st.expander("📖 Ver desarrollo paso a paso", expanded=True):
                st.markdown(f"""
                1. **Concentración inicial y flujo molar (en base {u_vk_l}, {u_tk_l}):**
                   $C_{{A0}} = {CA0_l:.5f}$, &nbsp; $F_{{A0}} = {FA0_base:.5f}$, &nbsp; $\\varepsilon_A = {eps_l:.3f}$.
                2. **Ley de velocidad evaluada a la salida ($X = {X_l:.2f}$):**
                   $-r_A(X) = k\\left[C_{{A0}}\\frac{{1-X}}{{1+\\varepsilon_A X}}\\right]^{{{n_l}}} = {rA_sal:.6f}$.
                3. **Ecuaciones de diseño:**
                """)
                st.latex(
                    rf"V_{{\text{{RTCA}}}} = \frac{{F_{{A0}}\,X}}{{-r_A(X)}} = {V_rtca_out:.3f}\text{{ {u_vol_out}}}, \qquad "
                    rf"V_{{\text{{RTFP}}}} = F_{{A0}}\int_0^{{{X_l:.2f}}} \frac{{dX}}{{-r_A(X)}} = {V_rtfp_out:.3f}\text{{ {u_vol_out}}}"
                )

            with st.expander("🔄 Ver equivalencias en cm³, L, m³, gal US, gal UK y s, min, h"):
                ce1, ce2 = st.columns(2)
                ce1.dataframe(pd.DataFrame({
                    "Unidad de Volumen": [ETIQUETAS_VOLUMEN[u] for u in UNIDADES_VOLUMEN],
                    "RTCA (CSTR)": [conv_vol(V_rtca_L, "L", u) for u in UNIDADES_VOLUMEN],
                    "RTFP (PFR)": [conv_vol(V_rtfp_L, "L", u) for u in UNIDADES_VOLUMEN],
                }).style.format({"RTCA (CSTR)": "{:,.4f}", "RTFP (PFR)": "{:,.4f}"}), use_container_width=True, hide_index=True)
                ce2.dataframe(pd.DataFrame({
                    "Unidad de Tiempo": [ETIQUETAS_TIEMPO[u] for u in UNIDADES_TIEMPO],
                    "θ RTCA": [conv_time(th_rtca_base, u_tk_l, u) for u in UNIDADES_TIEMPO],
                    "θ RTFP": [conv_time(th_rtfp_base, u_tk_l, u) for u in UNIDADES_TIEMPO],
                }).style.format({"θ RTCA": "{:,.4f}", "θ RTFP": "{:,.4f}"}), use_container_width=True, hide_index=True)

            # Gráficas de Levenspiel
            fv = VOL_TO_L[u_vk_l] / VOL_TO_L[u_vol_out]
            xg = np.linspace(0, min(0.96, X_l + 0.06), 180)
            yg = [(FA0_base / rA_lab(xi)) * fv for xi in xg]
            xf = np.linspace(0, X_l, 140)
            yf = [(FA0_base / rA_lab(xi)) * fv for xi in xf]
            y_sal = (FA0_base / rA_sal) * fv

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.9))
            ax1.plot(xg, yg, color=PALETA["indigo"], linewidth=2.4)
            ax1.fill_between([0, X_l], [y_sal, y_sal], color=PALETA["coral"], alpha=0.35, label=f"V RTCA = {V_rtca_out:.2f} {u_vol_out}")
            ax1.set_title("Gráfico de Levenspiel — RTCA", color=PALETA["oscuro"], fontweight="bold")
            ax1.set_xlabel("Conversión X")
            ax1.set_ylabel(f"FA0 / (-rA) [{u_vol_out}]")
            estilizar_ax(ax1)
            ax1.legend()

            ax2.plot(xg, yg, color=PALETA["indigo"], linewidth=2.4)
            ax2.fill_between(xf, yf, color=PALETA["menta"], alpha=0.38, label=f"V RTFP = {V_rtfp_out:.2f} {u_vol_out}")
            ax2.set_title("Gráfico de Levenspiel — RTFP", color=PALETA["oscuro"], fontweight="bold")
            ax2.set_xlabel("Conversión X")
            ax2.set_ylabel(f"FA0 / (-rA) [{u_vol_out}]")
            estilizar_ax(ax2)
            ax2.legend()
            plt.tight_layout()
            st.pyplot(fig)

            st.button("🏭 Abrir módulo completo de RTCA y RTFP", on_click=ir_a_modulo, args=(BLOQUE_REACTORES, "mod_reactores", MODULOS_REACTORES[1]))

        # ------------------------------------------------------------------
        # SOLVER 2: REACTOR BATCH
        # ------------------------------------------------------------------
        elif tipo_elegido == "batch":
            c1, c2, c3 = st.columns(3)
            n_b = c1.number_input("Orden de reacción (n)", value=float(d["n"]), step=0.5, key=f"lb_n_{rid}")
            k_b = c1.number_input("Constante cinética k", value=float(d["k"]), min_value=1e-9, format="%.6f", key=f"lb_k_{rid}")
            X_b = c1.slider("Conversión deseada (X)", 0.01, 0.99, float(d["X"]), 0.01, key=f"lb_X_{rid}")

            u_vk_b = c2.selectbox("Unidad volumen de k y CA0", UNIDADES_VOLUMEN, index=UNIDADES_VOLUMEN.index(d["u_vk"]), key=f"lb_uv_{rid}")
            u_tk_b = c2.selectbox("Unidad tiempo de k", UNIDADES_TIEMPO, index=UNIDADES_TIEMPO.index(d["u_tk"]), key=f"lb_ut_{rid}")
            usar_dens = c2.checkbox("Calcular CA0 con mezcla molar y densidad", value=bool(d["usar_densidad"]), key=f"lb_ud_{rid}")

            if usar_dens:
                PM_A = c3.number_input("PM A (g/mol)", value=float(d["PM_A"]), key=f"lb_pma_{rid}")
                PM_B = c3.number_input("PM B (g/mol)", value=float(d["PM_B"]), key=f"lb_pmb_{rid}")
                rel_BA = c3.number_input("Relación molar B / A", value=float(d["rel_BA"]), min_value=0.0, key=f"lb_rba_{rid}")
                rho_b = c3.number_input("Densidad mezcla ρ (g/cm³)", value=float(d["rho"]), min_value=0.01, key=f"lb_rho_{rid}")
                vol_L_1molA = ((PM_A + rel_BA * PM_B) / rho_b) * 0.001
                CA0_b = 1.0 / conv_vol(vol_L_1molA, "L", u_vk_b)
            else:
                CA0_b = c3.number_input(f"CA0 (mol/{u_vk_b})", value=float(d["CA0"]), min_value=1e-7, format="%.6f", key=f"lb_ca0_{rid}")
                PM_A, PM_B, rel_BA = 60.05, 74.12, 0.0

            usar_prod = st.checkbox("Dimensionar volumen con meta de producción y tiempo muerto", value=bool(d["usar_prod"]), key=f"lb_up_{rid}")
            if usar_prod:
                p1, p2, p3, p4, p5 = st.columns(5)
                u_prod_l = p1.selectbox("Unidad prod.", ["lb/h", "kg/h", "mol/h"], index=["lb/h", "kg/h", "mol/h"].index(d["u_prod"]), key=f"lb_upr_{rid}")
                prod_v = p2.number_input(f"Meta ({u_prod_l})", value=float(d["prod_val"]), min_value=0.01, key=f"lb_pv_{rid}")
                PM_pr = p3.number_input("PM producto (g/mol)", value=float(d["PM_prod"]), min_value=1.0, key=f"lb_pmp_{rid}")
                t_m_v = p4.number_input("Tiempo muerto tM", value=float(d["t_muerto"]), min_value=0.0, key=f"lb_tm_{rid}")
                u_tm_l = p5.selectbox("Unidad tM", UNIDADES_TIEMPO, index=UNIDADES_TIEMPO.index(d["u_tm"]), key=f"lb_utm_{rid}")

            def inv_rb(x):
                return CA0_b / (k_b * ((CA0_b * (1.0 - x)) ** n_b))

            t_op_in, _ = quad(inv_rb, 0.0, X_b)
            t_op_s = conv_time(t_op_in, u_tk_b, "s")
            t_op_out = conv_time(t_op_s, "s", u_tiempo_out)

            st.divider()
            st.subheader("✅ Paso 3: Solución del Lab de Reactores")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Tiempo de reacción (t₀)", f"{t_op_out:.3f} {u_tiempo_out}", f"{t_op_in:.2f} {u_tk_b}")

            V_L = None
            t_ref_s = t_op_s
            if usar_prod:
                t_tot_s = t_op_s + conv_time(t_m_v, u_tm_l, "s")
                t_tot_h = t_tot_s / 3600.0
                t_tot_out = conv_time(t_tot_s, "s", u_tiempo_out)
                t_ref_s = t_tot_s

                if u_prod_l == "lb/h":
                    prod_mol_h = (prod_v * 453.592) / PM_pr
                elif u_prod_l == "kg/h":
                    prod_mol_h = (prod_v * 1000.0) / PM_pr
                else:
                    prod_mol_h = prod_v

                NA0_lote = (prod_mol_h * t_tot_h) / X_b
                V_L = conv_vol(NA0_lote / CA0_b, u_vk_b, "L")
                V_out = conv_vol(V_L, "L", u_vol_out)

                m2.metric("Tiempo total ciclo (tT)", f"{t_tot_out:.3f} {u_tiempo_out}", f"{t_tot_h:.3f} h/lote")
                m3.metric(f"Volumen Batch ({u_vol_out})", f"{V_out:.3f} {u_vol_out}", f"US: {conv_vol(V_L,'L','gal US'):.2f} | UK: {conv_vol(V_L,'L','gal UK'):.2f} gal")
                m4.metric("Moles A / lote", f"{NA0_lote:.2f} mol")

                if usar_dens:
                    mA_kg = (NA0_lote * PM_A) / 1000.0
                    mB_kg = (NA0_lote * rel_BA * PM_B) / 1000.0
                    st.info(f"**Carga por lote:** A = **{mA_kg:.2f} kg** | B = **{mB_kg:.2f} kg** | **Total = {mA_kg + mB_kg:.2f} kg**")

            with st.expander("📖 Ver desarrollo paso a paso", expanded=True):
                st.latex(
                    rf"t_0 = C_{{A0}}\int_0^{{{X_b:.2f}}} \frac{{dX}}{{k\,C_{{A0}}^{{{n_b}}}(1-X)^{{{n_b}}}}} = {t_op_out:.3f}\text{{ {u_tiempo_out}}}"
                )
                if usar_prod:
                    st.latex(rf"t_T = t_0 + t_M = {t_tot_out:.3f}\text{{ {u_tiempo_out}}}, \qquad V = \frac{{N_{{A0,\text{{lote}}}}}}{{C_{{A0}}}} = {V_out:.3f}\text{{ {u_vol_out}}}")

            mostrar_tabla_equivalencias(vol_L=V_L, tiempo_s=t_ref_s)

            xg = np.linspace(0, X_b, 100)
            tg = [conv_time(quad(inv_rb, 0.0, xi)[0], u_tk_b, u_tiempo_out) for xi in xg]
            fig, ax = plt.subplots(figsize=(7.8, 3.6))
            ax.plot(tg, xg * 100, color=PALETA["indigo"], linewidth=2.6)
            ax.fill_between(tg, xg * 100, color=PALETA["turquesa"], alpha=0.14)
            ax.scatter([t_op_out], [X_b * 100], color=PALETA["coral"], s=85, zorder=5, label=f"{t_op_out:.2f} {u_tiempo_out} → {X_b*100:.0f}%")
            ax.set_xlabel(f"Tiempo ({u_tiempo_out})")
            ax.set_ylabel("Conversión X (%)")
            ax.set_title("Perfil de Conversión — Reactor Batch", color=PALETA["oscuro"], fontweight="bold")
            estilizar_ax(ax)
            ax.legend()
            st.pyplot(fig)

            st.button("🥣 Abrir módulo completo de Reactor Batch", on_click=ir_a_modulo, args=(BLOQUE_REACTORES, "mod_reactores", MODULOS_REACTORES[0]))

        # ------------------------------------------------------------------
        # SOLVER 3: REVERSIBLE EN GAS A <=> 2B
        # ------------------------------------------------------------------
        elif tipo_elegido == "reversible_gas":
            c1, c2, c3 = st.columns(3)
            FA0_rg = c1.number_input("FA0 (kmol/h)", value=float(d["FA0"] or 1.0), min_value=1e-6, key=f"lrg_fa_{rid}")
            T_rg = c1.number_input("Temperatura T (K)", value=float(d["T"] if d["T"] > 350 else 1219.0), min_value=1.0, key=f"lrg_T_{rid}")
            P_rg = c2.number_input("Presión P (atm)", value=float(d["P"]), min_value=0.001, key=f"lrg_P_{rid}")
            k1_rg = c2.number_input("Constante directa k₁ (1/h)", value=float(d["k1"]), min_value=1e-6, key=f"lrg_k1_{rid}")
            Kp_rg = c3.number_input("Kp (atm)", value=float(d["Kp"]), min_value=1e-6, key=f"lrg_kp_{rid}")
            X_rg = c3.slider("Conversión deseada (X)", 0.01, 0.95, float(d["X"]), 0.01, key=f"lrg_X_{rid}")

            R_g = 0.08206
            CA0_rg = P_rg / (R_g * T_rg)
            Kc_rg = Kp_rg / (R_g * T_rg)
            k2_rg = k1_rg / Kc_rg

            def rA_rg_l(x):
                ca = CA0_rg * (1.0 - x) / (1.0 + x)
                cb = CA0_rg * (2.0 * x) / (1.0 + x)
                return k1_rg * ca - k2_rg * (cb ** 2)

            Xeq_rg = brentq(rA_rg_l, 0.0, 0.99999)

            st.divider()
            st.subheader("✅ Paso 3: Solución del Lab de Reactores")
            if X_rg >= Xeq_rg:
                st.error(
                    f"⛔ Limitación termodinámica: la conversión pedida ({X_rg*100:.1f}%) alcanza o supera "
                    f"la conversión máxima al equilibrio (**Xeq = {Xeq_rg*100:.2f}%**). Baja X por debajo de {Xeq_rg:.4f}."
                )
            else:
                V_pfr_m3, _ = quad(lambda x: FA0_rg / rA_rg_l(x), 0.0, X_rg)
                V_cstr_m3 = (FA0_rg * X_rg) / rA_rg_l(X_rg)
                V_pfr_L = conv_vol(V_pfr_m3, "m³", "L")
                V_cstr_L = conv_vol(V_cstr_m3, "m³", "L")

                m1, m2, m3 = st.columns(3)
                m1.metric("Conversión al equilibrio (Xeq)", f"{Xeq_rg*100:.2f}%", f"Kc = {Kc_rg:.5f} kmol/m³")
                m2.metric(f"Volumen RTFP ({u_vol_out})", f"{conv_vol(V_pfr_L, 'L', u_vol_out):.4f} {u_vol_out}", f"{V_pfr_m3:.4f} m³")
                m3.metric(f"Volumen RTCA ({u_vol_out})", f"{conv_vol(V_cstr_L, 'L', u_vol_out):.4f} {u_vol_out}", f"{V_cstr_m3:.4f} m³")

                with st.expander("📖 Ver desarrollo paso a paso", expanded=True):
                    st.latex(rf"C_{{A0}} = \frac{{P}}{{RT}} = {CA0_rg:.5f}\text{{ kmol/m}}^3, \qquad K_c = \frac{{K_p}}{{RT}} = {Kc_rg:.5f}, \qquad k_2 = \frac{{k_1}}{{K_c}} = {k2_rg:.2f}")
                    st.latex(rf"-r_A(X) = k_1 C_{{A0}}\frac{{1-X}}{{1+X}} - k_2 C_{{A0}}^2\left(\frac{{2X}}{{1+X}}\right)^2 = 0 \implies X_{{eq}} = {Xeq_rg*100:.2f}\%")

                mostrar_tabla_equivalencias(vol_L=V_pfr_L, titulo="🔄 Ver volumen del RTFP en todas las unidades")

            st.button("🏭 Abrir módulo completo de RTCA/RTFP", on_click=ir_a_modulo, args=(BLOQUE_REACTORES, "mod_reactores", MODULOS_REACTORES[1]))

        # ------------------------------------------------------------------
        # SOLVER 4: CASCADA DE N RTCA EN SERIE VS RTFP
        # ------------------------------------------------------------------
        elif tipo_elegido == "serie_n":
            c1, c2, c3 = st.columns(3)
            usar_ref = c1.checkbox("Calcular k desde prueba Batch", value=bool(d["tiene_ref_batch"]), key=f"lsn_ref_{rid}")
            if usar_ref:
                X_ref_l = c1.number_input("Conversión prueba Batch (0 a 1)", value=float(d["X_batch_ref"]), min_value=0.01, max_value=0.999, format="%.3f", key=f"lsn_xr_{rid}")
                t_ref_l = c2.number_input("Tiempo prueba Batch", value=float(d["t_batch_ref"]), min_value=0.01, key=f"lsn_tr_{rid}")
                u_t_sn = c2.selectbox("Unidad de tiempo", UNIDADES_TIEMPO, index=UNIDADES_TIEMPO.index(d["u_t_ref"]), key=f"lsn_ut_{rid}")
                k_sn = -np.log(1.0 - X_ref_l) / t_ref_l
            else:
                k_sn = c2.number_input("Constante k (1er orden)", value=float(d["k"]), min_value=1e-6, format="%.6f", key=f"lsn_k_{rid}")
                u_t_sn = c2.selectbox("Unidad de tiempo de k", UNIDADES_TIEMPO, index=UNIDADES_TIEMPO.index(d["u_tk"]), key=f"lsn_utk_{rid}")

            X_obj_sn = c3.slider("Conversión objetivo en serie (X)", 0.10, 0.99, float(d["X"]), 0.01, key=f"lsn_xo_{rid}")
            lista_N_l = c3.text_input("Valores de N (separados por coma)", value=d["lista_N"], key=f"lsn_ns_{rid}")

            try:
                Ns = sorted(list(set(int(x.strip()) for x in lista_N_l.split(",") if int(x.strip()) >= 1)))
            except ValueError:
                Ns = [3, 5, 8, 100, 1000]

            th_rtfp_in = -np.log(1.0 - X_obj_sn) / k_sn
            th_rtfp_out = conv_time(th_rtfp_in, u_t_sn, u_tiempo_out)

            filas = []
            for N in Ns:
                th_i = (1.0 / k_sn) * ((1.0 / (1.0 - X_obj_sn)) ** (1.0 / N) - 1.0)
                th_T = N * th_i
                filas.append({
                    "Configuración": f"{N} RTCA en serie",
                    "N": N,
                    f"θ por reactor ({u_tiempo_out})": conv_time(th_i, u_t_sn, u_tiempo_out),
                    f"θ total ({u_tiempo_out})": conv_time(th_T, u_t_sn, u_tiempo_out),
                    "vs RTFP": th_T / th_rtfp_in
                })
            filas.append({
                "Configuración": "1 RTFP (límite N → ∞)",
                "N": np.nan,
                f"θ por reactor ({u_tiempo_out})": th_rtfp_out,
                f"θ total ({u_tiempo_out})": th_rtfp_out,
                "vs RTFP": 1.0
            })
            df_sn = pd.DataFrame(filas)

            st.divider()
            st.subheader("✅ Paso 3: Solución del Lab de Reactores")
            st.info(f"Constante de 1er orden: **k = {k_sn:.6f} {u_t_sn}⁻¹** | Tiempo límite en 1 RTFP: **θ = {th_rtfp_out:.3f} {u_tiempo_out}**")
            st.dataframe(
                df_sn.style.format({f"θ por reactor ({u_tiempo_out})": "{:.4f}", f"θ total ({u_tiempo_out})": "{:.4f}", "vs RTFP": "{:.2f}×"}, na_rep="—"),
                use_container_width=True
            )

            df_pl = df_sn.dropna(subset=["N"])
            fig, ax = plt.subplots(figsize=(8, 3.7))
            ax.plot(df_pl["N"], df_pl[f"θ total ({u_tiempo_out})"], marker="o", markersize=8, linewidth=2.6, color=PALETA["indigo"], label="θ total (N RTCA)")
            ax.axhline(th_rtfp_out, color=PALETA["menta"], linestyle="--", linewidth=2.4, label=f"1 RTFP = {th_rtfp_out:.2f} {u_tiempo_out}")
            ax.set_xscale("log")
            ax.set_xlabel("Número de reactores N (escala log)")
            ax.set_ylabel(f"Tiempo total θT ({u_tiempo_out})")
            ax.set_title("Convergencia de N RTCA en Serie hacia 1 RTFP", color=PALETA["oscuro"], fontweight="bold")
            estilizar_ax(ax)
            ax.legend()
            st.pyplot(fig)

            st.button("🔗 Abrir módulo completo de Arreglos", on_click=ir_a_modulo, args=(BLOQUE_ARREGLOS, "mod_arreglos", MODULOS_ARREGLOS[0]))

        # ------------------------------------------------------------------
        # SOLVER 5: ARREGLOS A VOLUMEN FIJO
        # ------------------------------------------------------------------
        elif tipo_elegido == "arreglos_fijo":
            c1, c2, c3 = st.columns(3)
            k_af = c1.number_input("Constante k (1er orden)", value=float(d["k"]), min_value=1e-6, format="%.5f", key=f"laf_k_{rid}")
            u_tk_af = c1.selectbox("Unidad tiempo de k", UNIDADES_TIEMPO, index=UNIDADES_TIEMPO.index(d["u_tk"]), key=f"laf_utk_{rid}")
            Q_af = c2.number_input("Flujo volumétrico Q", value=float(d["Q"]), min_value=1e-6, key=f"laf_q_{rid}")
            u_vq_af = c2.selectbox("Volumen de Q", UNIDADES_VOLUMEN, index=UNIDADES_VOLUMEN.index(d["u_vq"]), key=f"laf_uvq_{rid}")
            u_tq_af = c2.selectbox("Tiempo de Q", UNIDADES_TIEMPO, index=UNIDADES_TIEMPO.index(d["u_tq"]), key=f"laf_utq_{rid}")
            V_af = c3.number_input("Volumen total disponible", value=float(d["V_fijo"]), min_value=1e-6, key=f"laf_v_{rid}")
            u_vv_af = c3.selectbox("Unidad de volumen", UNIDADES_VOLUMEN, index=UNIDADES_VOLUMEN.index(d["u_vfijo"]), key=f"laf_uvv_{rid}")

            k_s = k_af / TIME_TO_S[u_tk_af]
            Q_L_s = conv_vol(Q_af, u_vq_af, "L") / TIME_TO_S[u_tq_af]
            V_L = conv_vol(V_af, u_vv_af, "L")
            th_tot_s = V_L / Q_L_s
            th_half_s = th_tot_s / 2.0

            X_1c = 1.0 - 1.0 / (k_s * th_tot_s + 1.0)
            X1_s = 1.0 - 1.0 / (k_s * th_half_s + 1.0)
            X2_s = 1.0 - 1.0 / ((k_s * th_half_s + 1.0) ** 2)
            X_cb = 1.0 - (1.0 - X1_s) * np.exp(-k_s * th_half_s)
            X_1p = 1.0 - np.exp(-k_s * th_tot_s)

            df_af = pd.DataFrame({
                "Arreglo": ["1 RTCA", "2 RTCA en paralelo", "2 RTCA en serie", "RTCA + RTFP en serie", "1 RTFP"],
                "Conversión Final (%)": [X_1c*100, X_1c*100, X2_s*100, X_cb*100, X_1p*100]
            })

            st.divider()
            st.subheader("✅ Paso 3: Solución del Lab de Reactores")
            st.dataframe(df_af.style.format({"Conversión Final (%)": "{:.2f}%"}), use_container_width=True, hide_index=True)
            mostrar_tabla_equivalencias(vol_L=V_L, tiempo_s=th_tot_s)

            fig, ax = plt.subplots(figsize=(8, 3.6))
            colores = [PALETA["coral"], PALETA["naranja"], PALETA["azul"], PALETA["turquesa"], PALETA["menta"]]
            bars = ax.barh(df_af["Arreglo"], df_af["Conversión Final (%)"], color=colores)
            for bar, val in zip(bars, df_af["Conversión Final (%)"]):
                ax.text(val + 1.0, bar.get_y() + bar.get_height()/2, f"{val:.2f}%", va="center", fontweight="bold", color=PALETA["oscuro"])
            ax.set_xlim(0, 108)
            ax.set_xlabel("Conversión Final (%)")
            ax.set_title("Comparación de Arreglos de Reactores", color=PALETA["oscuro"], fontweight="bold")
            estilizar_ax(ax)
            st.pyplot(fig)

            st.button("🔗 Abrir módulo completo de Arreglos", on_click=ir_a_modulo, args=(BLOQUE_ARREGLOS, "mod_arreglos", MODULOS_ARREGLOS[0]))

        # ------------------------------------------------------------------
        # SOLVER 6: ARRHENIUS
        # ------------------------------------------------------------------
        elif tipo_elegido == "arrhenius":
            c1, c2, c3 = st.columns(3)
            T1_l = c1.number_input("T₁ (K)", value=float(d["T1"]), min_value=1.0, key=f"la_t1_{rid}")
            k1_l = c1.number_input("k₁", value=float(d["k1"]), min_value=1e-12, format="%.6f", key=f"la_k1_{rid}")
            T2_l = c2.number_input("T₂ (K)", value=float(d["T2"]), min_value=1.0, key=f"la_t2_{rid}")
            k2_l = c2.number_input("k₂", value=float(d["k2"]), min_value=1e-12, format="%.6f", key=f"la_k2_{rid}")
            T3_l = c3.number_input("T₃ para proyectar k₃ (K)", value=float(d["T3"]), min_value=1.0, key=f"la_t3_{rid}")

            R_J = 8.314
            st.divider()
            st.subheader("✅ Paso 3: Solución del Lab de Reactores")
            if np.isclose(T1_l, T2_l):
                st.error("T₁ y T₂ deben ser distintas.")
            else:
                Ea = (R_J * np.log(k2_l / k1_l)) / ((1.0 / T1_l) - (1.0 / T2_l))
                A_f = k1_l * np.exp(Ea / (R_J * T1_l))
                k3_l = A_f * np.exp(-Ea / (R_J * T3_l))

                m1, m2, m3 = st.columns(3)
                m1.metric("Energía de activación (Ea)", f"{Ea/1000:.2f} kJ/mol", f"{Ea:.1f} J/mol")
                m2.metric("Factor preexponencial (A)", f"{A_f:.3e}")
                m3.metric(f"k proyectada a {T3_l:.1f} K", f"{k3_l:.6f}")

                with st.expander("📖 Ver desarrollo paso a paso", expanded=True):
                    st.latex(rf"E_a = \frac{{R\ln(k_2/k_1)}}{{1/T_1 - 1/T_2}} = {Ea/1000:.2f}\text{{ kJ/mol}}, \qquad A = k_1 e^{{E_a/(RT_1)}} = {A_f:.3e}")
                    st.latex(rf"k(T_3 = {T3_l:.1f}\text{{ K}}) = A e^{{-E_a/(RT_3)}} = {k3_l:.6f}")

                Ts = np.linspace(min(T1_l, T2_l, T3_l) - 10, max(T1_l, T2_l, T3_l) + 10, 100)
                ks = A_f * np.exp(-Ea / (R_J * Ts))
                fig, ax = plt.subplots(figsize=(7.5, 3.6))
                ax.plot(Ts, ks, color=PALETA["indigo"], linewidth=2.5, label="Curva de Arrhenius k(T)")
                ax.scatter([T1_l, T2_l], [k1_l, k2_l], color=PALETA["menta"], s=75, zorder=5, label="Datos conocidos")
                ax.scatter([T3_l], [k3_l], color=PALETA["coral"], s=95, zorder=6, label=f"Proyección T₃={T3_l:.1f} K")
                ax.set_xlabel("Temperatura T (K)")
                ax.set_ylabel("Constante cinética k")
                ax.set_title("Efecto de la Temperatura — Ley de Arrhenius", color=PALETA["oscuro"], fontweight="bold")
                estilizar_ax(ax)
                ax.legend()
                st.pyplot(fig)

            st.button("🌡️ Abrir módulo completo de Arrhenius", on_click=ir_a_modulo, args=(BLOQUE_CINETICA, "mod_cinetica", MODULOS_CINETICA[4]))

        # ------------------------------------------------------------------
        # SOLVER 7: CINÉTICA EXPERIMENTAL (TABLA t vs CA)
        # ------------------------------------------------------------------
        elif tipo_elegido == "cinetica_tabla":
            ct1, ct2 = st.columns(2)
            u_t_lt = ct1.radio("⏱️ Unidad de tiempo de la tabla:", UNIDADES_TIEMPO, index=UNIDADES_TIEMPO.index(d["u_tk"]), horizontal=True, key=f"lt_ut_{rid}")
            u_v_lt = ct2.radio("🧪 Unidad de volumen de concentración:", UNIDADES_VOLUMEN, index=UNIDADES_VOLUMEN.index(d["u_vk"]), horizontal=True, key=f"lt_uv_{rid}")

            df_lab_in = st.data_editor(
                pd.DataFrame({"t": d["tabla_t"], "CA": d["tabla_CA"]}),
                num_rows="dynamic",
                use_container_width=True,
                key=f"lt_ed_{rid}"
            )
            dfc = df_lab_in.dropna().sort_values(by="t")
            t_arr = dfc["t"].to_numpy(dtype=float)
            CA_arr = dfc["CA"].to_numpy(dtype=float)

            st.divider()
            st.subheader("✅ Paso 3: Solución del Lab de Reactores")
            if len(t_arr) < 3 or np.any(CA_arr <= 0):
                st.error("Se necesitan al menos 3 puntos con CA > 0.")
            else:
                CA0_t = CA_arr[0]
                u_c_lt = f"mol/{u_v_lt}"
                mods = [
                    ("Orden 0", 0.0, CA0_t - CA_arr, f"{u_c_lt}/{u_t_lt}"),
                    ("Orden 1/2", 0.5, 2.0*(np.sqrt(CA0_t) - np.sqrt(CA_arr)), f"({u_c_lt})^(1/2)/{u_t_lt}"),
                    ("Orden 1", 1.0, np.log(CA0_t / CA_arr), f"1/{u_t_lt}"),
                    ("Orden 3/2", 1.5, 2.0*(1.0/np.sqrt(CA_arr) - 1.0/np.sqrt(CA0_t)), f"({u_c_lt})^(-1/2)/{u_t_lt}"),
                    ("Orden 2", 2.0, (1.0/CA_arr) - (1.0/CA0_t), f"({u_c_lt})⁻¹·{u_t_lt}⁻¹"),
                    ("Orden 3", 3.0, 0.5*((1.0/CA_arr**2) - (1.0/CA0_t**2)), f"({u_c_lt})⁻²·{u_t_lt}⁻¹"),
                ]
                rows_m = []
                plots_m = []
                for nom, nv, yv, un in mods:
                    rg = linregress(t_arr, yv)
                    k_e = rg.slope
                    r2_e = rg.rvalue**2
                    if k_e > 0:
                        th_raw = np.log(2.0)/k_e if nv == 1.0 else (2.0**(nv-1.0) - 1.0)/((nv-1.0)*k_e*(CA0_t**(nv-1.0)))
                        th_o = conv_time(th_raw, u_t_lt, u_tiempo_out)
                    else:
                        th_o = np.nan
                    rows_m.append({"Orden": nom, "k estimada": k_e, "Unidades": un, f"t₁/₂ ({u_tiempo_out})": th_o, "R²": r2_e})
                    plots_m.append((nom, yv, rg))
                df_rm = pd.DataFrame(rows_m)
                best = df_rm.loc[df_rm["R²"].idxmax()]

                st.success(f"🎉 **Mejor ajuste:** **{best['Orden']}** con **k = {best['k estimada']:.5f} {best['Unidades']}** (**R² = {best['R²']:.5f}**, **t₁/₂ = {best[f't₁/₂ ({u_tiempo_out})']:.2f} {u_tiempo_out}**)")
                st.dataframe(df_rm.style.format({"k estimada": "{:.6f}", f"t₁/₂ ({u_tiempo_out})": "{:.3f}", "R²": "{:.6f}"}), use_container_width=True, hide_index=True)

                fig, axes = plt.subplots(2, 3, figsize=(12.5, 6))
                for ax, (nom, yv, rg) in zip(axes.flatten(), plots_m):
                    is_b = (nom == best["Orden"])
                    ax.scatter(t_arr, yv, color=PALETA["indigo"], s=40, zorder=3)
                    ax.plot(t_arr, rg.intercept + rg.slope*t_arr, color=PALETA["menta"] if is_b else PALETA["coral"], linewidth=2.3, label=f"R²={rg.rvalue**2:.4f}")
                    ax.set_title(f"★ {nom}" if is_b else nom, fontweight="bold" if is_b else "normal")
                    ax.set_xlabel(f"t ({u_t_lt})")
                    estilizar_ax(ax)
                    ax.legend(fontsize=8)
                plt.tight_layout()
                st.pyplot(fig)

            st.button("🧪 Abrir módulo completo de Método Integral", on_click=ir_a_modulo, args=(BLOQUE_CINETICA, "mod_cinetica", MODULOS_CINETICA[0]))


# ==============================================================================
# MÓDULO 1: MÉTODO INTEGRAL (1 REACTIVO Y A + B)
# ==============================================================================
elif modulo == MODULOS_CINETICA[0]:
    mostrar_encabezado(
        "🧪 Método Integral — Determinación de Orden y Constante k",
        "Encuentra la ecuación cinética que mejor se ajusta a datos de concentración vs. tiempo en un reactor batch a volumen constante."
    )

    tab1, tab2 = st.tabs([
        "1 reactivo: A → Productos (n = 0, 1/2, 1, 3/2, 2, 3)",
        "2 reactivos: A + B → Productos (CA0 ≠ CB0)"
    ])

    # --- TAB 1: UN REACTIVO ---
    with tab1:
        st.markdown("""
        <div class="tip-card">
        <b>💡 Idea clave para principiantes:</b> Suponemos un orden <i>n</i>, integramos la velocidad de reacción y revisamos qué gráfica forma la línea más recta (<i>R²</i> más cercano a 1.0). También calculamos el tiempo de vida media <i>t₁/₂</i>.
        </div>
        """, unsafe_allow_html=True)

        preset_int1 = st.selectbox(
            "🎓 Cargar ejemplo:",
            [
                "Ejemplo guiado: Reacción de 1er orden",
                "Ejemplo guiado: Reacción de orden 1/2 (datos de clase 25 Sep)",
                "Ingresar mis propios datos"
            ]
        )

        if preset_int1 == "Ejemplo guiado: Reacción de 1er orden":
            df_def = pd.DataFrame({
                "t": [0.0, 5.0, 10.0, 15.0, 20.0, 30.0],
                "CA": [1.00, 0.78, 0.61, 0.47, 0.37, 0.22]
            })
            u_t_idx, u_v_idx = 1, 1
        elif "25 Sep" in preset_int1:
            df_def = pd.DataFrame({
                "t": [0.0, 30.0, 90.0, 150.0, 330.0],
                "CA": [46.75, 41.0, 30.75, 22.0, 2.75]
            })
            u_t_idx, u_v_idx = 1, 1
        else:
            df_def = pd.DataFrame({"t": [0.0, 10.0, 20.0, 30.0], "CA": [1.0, 0.6, 0.36, 0.22]})
            u_t_idx, u_v_idx = 1, 1

        col_u1, col_u2 = st.columns(2)
        u_t = col_u1.radio("⏱️ Unidad de tiempo de la tabla:", UNIDADES_TIEMPO, index=u_t_idx, horizontal=True, key=f"ut_{preset_int1}")
        u_v_in = col_u2.radio("🧪 Unidad de volumen de concentración (mol / vol):", UNIDADES_VOLUMEN, index=u_v_idx, horizontal=True, key=f"uv_{preset_int1}")
        u_c = f"mol/{u_v_in}"

        df_in = st.data_editor(
            df_def, num_rows="dynamic", use_container_width=True, key=f"ed_int1_{preset_int1}"
        )

        if st.button("Evaluar todos los órdenes (0, 1/2, 1, 3/2, 2, 3)", type="primary"):
            df_c = df_in.dropna().sort_values(by="t")
            t = df_c["t"].to_numpy(dtype=float)
            CA = df_c["CA"].to_numpy(dtype=float)

            if len(t) < 3 or np.any(CA <= 0):
                st.error("Ingresa al menos 3 filas con concentraciones positivas (CA > 0).")
            else:
                CA0 = CA[0]
                modelos = [
                    ("Orden 0", 0.0, CA0 - CA, "CA0 - CA = k·t", f"{u_c}/{u_t}"),
                    ("Orden 1/2", 0.5, 2.0 * (np.sqrt(CA0) - np.sqrt(CA)), "2(√CA0 - √CA) = k·t", f"({u_c})^(1/2)/{u_t}"),
                    ("Orden 1", 1.0, np.log(CA0 / CA), "ln(CA0/CA) = k·t", f"1/{u_t}"),
                    ("Orden 3/2", 1.5, 2.0 * (1.0 / np.sqrt(CA) - 1.0 / np.sqrt(CA0)), "2(1/√CA - 1/√CA0) = k·t", f"({u_c})^(-1/2)/{u_t}"),
                    ("Orden 2", 2.0, (1.0 / CA) - (1.0 / CA0), "1/CA - 1/CA0 = k·t", f"({u_c})⁻¹·{u_t}⁻¹"),
                    ("Orden 3", 3.0, 0.5 * ((1.0 / CA**2) - (1.0 / CA0**2)), "½(1/CA² - 1/CA0²) = k·t", f"({u_c})⁻²·{u_t}⁻¹"),
                ]

                filas = []
                resultados_plot = []
                for nombre, n_val, y_val, ecuacion, unid in modelos:
                    res = linregress(t, y_val)
                    k_est = res.slope
                    r2 = res.rvalue ** 2
                    if k_est > 0:
                        if n_val == 1.0:
                            t_half = np.log(2.0) / k_est
                        else:
                            t_half = ((2.0 ** (n_val - 1.0) - 1.0) / ((n_val - 1.0) * k_est * (CA0 ** (n_val - 1.0))))
                        t_half_out = conv_time(t_half, u_t, u_tiempo_out)
                    else:
                        t_half, t_half_out = np.nan, np.nan
                    filas.append({
                        "Orden": nombre,
                        "Linealización": ecuacion,
                        "k estimada": k_est,
                        "Unidades de k": unid,
                        f"t₁/₂ ({u_tiempo_out})": t_half_out,
                        "R²": r2,
                        "_t_half_s": conv_time(t_half, u_t, "s") if not np.isnan(t_half) else np.nan
                    })
                    resultados_plot.append((nombre, y_val, res))

                df_res = pd.DataFrame(filas)
                mejor_i = int(df_res["R²"].idxmax())
                mejor = df_res.iloc[mejor_i]

                st.success(
                    f"🎉 **Mejor ajuste:** {mejor['Orden']} con **k = {mejor['k estimada']:.5f} {mejor['Unidades de k']}** "
                    f"(**R² = {mejor['R²']:.5f}**, vida media **t₁/₂ = {mejor[f't₁/₂ ({u_tiempo_out})']:.3f} {u_tiempo_out}**)"
                )

                df_show = df_res.drop(columns=["_t_half_s"])
                st.dataframe(
                    df_show.style.format({"k estimada": "{:.6f}", f"t₁/₂ ({u_tiempo_out})": "{:.3f}", "R²": "{:.6f}"}),
                    use_container_width=True
                )

                if not np.isnan(mejor["_t_half_s"]):
                    mostrar_tabla_equivalencias(tiempo_s=mejor["_t_half_s"], titulo="⏱️ Ver tiempo de vida media (t₁/₂) en s, min y h")

                fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
                for ax, (nombre, y_val, res) in zip(axes.flatten(), resultados_plot):
                    es_mejor = nombre == mejor["Orden"]
                    color_l = PALETA["menta"] if es_mejor else PALETA["coral"]
                    ax.scatter(t, y_val, color=PALETA["indigo"], s=42, label="Datos", zorder=3)
                    ax.plot(t, res.intercept + res.slope * t, color=color_l, linewidth=2.4, label=f"R²={res.rvalue**2:.4f}")
                    ax.set_title(f"★ {nombre}" if es_mejor else nombre, fontweight="bold" if es_mejor else "normal", color=PALETA["oscuro"])
                    ax.set_xlabel(f"t ({u_t})")
                    estilizar_ax(ax)
                    ax.legend(fontsize=8)
                plt.tight_layout()
                st.pyplot(fig)

                with st.expander("📖 Ver fórmulas usadas en este método"):
                    st.latex(r"-\frac{dC_A}{dt} = k C_A^n \qquad X = \frac{C_{A0} - C_A}{C_{A0}}")
                    st.latex(r"n=0: \; C_{A0}-C_A = kt \quad|\quad n=1: \; \ln\left(\frac{C_{A0}}{C_A}\right)=kt \quad|\quad n=2: \; \frac{1}{C_A}-\frac{1}{C_{A0}}=kt")
                    st.latex(r"t_{1/2}\;(n=1) = \frac{\ln 2}{k} \qquad t_{1/2}\;(n\neq 1) = \frac{2^{n-1}-1}{(n-1)\,k\,C_{A0}^{n-1}}")

    # --- TAB 2: DOS REACTIVOS A + B -> PRODUCTOS ---
    with tab2:
        st.markdown("""
        <div class="tip-card">
        <b>💡 Cuándo usarlo:</b> Cuando tienes una reacción <b>A + B → Productos</b> de orden global 2 (<i>-rA = k·CA·CB</i>) y las concentraciones iniciales son distintas (<i>CA0 ≠ CB0</i>).
        </div>
        """, unsafe_allow_html=True)

        preset_ab = st.selectbox(
            "🎓 Cargar ejemplo de clase:",
            [
                "Ejemplo de clase 1: Tiosulfato de sodio + Yoduro de metilo (25°C)",
                "Ejemplo de clase 2: HI + Ciclo (kmol/m³ y seg)",
                "Ingresar mis propios datos"
            ]
        )

        if "Tiosulfato" in preset_ab:
            df_ab_def = pd.DataFrame({
                "t": [0.0, 4.75, 10.0, 20.0, 35.0, 55.0],
                "CA": [35.35, 30.50, 27.0, 23.2, 20.3, 18.6],
                "CB": [18.25, 13.40, 9.9, 6.1, 3.2, 1.5]
            })
            ut_idx, uv_idx = 1, 1
        elif "HI" in preset_ab:
            df_ab_def = pd.DataFrame({
                "t": [150.0, 480.0, 870.0, 1500.0, 2280.0],
                "CA": [0.099, 0.087, 0.076, 0.062, 0.050],
                "CB": [0.116, 0.104, 0.093, 0.079, 0.067]
            })
            ut_idx, uv_idx = 0, 2
        else:
            df_ab_def = pd.DataFrame({
                "t": [0.0, 10.0, 20.0, 40.0],
                "CA": [2.0, 1.6, 1.35, 1.15],
                "CB": [1.0, 0.6, 0.35, 0.15]
            })
            ut_idx, uv_idx = 1, 1

        c_u1, c_u2 = st.columns(2)
        u_t_ab = c_u1.radio("⏱️ Unidad de tiempo:", UNIDADES_TIEMPO, index=ut_idx, horizontal=True, key=f"utab_{preset_ab}")
        u_v_ab = c_u2.radio("🧪 Unidad de volumen de concentración:", UNIDADES_VOLUMEN, index=uv_idx, horizontal=True, key=f"uvab_{preset_ab}")
        u_c_ab = "kmol/m³" if u_v_ab == "m³" else f"mol/{u_v_ab}"

        df_ab_in = st.data_editor(df_ab_def, num_rows="dynamic", use_container_width=True, key=f"ed_ab_{preset_ab}")

        if st.button("Calcular constante k (A + B → P)", type="primary"):
            dfc = df_ab_in.dropna().sort_values(by="t").reset_index(drop=True)
            t = dfc["t"].to_numpy(dtype=float)
            CA = dfc["CA"].to_numpy(dtype=float)
            CB = dfc["CB"].to_numpy(dtype=float)

            t0, CA0, CB0 = t[0], CA[0], CB[0]
            if np.isclose(CA0, CB0):
                st.warning("Como CA0 = CB0, la reacción se comporta como un 2do orden simple (1/CA - 1/CA0 = kt). Usa la pestaña de 1 reactivo.")
            elif len(t) < 2 or np.any(CA <= 0) or np.any(CB <= 0):
                st.error("Verifica que existan al menos 2 puntos y concentraciones mayores a 0.")
            else:
                dt_arr = t[1:] - t0
                y_ln = np.log((CB0 * CA[1:]) / (CA0 * CB[1:]))
                k_pts = y_ln / ((CA0 - CB0) * dt_arr)

                y_all = np.concatenate([[0.0], y_ln / (CA0 - CB0)])
                res_ab = linregress(t - t0, y_all)

                k_prom = float(np.mean(k_pts))
                k_prom_out = k_prom * (TIME_TO_S[u_tiempo_out] / TIME_TO_S[u_t_ab])

                m1, m2, m3 = st.columns(3)
                m1.metric("k promedio (punto a punto)", f"{k_prom:.6f}", f"({u_c_ab})⁻¹·{u_t_ab}⁻¹")
                m2.metric(f"k convertida a {u_tiempo_out}⁻¹", f"{k_prom_out:.6f}", f"({u_c_ab})⁻¹·{u_tiempo_out}⁻¹")
                m3.metric("Ajuste lineal R²", f"{res_ab.rvalue**2:.6f}", f"k reg = {res_ab.slope:.6f}")

                tabla_ab = pd.DataFrame({
                    f"t ({u_t_ab})": t[1:],
                    f"Δt ({u_t_ab})": dt_arr,
                    "CA": CA[1:],
                    "CB": CB[1:],
                    "ln(CB0·CA / CA0·CB)": y_ln,
                    "k calculada": k_pts
                })
                st.dataframe(tabla_ab.style.format({"k calculada": "{:.6f}", "ln(CB0·CA / CA0·CB)": "{:.5f}"}), use_container_width=True)

                fig, ax = plt.subplots(figsize=(7.5, 3.8))
                ax.scatter(t - t0, y_all, color=PALETA["indigo"], s=50, label="Datos experimentales", zorder=3)
                ax.plot(t - t0, res_ab.intercept + res_ab.slope * (t - t0), color=PALETA["menta"], linewidth=2.5, label=f"Pendiente k = {res_ab.slope:.5f}")
                ax.set_xlabel(f"t - t0 ({u_t_ab})")
                ax.set_ylabel("1/(CA0 - CB0) · ln(CB0·CA / CA0·CB)")
                ax.set_title("Ajuste Integral: A + B → Productos", color=PALETA["oscuro"], fontweight="bold")
                estilizar_ax(ax)
                ax.legend()
                st.pyplot(fig)

                with st.expander("📖 Ver desarrollo matemático"):
                    st.latex(r"-\frac{dC_A}{dt} = k C_A C_B \quad \xrightarrow{\text{fracciones parciales}} \quad \frac{1}{C_{A0} - C_{B0}} \ln\left(\frac{C_{B0}\, C_A}{C_{A0}\, C_B}\right) = k(t - t_0)")
                    st.markdown(f"**Ecuación de velocidad obtenida:** $-r_A = {k_prom:.5f}\\, C_A C_B$")


# ==============================================================================
# MÓDULO 2: MÉTODO DIFERENCIAL (DIFERENCIAS FINITAS)
# ==============================================================================
elif modulo == MODULOS_CINETICA[1]:
    mostrar_encabezado(
        "📉 Método Diferencial (Diferencias Finitas por Intervalos)",
        "Aproxima la derivada -dCA/dt en cada intervalo y evalúa qué orden n mantiene a k constante."
    )

    st.markdown("""
    <div class="tip-card">
    <b>💡 Cómo funciona en clase:</b> En cada intervalo entre dos tiempos consecutivos calculamos la pendiente <code>-(CAᵢ - CAᵢ₋₁)/(tᵢ - tᵢ₋₁)</code> y la dividimos entre la concentración promedio elevada a la potencia <i>n</i>. El orden correcto es donde <b>k casi no cambia</b> (menor % de variación).
    </div>
    """, unsafe_allow_html=True)

    preset_dif = st.selectbox(
        "🎓 Cargar ejemplo:",
        [
            "Ejemplo de clase (25 y 28 Sep — n = 1/2)",
            "Ingresar mis propios datos"
        ]
    )

    if "25 y 28 Sep" in preset_dif:
        df_dif_def = pd.DataFrame({
            "t": [0.0, 30.0, 90.0, 150.0, 330.0],
            "CA": [46.75, 41.0, 30.75, 22.0, 2.75]
        })
    else:
        df_dif_def = pd.DataFrame({
            "t": [0.0, 10.0, 20.0, 40.0, 60.0],
            "CA": [10.0, 7.5, 5.6, 3.1, 1.7]
        })

    c_d1, c_d2 = st.columns(2)
    u_t_dif = c_d1.radio("⏱️ Unidad de tiempo de la tabla:", UNIDADES_TIEMPO, index=1, horizontal=True, key=f"utd_{preset_dif}")
    u_v_dif = c_d2.radio("🧪 Unidad de volumen de concentración:", UNIDADES_VOLUMEN, index=1, horizontal=True, key=f"uvd_{preset_dif}")

    df_dif_in = st.data_editor(df_dif_def, num_rows="dynamic", use_container_width=True, key=f"ed_dif_{preset_dif}")

    ordenes_sel = st.multiselect(
        "Órdenes (n) que deseas probar:",
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0],
        default=[0.0, 0.5, 1.0, 1.5, 2.0]
    )

    if st.button("Calcular tabla diferencial", type="primary"):
        dfc = df_dif_in.dropna().sort_values(by="t").reset_index(drop=True)
        t = dfc["t"].to_numpy(dtype=float)
        CA = dfc["CA"].to_numpy(dtype=float)

        if len(t) < 3 or not ordenes_sel:
            st.error("Ingresa al menos 3 puntos y selecciona al menos un orden.")
        else:
            dt = np.diff(t)
            dCA = np.diff(CA)
            rate = -dCA / dt
            CA_prom = 0.5 * (CA[:-1] + CA[1:])
            intervalos = [f"[{t[i]:.1f} → {t[i+1]:.1f}] {u_t_dif}" for i in range(len(dt))]

            tabla_int = pd.DataFrame({
                "Intervalo": intervalos,
                f"-ΔCA/Δt (mol/{u_v_dif}·{u_t_dif})": rate,
                f"CA prom (mol/{u_v_dif})": CA_prom
            })

            resumen_rows = []
            for n_val in ordenes_sel:
                ks = rate / (CA_prom ** n_val)
                tabla_int[f"k (n={n_val})"] = ks
                prom = float(np.mean(ks))
                std = float(np.std(ks))
                cv = (std / abs(prom)) * 100.0 if prom != 0 else np.inf
                resumen_rows.append({
                    "Orden n": n_val,
                    f"k prom (en {u_t_dif})": prom,
                    f"k prom (en {u_tiempo_out})": prom * (TIME_TO_S[u_tiempo_out] / TIME_TO_S[u_t_dif]),
                    "Desv. Estándar": std,
                    "Variación (CV %)": cv
                })

            df_res_dif = pd.DataFrame(resumen_rows).sort_values(by="Variación (CV %)")
            mejor = df_res_dif.iloc[0]

            st.success(
                f"🎉 **Orden más constante:** **n = {mejor['Orden n']}** con **k promedio = {mejor[f'k prom (en {u_t_dif})']:.5f}** "
                f"(solo **{mejor['Variación (CV %)']:.2f}%** de dispersión entre intervalos)."
            )

            c_t1, c_t2 = st.columns([1.3, 1])
            with c_t1:
                st.markdown("#### 📋 Cálculo paso a paso por intervalo")
                st.dataframe(tabla_int, use_container_width=True)
            with c_t2:
                st.markdown("#### 🏆 Comparación de constancia de k")
                st.dataframe(
                    df_res_dif.style.format({
                        f"k prom (en {u_t_dif})": "{:.5f}",
                        f"k prom (en {u_tiempo_out})": "{:.5f}",
                        "Desv. Estándar": "{:.5f}",
                        "Variación (CV %)": "{:.2f}%"
                    }),
                    use_container_width=True
                )

            with st.expander("📖 Ver fórmula del método diferencial"):
                st.latex(r"k = \frac{-\dfrac{\Delta C_A}{\Delta t}}{\left(\overline{C}_A\right)^n} = \frac{-\dfrac{C_{A,i} - C_{A,i-1}}{t_i - t_{i-1}}}{\left(\dfrac{C_{A,i} + C_{A,i-1}}{2}\right)^n}")


# ==============================================================================
# MÓDULO 3: CINÉTICA DE REACCIONES REVERSIBLES
# ==============================================================================
elif modulo == MODULOS_CINETICA[2]:
    mostrar_encabezado(
        "🔄 Cinética de Reacciones Reversibles (Determinación de k₁, k₂ y Keq)",
        "Obtén las constantes directa e inversa a partir de datos experimentales usando Método Integral y Método Diferencial."
    )

    tab_r1, tab_r2 = st.tabs([
        "Reversible 1er orden: A ⇌ B",
        "Reversible 2do orden: A + B ⇌ C + D"
    ])

    # --- REVERSIBLE 1ER ORDEN ---
    with tab_r1:
        preset_r1 = st.selectbox(
            "🎓 Cargar ejemplo:",
            [
                "Ejemplo de clase (11 y 30 Sep: CA0=189, CAeq=31.3)",
                "Ingresar mis propios datos"
            ]
        )

        if "11 y 30 Sep" in preset_r1:
            df_r1_def = pd.DataFrame({
                "t": [0.0, 10.8, 18.0, 25.2, 86.4, 259.2],
                "CA": [189.0, 169.0, 156.0, 146.0, 84.5, 37.7]
            })
            caeq_def, cb0_def, ut_r1_idx = 31.3, 0.0, 0
        else:
            df_r1_def = pd.DataFrame({
                "t": [0.0, 10.0, 20.0, 40.0, 80.0],
                "CA": [1.0, 0.78, 0.62, 0.43, 0.28]
            })
            caeq_def, cb0_def, ut_r1_idx = 0.20, 0.0, 0

        c1, c2, c3 = st.columns(3)
        u_t_r1 = c1.radio("⏱️ Unidad de tiempo de la tabla:", UNIDADES_TIEMPO, index=ut_r1_idx, horizontal=True, key=f"utr1_{preset_r1}")
        CAeq = c2.number_input("Concentración al equilibrio CAeq (a t → ∞)", value=caeq_def, min_value=1e-6, format="%.4f", key=f"caeq_{preset_r1}")
        CB0 = c3.number_input("Concentración inicial de producto CB0", value=cb0_def, min_value=0.0, format="%.4f", key=f"cb0_{preset_r1}")

        df_r1_in = st.data_editor(df_r1_def, num_rows="dynamic", use_container_width=True, key=f"ed_r1_{preset_r1}")

        if st.button("Resolver A ⇌ B (Integral y Diferencial)", type="primary"):
            dfc = df_r1_in.dropna().sort_values(by="t").reset_index(drop=True)
            t = dfc["t"].to_numpy(dtype=float)
            CA = dfc["CA"].to_numpy(dtype=float)
            CA0 = CA[0]

            if np.any(CA <= CAeq):
                st.error("Todas las concentraciones experimentales (antes de t = ∞) deben ser mayores a CAeq.")
            else:
                Keq = (CB0 + CA0 - CAeq) / CAeq

                k_star_pts = np.log((CA0 - CAeq) / (CA[1:] - CAeq)) / t[1:]
                k_star_prom = float(np.mean(k_star_pts))
                k1_int = k_star_prom / (1.0 + 1.0 / Keq)
                k2_int = k1_int / Keq

                CB = CB0 + CA0 - CA
                r_int = -np.diff(CA) / np.diff(t)
                CA_m = 0.5 * (CA[:-1] + CA[1:])
                CB_m = 0.5 * (CB[:-1] + CB[1:])
                k1_dif_pts = r_int / (CA_m - CB_m / Keq)
                k1_dif = float(np.mean(k1_dif_pts))
                k2_dif = k1_dif / Keq

                factor_t = TIME_TO_S[u_tiempo_out] / TIME_TO_S[u_t_r1]
                m1, m2, m3 = st.columns(3)
                m1.metric("Constante de equilibrio Keq", f"{Keq:.4f}")
                m2.metric(f"Integral (en 1/{u_tiempo_out})", f"k₁ = {k1_int*factor_t:.5f}", f"k₂ = {k2_int*factor_t:.5f} | base 1/{u_t_r1}: {k1_int:.5f}")
                m3.metric(f"Diferencial (en 1/{u_tiempo_out})", f"k₁ = {k1_dif*factor_t:.5f}", f"k₂ = {k2_dif*factor_t:.5f} | base 1/{u_t_r1}: {k1_dif:.5f}")

                c_t1, c_t2 = st.columns(2)
                with c_t1:
                    st.markdown(f"#### 📘 Tabla Método Integral (1/{u_t_r1})")
                    st.dataframe(pd.DataFrame({
                        f"t ({u_t_r1})": t[1:],
                        "CA": CA[1:],
                        "k*": k_star_pts,
                        "k₁": k_star_pts / (1.0 + 1.0 / Keq)
                    }), use_container_width=True)
                with c_t2:
                    st.markdown(f"#### 📗 Tabla Método Diferencial (1/{u_t_r1})")
                    st.dataframe(pd.DataFrame({
                        "Intervalo": [f"{t[i]:.1f}→{t[i+1]:.1f}" for i in range(len(r_int))],
                        "-ΔCA/Δt": r_int,
                        "CA prom": CA_m,
                        "CB prom": CB_m,
                        "k₁": k1_dif_pts
                    }), use_container_width=True)

                with st.expander("📖 Ver fórmulas de clase para A ⇌ B"):
                    st.latex(r"K_{eq} = \frac{k_1}{k_2} = \frac{C_{B0} + C_{A0} - C_{Aeq}}{C_{Aeq}}")
                    st.latex(r"\text{Integral: } \ln\left(\frac{C_{A0} - C_{Aeq}}{C_A - C_{Aeq}}\right) = k^* t, \quad k^* = k_1\left(1 + \frac{1}{K_{eq}}\right)")
                    st.latex(r"\text{Diferencial: } k_1 = \frac{-\Delta C_A / \Delta t}{\overline{C}_A - \overline{C}_B / K_{eq}}")

    # --- REVERSIBLE 2DO ORDEN ---
    with tab_r2:
        st.markdown("""
        <div class="tip-card">
        <b>💡 Cuándo usarlo:</b> Para reacciones bimoleculares reversibles <b>A + B ⇌ C + D</b> con velocidad <i>-rA = k₁·CA·CB - k₂·CC·CD</i>. Resuelve tanto la integral cuadrática (con α, β, γ) como el método diferencial.
        </div>
        """, unsafe_allow_html=True)

        preset_r2 = st.selectbox(
            "🎓 Cargar ejemplo:",
            [
                "Ejemplo de clase (21 y 30 Sep: t vs Conversión X)",
                "Ingresar mis propios datos"
            ]
        )

        if "21 y 30 Sep" in preset_r2:
            ca0_r2_d, cb0_r2_d, keq_r2_d = 1.0, 1.0, 1.43
            df_r2_def = pd.DataFrame({
                "t": [0.0, 612.0, 1590.0, 2160.0, 4680.0],
                "X (conversión 0 a 1)": [0.0, 0.175, 0.393, 0.402, 0.523]
            })
        else:
            ca0_r2_d, cb0_r2_d, keq_r2_d = 2.0, 2.0, 4.0
            df_r2_def = pd.DataFrame({
                "t": [0.0, 100.0, 250.0, 500.0],
                "X (conversión 0 a 1)": [0.0, 0.25, 0.45, 0.58]
            })

        u_t_r2 = st.radio("⏱️ Unidad de tiempo de la tabla:", UNIDADES_TIEMPO, index=0, horizontal=True, key=f"utr2_{preset_r2}")
        c1, c2, c3 = st.columns(3)
        CA0_r2 = c1.number_input("CA0 (mol/L)", value=ca0_r2_d, min_value=1e-6, key=f"ca0r2_{preset_r2}")
        CB0_r2 = c2.number_input("CB0 (mol/L)", value=cb0_r2_d, min_value=1e-6, key=f"cb0r2_{preset_r2}")
        Keq_r2 = c3.number_input("Constante de equilibrio Keq = k₁/k₂", value=keq_r2_d, min_value=1e-6, format="%.4f", key=f"keqr2_{preset_r2}")

        df_r2_in = st.data_editor(df_r2_def, num_rows="dynamic", use_container_width=True, key=f"ed_r2_{preset_r2}")

        if st.button("Resolver A + B ⇌ C + D", type="primary"):
            dfc = df_r2_in.dropna().sort_values(by="t").reset_index(drop=True)
            t = dfc["t"].to_numpy(dtype=float)
            X = dfc["X (conversión 0 a 1)"].to_numpy(dtype=float)
            CC = CA0_r2 * X
            CA = CA0_r2 - CC

            alpha = CA0_r2 * CB0_r2
            beta = -(CA0_r2 + CB0_r2)
            gamma = 1.0 - (1.0 / Keq_r2)
            disc = beta ** 2 - 4.0 * alpha * gamma

            if disc <= 0:
                st.error("El discriminante β² - 4αγ no es positivo con estos parámetros.")
            else:
                q_sqrt = np.sqrt(disc)

                def F_int(cc_val):
                    if np.isclose(gamma, 0.0):
                        return (1.0 / beta) * np.log((alpha + beta * cc_val) / alpha)
                    num = (2.0 * gamma * cc_val + beta - q_sqrt) * (beta + q_sqrt)
                    den = (2.0 * gamma * cc_val + beta + q_sqrt) * (beta - q_sqrt)
                    return (1.0 / q_sqrt) * np.log(abs(num / den))

                mask = t > 0
                t_pos = t[mask]
                CC_pos = CC[mask]
                k1_int_pts = np.array([F_int(c) / ti for c, ti in zip(CC_pos, t_pos)])
                k1_int_prom = float(np.mean(k1_int_pts))
                k2_int_prom = k1_int_prom / Keq_r2

                r_dif = -np.diff(CA) / np.diff(t)
                CC_m = 0.5 * (CC[:-1] + CC[1:])
                denom_dif = (CA0_r2 - CC_m) * (CB0_r2 - CC_m) - (CC_m ** 2) / Keq_r2
                valid_d = denom_dif > 0
                k1_dif_pts = r_dif[valid_d] / denom_dif[valid_d]
                k1_dif_prom = float(np.mean(k1_dif_pts)) if len(k1_dif_pts) > 0 else np.nan
                k2_dif_prom = k1_dif_prom / Keq_r2

                factor_t = TIME_TO_S[u_tiempo_out] / TIME_TO_S[u_t_r2]
                m1, m2 = st.columns(2)
                m1.metric(f"Integral (L / mol·{u_tiempo_out})", f"k₁ = {k1_int_prom*factor_t:.6f}", f"k₂ = {k2_int_prom*factor_t:.6f} | en {u_t_r2}: {k1_int_prom:.6f}")
                m2.metric(f"Diferencial (L / mol·{u_tiempo_out})", f"k₁ = {k1_dif_prom*factor_t:.6f}", f"k₂ = {k2_dif_prom*factor_t:.6f} | en {u_t_r2}: {k1_dif_prom:.6f}")

                st.dataframe(pd.DataFrame({
                    f"t ({u_t_r2})": t_pos,
                    "X": X[mask],
                    "CC = CA0·X": CC_pos,
                    f"k₁ (L/mol·{u_t_r2})": k1_int_pts,
                    f"k₂ (L/mol·{u_t_r2})": k1_int_pts / Keq_r2
                }), use_container_width=True)

                with st.expander("📖 Ver integral cuadrática de clase"):
                    st.latex(r"\frac{dC_C}{dt} = k_1\left(\alpha + \beta C_C + \gamma C_C^2\right)")
                    st.latex(r"\alpha = C_{A0}C_{B0}, \qquad \beta = -(C_{A0}+C_{B0}), \qquad \gamma = 1 - \frac{1}{K_{eq}}")
                    st.latex(r"\frac{1}{\sqrt{\beta^2 - 4\alpha\gamma}}\ln\left|\frac{(2\gamma C_C + \beta - \sqrt{\beta^2-4\alpha\gamma})(\beta + \sqrt{\beta^2-4\alpha\gamma})}{(2\gamma C_C + \beta + \sqrt{\beta^2-4\alpha\gamma})(\beta - \sqrt{\beta^2-4\alpha\gamma})}\right| = k_1 t")


# ==============================================================================
# MÓDULO 4: REACCIONES COMPLEJAS (PARALELAS Y EN SERIE)
# ==============================================================================
elif modulo == MODULOS_CINETICA[3]:
    mostrar_encabezado(
        "🔀 Reacciones Complejas: Paralelas y Consecutivas (en Serie)",
        "Visualiza cómo evolucionan CA, CB y CC en el tiempo, calcula selectividad, rendimiento y el tiempo óptimo del producto intermedio."
    )

    tab_p, tab_s = st.tabs([
        "Reacciones Paralelas (A → B y A → C)",
        "Reacciones en Serie / Consecutivas (A → B → C)"
    ])

    with tab_p:
        st.markdown("""
        <div class="tip-card">
        <b>💡 Esquema:</b> Un mismo reactivo A forma dos productos al mismo tiempo (<i>A → B</i> con <i>k₁</i> y <i>A → C</i> con <i>k₂</i>, ambas de 1er orden).
        </div>
        """, unsafe_allow_html=True)

        u_t_p = st.radio("⏱️ Unidad de tiempo de k₁, k₂ y t:", UNIDADES_TIEMPO, index=1, horizontal=True, key="ut_par")
        c1, c2, c3, c4 = st.columns(4)
        CA0_p = c1.number_input("CA0 (mol/L)", value=2.0, min_value=1e-6, key="ca0_p")
        k1_p = c2.number_input(f"k₁ para A → B (1/{u_t_p})", value=0.15, min_value=1e-6, format="%.4f", key="k1_p")
        k2_p = c3.number_input(f"k₂ para A → C (1/{u_t_p})", value=0.05, min_value=1e-6, format="%.4f", key="k2_p")
        t_eval_p = c4.number_input(f"Tiempo a evaluar t ({u_t_p})", value=10.0, min_value=0.01, key="teval_p")

        t_grid = np.linspace(0, max(t_eval_p * 1.5, 5.0 / (k1_p + k2_p)), 200)
        CA_t = CA0_p * np.exp(-(k1_p + k2_p) * t_grid)
        CB_t = (k1_p / (k1_p + k2_p)) * (CA0_p - CA_t)
        CC_t = (k2_p / (k1_p + k2_p)) * (CA0_p - CA_t)

        CA_e = CA0_p * np.exp(-(k1_p + k2_p) * t_eval_p)
        CB_e = (k1_p / (k1_p + k2_p)) * (CA0_p - CA_e)
        CC_e = (k2_p / (k1_p + k2_p)) * (CA0_p - CA_e)
        S_BC = k1_p / k2_p
        Y_B = CB_e / CA0_p
        Y_C = CC_e / CA0_p

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"CA ({t_eval_p:.1f} {u_t_p})", f"{CA_e:.4f} mol/L")
        m2.metric(f"CB ({t_eval_p:.1f} {u_t_p})", f"{CB_e:.4f} mol/L", f"Rend. XB = {Y_B*100:.1f}%")
        m3.metric(f"CC ({t_eval_p:.1f} {u_t_p})", f"{CC_e:.4f} mol/L", f"Rend. XC = {Y_C*100:.1f}%")
        m4.metric("Selectividad SB/C", f"{S_BC:.3f}", "k₁ / k₂")

        t_plot = conv_time(t_grid, u_t_p, u_tiempo_out)
        t_eval_out = conv_time(t_eval_p, u_t_p, u_tiempo_out)

        fig, ax = plt.subplots(figsize=(8.2, 4))
        ax.plot(t_plot, CA_t, label="CA (reactivo)", linewidth=2.6, color=PALETA["indigo"])
        ax.plot(t_plot, CB_t, label="CB (producto 1)", linewidth=2.6, color=PALETA["menta"])
        ax.plot(t_plot, CC_t, label="CC (producto 2)", linewidth=2.6, color=PALETA["coral"])
        ax.axvline(t_eval_out, color=PALETA["naranja"], linestyle="--", linewidth=1.8, label=f"t = {t_eval_out:.2f} {u_tiempo_out}")
        ax.set_xlabel(f"Tiempo t ({u_tiempo_out})")
        ax.set_ylabel("Concentración (mol/L)")
        ax.set_title("Perfiles de Concentración — Reacciones Paralelas", color=PALETA["oscuro"], fontweight="bold")
        estilizar_ax(ax)
        ax.legend()
        st.pyplot(fig)

        with st.expander("📖 Ver ecuaciones analíticas (Paralelas)"):
            st.latex(r"C_A(t) = C_{A0} e^{-(k_1+k_2)t}, \qquad C_B(t) = \frac{k_1}{k_1+k_2}(C_{A0}-C_A), \qquad C_C(t) = \frac{k_2}{k_1+k_2}(C_{A0}-C_A)")
            st.latex(r"S_{B/C} = \frac{dC_B}{dC_C} = \frac{k_1}{k_2}, \qquad X_B = \frac{C_B}{C_{A0}}, \qquad X_C = \frac{C_C}{C_{A0}}")

    with tab_s:
        st.markdown("""
        <div class="tip-card">
        <b>💡 Esquema:</b> Reacción consecutiva <b>A → B → C</b> (1er orden). El producto intermedio <b>B</b> sube hasta un máximo y luego se consume para formar <b>C</b>; aquí calculamos el <b>tiempo óptimo t_max</b>.
        </div>
        """, unsafe_allow_html=True)

        u_t_s = st.radio("⏱️ Unidad de tiempo de k₁, k₂ y t:", UNIDADES_TIEMPO, index=1, horizontal=True, key="ut_ser")
        c1, c2, c3, c4 = st.columns(4)
        CA0_s = c1.number_input("CA0 (mol/L)", value=2.0, min_value=1e-6, key="ca0_s")
        k1_s = c2.number_input(f"k₁ para A → B (1/{u_t_s})", value=0.25, min_value=1e-6, format="%.4f", key="k1_s")
        k2_s = c3.number_input(f"k₂ para B → C (1/{u_t_s})", value=0.08, min_value=1e-6, format="%.4f", key="k2_s")
        t_eval_s = c4.number_input(f"Tiempo a evaluar t ({u_t_s})", value=6.0, min_value=0.01, key="teval_s")

        if np.isclose(k1_s, k2_s):
            t_max = 1.0 / k1_s
            CB_max = CA0_s * np.exp(-1.0)
            def calc_serie(tt):
                ca = CA0_s * np.exp(-k1_s * tt)
                cb = CA0_s * k1_s * tt * np.exp(-k1_s * tt)
                cc = CA0_s - ca - cb
                return ca, cb, cc
        else:
            t_max = np.log(k1_s / k2_s) / (k1_s - k2_s)
            def calc_serie(tt):
                ca = CA0_s * np.exp(-k1_s * tt)
                cb = (k1_s / (k1_s - k2_s)) * CA0_s * (np.exp(-k2_s * tt) - np.exp(-k1_s * tt))
                cc = CA0_s - ca - cb
                return ca, cb, cc
            _, CB_max, _ = calc_serie(t_max)

        CA_e, CB_e, CC_e = calc_serie(t_eval_s)
        t_grid = np.linspace(0, max(t_eval_s * 1.5, t_max * 3.5), 250)
        CA_g, CB_g, CC_g = calc_serie(t_grid)

        t_max_out = conv_time(t_max, u_t_s, u_tiempo_out)
        t_grid_out = conv_time(t_grid, u_t_s, u_tiempo_out)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Tiempo óptimo (t_max para B)", f"{t_max_out:.3f} {u_tiempo_out}")
        m2.metric("Concentración máxima CB_max", f"{CB_max:.4f} mol/L")
        m3.metric(f"CB a t = {t_eval_s:.1f} {u_t_s}", f"{CB_e:.4f} mol/L")
        m4.metric(f"CA / CC a t = {t_eval_s:.1f} {u_t_s}", f"{CA_e:.3f} / {CC_e:.3f}")

        mostrar_tabla_equivalencias(tiempo_s=conv_time(t_max, u_t_s, "s"), titulo="⏱️ Ver t_max en segundos, minutos y horas")

        fig, ax = plt.subplots(figsize=(8.2, 4))
        ax.plot(t_grid_out, CA_g, label="CA (reactivo)", linewidth=2.6, color=PALETA["indigo"])
        ax.plot(t_grid_out, CB_g, label="CB (intermedio)", linewidth=2.8, color=PALETA["menta"])
        ax.plot(t_grid_out, CC_g, label="CC (producto final)", linewidth=2.6, color=PALETA["coral"])
        ax.scatter([t_max_out], [CB_max], color=PALETA["naranja"], edgecolor="black", s=80, zorder=5, label=f"Máximo de B ({t_max_out:.2f} {u_tiempo_out})")
        ax.set_xlabel(f"Tiempo t ({u_tiempo_out})")
        ax.set_ylabel("Concentración (mol/L)")
        ax.set_title("Perfiles de Concentración — Reacciones en Serie (A → B → C)", color=PALETA["oscuro"], fontweight="bold")
        estilizar_ax(ax)
        ax.legend()
        st.pyplot(fig)

        with st.expander("📖 Ver ecuaciones analíticas (En Serie)"):
            st.latex(r"C_A(t) = C_{A0} e^{-k_1 t}, \qquad C_B(t) = \frac{k_1}{k_1 - k_2} C_{A0}\left(e^{-k_2 t} - e^{-k_1 t}\right) = \frac{k_1}{k_1 - k_2}\left[C_{A0}\left(\frac{C_A}{C_{A0}}\right)^{k_2/k_1} - C_A\right]")
            st.latex(r"C_C(t) = C_{A0} - C_A(t) - C_B(t), \qquad t_{\max} = \frac{\ln(k_1/k_2)}{k_1 - k_2}")


# ==============================================================================
# MÓDULO 5: CINÉTICA POR PRESIÓN k = f(P) Y ARRHENIUS k = f(T)
# ==============================================================================
elif modulo == MODULOS_CINETICA[4]:
    mostrar_encabezado(
        "🌡️ Cinética en Función de la Presión k = f(P) y Temperatura k = f(T)",
        "Determina k usando mediciones de presión total en fase gaseosa o evalúa el efecto de la temperatura con Arrhenius."
    )

    tab_p, tab_t = st.tabs([
        "k = f(P) — Fase gaseosa a volumen constante",
        "k = f(T) — Ley de Arrhenius"
    ])

    # --- k = f(P) ---
    with tab_p:
        st.markdown("""
        <div class="tip-card">
        <b>💡 Idea clave (clase 5 Oct):</b> En una reacción gaseosa <b>aA(g) → bB(g) + cC(g)</b> a volumen y temperatura constantes, seguir la presión total <b>P(t)</b> es equivalente a seguir <b>CA(t)</b> usando la ley de gases ideales <i>PV = nRT</i>.
        </div>
        """, unsafe_allow_html=True)

        u_t_p_g = st.radio("⏱️ Unidad de tiempo de los datos:", UNIDADES_TIEMPO, index=1, horizontal=True, key="ut_pgas")
        c1, c2, c3, c4 = st.columns(4)
        a_coef = c1.number_input("Coef. a (reactivo A)", value=1.0, min_value=0.1, step=1.0)
        b_coef = c2.number_input("Coef. b (producto B)", value=1.0, min_value=0.0, step=1.0)
        c_coef = c3.number_input("Coef. c (producto C)", value=1.0, min_value=0.0, step=1.0)
        T_p = c4.number_input("Temperatura T (K)", value=500.0, min_value=1.0)

        delta_nu = (b_coef + c_coef - a_coef) / a_coef
        st.info(f"Cambio neto de moles por mol de A reaccionado: **Δν = (b + c - a) / a = {delta_nu:.3f}**")

        df_p_def = pd.DataFrame({
            "t": [0.0, 5.0, 10.0, 20.0, 30.0],
            "P total (atm)": [1.00, 1.22, 1.39, 1.63, 1.78]
        })
        df_p_in = st.data_editor(df_p_def, num_rows="dynamic", use_container_width=True, key="ed_pres")

        if st.button("Calcular CA(P) y ajustar k (órdenes 0, 1, 2 y 3)", type="primary"):
            if np.isclose(delta_nu, 0.0):
                st.error("Si Δν = 0 la presión total no cambia con el avance de la reacción; no se puede usar P total para seguir la cinética.")
            else:
                dfc = df_p_in.dropna().sort_values(by="t").reset_index(drop=True)
                t = dfc["t"].to_numpy(dtype=float)
                P = dfc["P total (atm)"].to_numpy(dtype=float)
                P0 = P[0]
                R_atm = 0.08206

                PA = P0 - (P - P0) / delta_nu
                CA_L = PA / (R_atm * T_p)
                # Concentración en mol / u_vol_out
                CA_out = CA_L * VOL_TO_L[u_vol_out]
                CA0_out = CA_out[0]

                if np.any(PA <= 0):
                    st.error("Algún dato de presión produce una presión parcial PA ≤ 0 (revisa que P < P0·(1 + Δν)).")
                else:
                    t_out = conv_time(t, u_t_p_g, u_tiempo_out)
                    u_c_p = f"mol/{u_vol_out}"
                    modelos_p = [
                        ("Orden 0", CA0_out - CA_out, f"{u_c_p}/{u_tiempo_out}"),
                        ("Orden 1", np.log(P0 / PA), f"1/{u_tiempo_out}"),
                        ("Orden 2", (1.0 / CA_out) - (1.0 / CA0_out), f"{u_vol_out}/(mol·{u_tiempo_out})"),
                        ("Orden 3", 0.5 * ((1.0 / CA_out**2) - (1.0 / CA0_out**2)), f"{u_vol_out}²/(mol²·{u_tiempo_out})")
                    ]
                    res_p = []
                    for nom, yv, un in modelos_p:
                        reg = linregress(t_out, yv)
                        res_p.append({"Orden": nom, "k estimada": reg.slope, "Unidades": un, "R²": reg.rvalue**2})
                    df_rp = pd.DataFrame(res_p)
                    best_p = df_rp.loc[df_rp["R²"].idxmax()]

                    st.success(f"🎉 **Mejor ajuste:** {best_p['Orden']} con **k = {best_p['k estimada']:.6f} {best_p['Unidades']}** (R² = {best_p['R²']:.5f})")

                    col_p1, col_p2 = st.columns(2)
                    with col_p1:
                        st.markdown("#### Conversión de Presión a Concentración")
                        st.dataframe(pd.DataFrame({
                            f"t ({u_tiempo_out})": t_out,
                            "P total (atm)": P,
                            "PA (atm)": PA,
                            f"CA ({u_c_p})": CA_out
                        }), use_container_width=True)
                    with col_p2:
                        st.markdown("#### Comparación de órdenes (0 a 3)")
                        st.dataframe(df_rp.style.format({"k estimada": "{:.6f}", "R²": "{:.6f}"}), use_container_width=True)

                    with st.expander("📖 Ver fórmulas de clase para A(g) → B(g) + C(g)"):
                        st.latex(r"P_A = P_0 - \frac{P - P_0}{\Delta \nu}, \qquad C_A = \frac{P_A}{RT}")
                        st.latex(r"\text{Para } A \to B + C \;(\Delta \nu = 1): \quad C_A = \frac{2P_0 - P}{RT} \quad\Rightarrow\quad k_{n=1} = \frac{1}{t}\ln\left(\frac{P_0}{2P_0 - P}\right)")

    # --- ARRHENIUS k = f(T) ---
    with tab_t:
        modo_arr = st.radio(
            "¿Qué datos de temperatura tienes?",
            [
                "Tengo 2 temperaturas (T₁, k₁ y T₂, k₂) → hallar Ea, A y proyectar k₃",
                "Tengo k₁, T₁ y Energía de activación Ea → hallar k₂ a otra temperatura T₂",
                "Tengo una tabla con 3 o más pares (T, k) → regresión lineal ln(k) vs 1/T"
            ]
        )
        R_J = 8.314

        if "2 temperaturas" in modo_arr:
            u_temp = st.radio("Unidad de temperatura:", ["Kelvin (K)", "Celsius (°C)"], horizontal=True, key="ut_arr1")
            c1, c2, c3 = st.columns(3)
            T1_in = c1.number_input("T₁", value=300.0 if "K" in u_temp else 25.0)
            k1_in = c1.number_input("k₁", value=0.015, min_value=1e-12, format="%.6f")
            T2_in = c2.number_input("T₂", value=320.0 if "K" in u_temp else 45.0)
            k2_in = c2.number_input("k₂", value=0.065, min_value=1e-12, format="%.6f")
            T3_in = c3.number_input("T₃ (proyección)", value=340.0 if "K" in u_temp else 65.0)

            if st.button("Calcular Arrhenius (2 puntos)", type="primary"):
                T1 = T1_in if "K" in u_temp else T1_in + 273.15
                T2 = T2_in if "K" in u_temp else T2_in + 273.15
                T3 = T3_in if "K" in u_temp else T3_in + 273.15
                if np.isclose(T1, T2):
                    st.error("T₁ y T₂ deben ser diferentes.")
                else:
                    Ea = (R_J * np.log(k2_in / k1_in)) / ((1.0 / T1) - (1.0 / T2))
                    A_f = k1_in * np.exp(Ea / (R_J * T1))
                    k3 = A_f * np.exp(-Ea / (R_J * T3))

                    m1, m2, m3 = st.columns(3)
                    m1.metric("Energía de activación (Ea)", f"{Ea/1000:.2f} kJ/mol", f"{Ea:.1f} J/mol")
                    m2.metric("Factor preexponencial (A)", f"{A_f:.3e}")
                    m3.metric(f"k proyectada a {T3:.2f} K", f"{k3:.6f}")

                    with st.expander("📖 Ver ecuación aplicada"):
                        st.latex(r"\ln\left(\frac{k_2}{k_1}\right) = \frac{E_a}{R}\left(\frac{1}{T_1} - \frac{1}{T_2}\right), \qquad k = A e^{-E_a/(RT)}")

        elif "Energía de activación" in modo_arr:
            u_temp = st.radio("Unidad de temperatura:", ["Kelvin (K)", "Celsius (°C)"], horizontal=True, key="ut_arr2")
            c1, c2, c3, c4 = st.columns(4)
            T1_in = c1.number_input("T₁", value=300.0 if "K" in u_temp else 25.0, key="a2_t1")
            k1_in = c2.number_input("k₁", value=0.02, min_value=1e-12, format="%.6f", key="a2_k1")
            Ea_kJ = c3.number_input("Ea (kJ/mol)", value=55.0, min_value=0.01, key="a2_ea")
            T2_in = c4.number_input("Nueva temperatura T₂", value=350.0 if "K" in u_temp else 75.0, key="a2_t2")

            if st.button("Calcular k₂", type="primary"):
                T1 = T1_in if "K" in u_temp else T1_in + 273.15
                T2 = T2_in if "K" in u_temp else T2_in + 273.15
                Ea_J = Ea_kJ * 1000.0
                k2_out = k1_in * np.exp((Ea_J / R_J) * (1.0 / T1 - 1.0 / T2))
                st.metric(f"Nueva constante k₂ a {T2:.2f} K", f"{k2_out:.6f}", f"{k2_out/k1_in:.2f}× respecto a k₁")

        else:
            df_arr_def = pd.DataFrame({
                "T (K)": [300.0, 310.0, 320.0, 330.0],
                "k": [0.012, 0.025, 0.051, 0.098]
            })
            df_arr_in = st.data_editor(df_arr_def, num_rows="dynamic", use_container_width=True, key="ed_arr")
            if st.button("Ejecutar regresión de Arrhenius", type="primary"):
                dfc = df_arr_in.dropna()
                T = dfc["T (K)"].to_numpy(dtype=float)
                kv = dfc["k"].to_numpy(dtype=float)
                if len(T) < 2 or np.any(T <= 0) or np.any(kv <= 0):
                    st.error("Necesitas al menos 2 filas con T y k positivos.")
                else:
                    invT = 1.0 / T
                    lnk = np.log(kv)
                    reg = linregress(invT, lnk)
                    Ea = -reg.slope * R_J
                    A_f = np.exp(reg.intercept)

                    m1, m2, m3 = st.columns(3)
                    m1.metric("Energía de activación (Ea)", f"{Ea/1000:.2f} kJ/mol")
                    m2.metric("Factor preexponencial (A)", f"{A_f:.3e}")
                    m3.metric("Ajuste R²", f"{reg.rvalue**2:.6f}")

                    fig, ax = plt.subplots(figsize=(7.5, 3.8))
                    ax.scatter(invT, lnk, color=PALETA["coral"], s=55, label="Datos", zorder=3)
                    ax.plot(invT, reg.intercept + reg.slope * invT, color=PALETA["indigo"], linewidth=2.5, label=f"Pendiente = -Ea/R = {reg.slope:.1f}")
                    ax.set_xlabel("1 / T (1/K)")
                    ax.set_ylabel("ln(k)")
                    ax.set_title("Gráfica de Arrhenius", color=PALETA["oscuro"], fontweight="bold")
                    estilizar_ax(ax)
                    ax.legend()
                    st.pyplot(fig)


# ==============================================================================
# MÓDULO 6: REACTOR BATCH (INTERMITENTE / LOTES)
# ==============================================================================
elif modulo == MODULOS_REACTORES[0]:
    mostrar_encabezado(
        "🥣 Diseño de Reactor Batch (Intermitente / Por Lotes)",
        "Calcula tiempo de reacción, tamaño del reactor con tiempo muerto y masa de carga, o evalúa reacciones reversibles."
    )

    tab_b1, tab_b2 = st.tabs([
        "Batch Irreversible (orden n + tiempo muerto y producción)",
        "Batch Reversible 2do orden (A + B ⇌ C + D)"
    ])

    # --- TAB B1: BATCH IRREVERSIBLE + PRODUCCIÓN (ACETATO DE BUTILO) ---
    with tab_b1:
        preset_b1 = st.selectbox(
            "🎓 Cargar ejemplo de clase:",
            [
                "Ejemplo de clase: Producción de Acetato de Butilo (100 lb/h, 2do orden)",
                "Ingresar mis propios datos"
            ]
        )

        es_butilo = "Butilo" in preset_b1
        c1, c2 = st.columns(2)
        with c1:
            n_b = st.number_input("Orden de reacción (n)", value=2.0 if es_butilo else 1.0, step=0.5, key=f"nb_{preset_b1}")
            u_t_b_in = st.radio("⏱️ Unidad de tiempo de k:", UNIDADES_TIEMPO, index=1, horizontal=True, key=f"utb_{preset_b1}")
            u_v_b_in = st.radio("🧪 Unidad de volumen de k y CA0:", UNIDADES_VOLUMEN, index=0 if es_butilo else 1, horizontal=True, key=f"uvb_{preset_b1}")
            k_b = st.number_input(
                f"Constante cinética k (consistente con mol/{u_v_b_in} y {u_t_b_in})",
                value=17.4 if es_butilo else 0.05,
                min_value=1e-9,
                format="%.6f",
                key=f"kb_{preset_b1}"
            )
            X_b = st.slider("Conversión deseada (X)", 0.01, 0.99, 0.50 if es_butilo else 0.80, 0.01, key=f"xb_{preset_b1}")

        with c2:
            modo_ca0 = st.radio(
                "¿Cómo quieres ingresar CA0?",
                [
                    "Calcular CA0 a partir de mezcla molar y densidad (como Acetato de Butilo)",
                    "Tengo CA0 directamente"
                ],
                index=0 if es_butilo else 1,
                key=f"mca0_{preset_b1}"
            )
            if "densidad" in modo_ca0:
                col_m1, col_m2 = st.columns(2)
                PM_A = col_m1.number_input("PM reactivo A (g/mol)", value=60.05, key=f"pma_{preset_b1}")
                PM_B = col_m2.number_input("PM reactivo B (g/mol)", value=74.12, key=f"pmb_{preset_b1}")
                rel_BA = col_m1.number_input("Relación molar B / A", value=5.0, min_value=0.0, key=f"rba_{preset_b1}")
                rho_mez = col_m2.number_input("Densidad mezcla ρ (g/cm³)", value=0.75, min_value=0.01, key=f"rho_{preset_b1}")
                masa_1molA = PM_A + rel_BA * PM_B
                vol_L_1molA = (masa_1molA / rho_mez) * 0.001  # L por mol de A
                vol_uv_1molA = conv_vol(vol_L_1molA, "L", u_v_b_in)
                CA0_b = 1.0 / vol_uv_1molA
                st.info(f"CA0 calculada = **{CA0_b:.6f} mol/{u_v_b_in}**")
            else:
                CA0_b = st.number_input(
                    f"Concentración inicial CA0 (mol/{u_v_b_in})",
                    value=1.0, min_value=1e-7, format="%.6f", key=f"ca0b_{preset_b1}"
                )
                PM_A, PM_B, rel_BA, rho_mez = 60.05, 74.12, 0.0, 1.0

        st.divider()
        calc_tam = st.checkbox("Calcular tamaño del reactor por meta de producción y tiempo muerto", value=es_butilo, key=f"ct_{preset_b1}")
        if calc_tam:
            p1, p2, p3, p4, p5 = st.columns([1, 1, 1, 1, 1])
            u_prod = p1.selectbox("Unidad producción", ["lb/h", "kg/h", "mol/h"], index=0 if es_butilo else 2, key=f"up_{preset_b1}")
            prod_val = p2.number_input(f"Producción ({u_prod})", value=100.0, min_value=0.01, key=f"pv_{preset_b1}")
            PM_prod = p3.number_input("PM producto (g/mol)", value=116.16, min_value=1.0, help="Acetato de butilo = 116.16 g/mol", key=f"pmp_{preset_b1}")
            t_muerto = p4.number_input("Tiempo muerto tM", value=30.0, min_value=0.0, key=f"tm_{preset_b1}")
            u_tm = p5.selectbox("Unidad tM", UNIDADES_TIEMPO, index=1, key=f"utm_{preset_b1}")

        if st.button("Calcular diseño del Batch", type="primary"):
            def inv_rate_b(x):
                ca = CA0_b * (1.0 - x)
                return CA0_b / (k_b * (ca ** n_b))

            t_op_in, _ = quad(inv_rate_b, 0.0, X_b)  # en u_t_b_in
            t_op_s = conv_time(t_op_in, u_t_b_in, "s")
            t_op_out = conv_time(t_op_s, "s", u_tiempo_out)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Tiempo de reacción (t₀)", f"{t_op_out:.3f} {u_tiempo_out}", f"{t_op_in:.2f} {u_t_b_in}")

            V_L = None
            t_ref_s = t_op_s
            if calc_tam:
                t_muerto_s = conv_time(t_muerto, u_tm, "s")
                t_tot_s = t_op_s + t_muerto_s
                t_tot_h = t_tot_s / 3600.0
                t_tot_out = conv_time(t_tot_s, "s", u_tiempo_out)
                t_ref_s = t_tot_s

                if u_prod == "lb/h":
                    prod_mol_h = (prod_val * 453.592) / PM_prod
                elif u_prod == "kg/h":
                    prod_mol_h = (prod_val * 1000.0) / PM_prod
                else:
                    prod_mol_h = prod_val

                NA0_lote = (prod_mol_h * t_tot_h) / X_b
                V_uv_in = NA0_lote / CA0_b
                V_L = conv_vol(V_uv_in, u_v_b_in, "L")
                V_out = conv_vol(V_L, "L", u_vol_out)

                m2.metric("Tiempo total de ciclo (tT)", f"{t_tot_out:.3f} {u_tiempo_out}", f"{t_tot_h:.3f} h/lote")
                m3.metric(f"Volumen del reactor ({u_vol_out})", f"{V_out:.3f} {u_vol_out}", f"US: {conv_vol(V_L,'L','gal US'):.2f} gal | UK: {conv_vol(V_L,'L','gal UK'):.2f} gal")
                m4.metric("Moles iniciales de A / lote", f"{NA0_lote:.2f} mol")

                if "densidad" in modo_ca0:
                    mA_kg = (NA0_lote * PM_A) / 1000.0
                    mB_kg = (NA0_lote * rel_BA * PM_B) / 1000.0
                    st.info(
                        f"**Carga de reactivos por lote:** Reactivo A = **{mA_kg:.2f} kg** ({mA_kg*2.20462:.1f} lb) | "
                        f"Reactivo B = **{mB_kg:.2f} kg** ({mB_kg*2.20462:.1f} lb) | "
                        f"**Masa total = {mA_kg + mB_kg:.2f} kg**"
                    )

            mostrar_tabla_equivalencias(vol_L=V_L, tiempo_s=t_ref_s)

            xg = np.linspace(0, X_b, 100)
            tg = [conv_time(quad(inv_rate_b, 0.0, xi)[0], u_t_b_in, u_tiempo_out) for xi in xg]
            fig, ax = plt.subplots(figsize=(7.8, 3.8))
            ax.plot(tg, xg * 100, color=PALETA["indigo"], linewidth=2.6)
            ax.fill_between(tg, xg * 100, color=PALETA["turquesa"], alpha=0.14)
            ax.scatter([t_op_out], [X_b * 100], color=PALETA["coral"], s=85, zorder=5, label=f"Objetivo: {t_op_out:.2f} {u_tiempo_out} → {X_b*100:.0f}%")
            ax.set_xlabel(f"Tiempo de reacción t ({u_tiempo_out})")
            ax.set_ylabel("Conversión X (%)")
            ax.set_title("Avance de la Reacción en el Reactor Batch", color=PALETA["oscuro"], fontweight="bold")
            estilizar_ax(ax)
            ax.legend()
            st.pyplot(fig)

            with st.expander("📖 Ver ecuaciones de diseño del Batch"):
                st.latex(r"t_0 = C_{A0}\int_0^X \frac{dX}{-r_A} = C_{A0}\int_0^X \frac{dX}{k\,C_{A0}^n(1-X)^n}")
                st.latex(r"t_T = t_0 + t_M, \qquad N_{A0,\text{lote}} = \frac{\text{Prod (mol/h)} \cdot t_T(\text{h})}{X}, \qquad V = \frac{N_{A0,\text{lote}}}{C_{A0}}")

    # --- TAB B2: BATCH REVERSIBLE 2DO ORDEN (ACETATO DE ETILO) ---
    with tab_b2:
        preset_b2 = st.selectbox(
            "🎓 Cargar ejemplo de clase:",
            [
                "Ejemplo de clase: Acetato de Etilo (Ácido acético + Etanol, 100 gal US, 120 min)",
                "Ingresar mis propios datos"
            ]
        )
        es_etilo = "Etilo" in preset_b2

        c_e0, c_e1 = st.columns(2)
        u_t_e_in = c_e0.radio("⏱️ Unidad de tiempo de k₁, k₂:", UNIDADES_TIEMPO, index=1, horizontal=True, key=f"ute_{preset_b2}")
        u_v_e_carga = c_e1.radio("🧪 Unidad del volumen cargado:", UNIDADES_VOLUMEN, index=3 if es_etilo else 1, horizontal=True, key=f"uve_{preset_b2}")

        c1, c2, c3 = st.columns(3)
        CA0_e = c1.number_input("CA0 (mol/L)", value=4.0 if es_etilo else 2.0, min_value=1e-6, key=f"e_ca0_{preset_b2}")
        CB0_e = c1.number_input("CB0 (mol/L)", value=10.4 if es_etilo else 3.0, min_value=1e-6, key=f"e_cb0_{preset_b2}")
        CC0_e = c2.number_input("CC0 (mol/L)", value=0.0, min_value=0.0, key=f"e_cc0_{preset_b2}")
        CD0_e = c2.number_input("CD0 (mol/L)", value=18.0 if es_etilo else 0.0, min_value=0.0, key=f"e_cd0_{preset_b2}")
        k1_e = c3.number_input(f"k₁ directa L/(mol·{u_t_e_in})", value=4.76e-4 if es_etilo else 1e-3, min_value=1e-10, format="%.6f", key=f"e_k1_{preset_b2}")
        k2_e = c3.number_input(f"k₂ inversa L/(mol·{u_t_e_in})", value=1.63e-4 if es_etilo else 2e-4, min_value=1e-10, format="%.6f", key=f"e_k2_{preset_b2}")

        b_e1, b_e2, b_e3 = st.columns(3)
        t_objetivo_val = b_e1.number_input("Tiempo de operación a evaluar", value=120.0, min_value=0.01, key=f"e_t_{preset_b2}")
        u_t_obj = b_e2.selectbox("Unidad del tiempo a evaluar", UNIDADES_TIEMPO, index=1, key=f"e_uto_{preset_b2}")
        V_carga_val = b_e3.number_input(f"Volumen cargado ({u_v_e_carga})", value=100.0 if es_etilo else 50.0, min_value=0.01, key=f"e_vc_{preset_b2}")

        if st.button("Calcular equilibrio y conversión en Batch reversible", type="primary"):
            t_objetivo = conv_time(t_objetivo_val, u_t_obj, u_t_e_in)
            V_carga_L = conv_vol(V_carga_val, u_v_e_carga, "L")

            def rA_rev2(x):
                ca = CA0_e * (1.0 - x)
                cb = CB0_e - CA0_e * x
                cc = CC0_e + CA0_e * x
                cd = CD0_e + CA0_e * x
                return k1_e * ca * cb - k2_e * cc * cd

            x_lim = min(1.0, CB0_e / CA0_e)
            if rA_rev2(0.0) <= 0:
                st.error("Con estas concentraciones iniciales la reacción inversa domina (rA ≤ 0 en X = 0).")
            else:
                Xeq = brentq(rA_rev2, 0.0, x_lim - 1e-7)

                def f_tiempo(x):
                    return CA0_e * quad(lambda xi: 1.0 / rA_rev2(xi), 0.0, x)[0] - t_objetivo

                t_cerca_eq = CA0_e * quad(lambda xi: 1.0 / rA_rev2(xi), 0.0, Xeq * 0.999)[0]
                if t_objetivo >= t_cerca_eq:
                    X_t = Xeq * 0.999
                else:
                    X_t = brentq(f_tiempo, 1e-7, Xeq * 0.999)

                moles_prod = CA0_e * V_carga_L * X_t
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Conversión al equilibrio (Xeq)", f"{Xeq*100:.2f}%", f"Keq = {k1_e/k2_e:.3f}")
                m2.metric(f"Conversión a {t_objetivo_val:.1f} {u_t_obj}", f"{X_t*100:.2f}%", f"X = {X_t:.4f}")
                m3.metric(f"Volumen cargado ({u_vol_out})", f"{conv_vol(V_carga_L, 'L', u_vol_out):.2f} {u_vol_out}")
                m4.metric("Producto C formado", f"{moles_prod:.1f} mol")

                mostrar_tabla_equivalencias(vol_L=V_carga_L, tiempo_s=conv_time(t_objetivo_val, u_t_obj, "s"))

                x_pts = np.linspace(0.0, Xeq * 0.95, 10)
                t_pts_in = [CA0_e * quad(lambda xi: 1.0 / rA_rev2(xi), 0.0, xp)[0] for xp in x_pts]
                t_pts_out = [conv_time(ti, u_t_e_in, u_tiempo_out) for ti in t_pts_in]
                t_obj_out = conv_time(t_objetivo_val, u_t_obj, u_tiempo_out)
                r_pts = [rA_rev2(xp) for xp in x_pts]

                c_gr, c_tb = st.columns([1.2, 1])
                with c_gr:
                    fig, ax = plt.subplots(figsize=(6.8, 3.9))
                    ax.plot(t_pts_out, x_pts * 100, color=PALETA["menta"], linewidth=2.6, label="X(t)")
                    ax.axhline(Xeq * 100, color=PALETA["coral"], linestyle="--", linewidth=2, label=f"Límite equilibrio = {Xeq*100:.2f}%")
                    ax.scatter([t_obj_out], [X_t * 100], color=PALETA["indigo"], s=85, zorder=5, label=f"t={t_obj_out:.2f} {u_tiempo_out} → {X_t*100:.2f}%")
                    ax.set_xlabel(f"Tiempo t ({u_tiempo_out})")
                    ax.set_ylabel("Conversión X (%)")
                    ax.set_title("Evolución hacia el Equilibrio Químico", color=PALETA["oscuro"], fontweight="bold")
                    estilizar_ax(ax)
                    ax.legend()
                    st.pyplot(fig)
                with c_tb:
                    st.markdown("#### 📋 Tabla de comportamiento (0 a Xeq)")
                    st.dataframe(pd.DataFrame({
                        "X": x_pts,
                        "X (%)": x_pts * 100,
                        f"-rA (mol/L·{u_t_e_in})": r_pts,
                        f"t ({u_tiempo_out})": t_pts_out
                    }).style.format({"X": "{:.4f}", "X (%)": "{:.1f}%", f"-rA (mol/L·{u_t_e_in})": "{:.5f}", f"t ({u_tiempo_out})": "{:.2f}"}), use_container_width=True)


# ==============================================================================
# MÓDULO 7: REACTORES CONTINUOS (RTCA Y RTFP)
# ==============================================================================
elif modulo == MODULOS_REACTORES[1]:
    mostrar_encabezado(
        "🏭 Diseño de Reactores Continuos: RTCA (CSTR) y RTFP (PFR)",
        "Dimensiona reactores en fase líquida o gaseosa (con inertes y cambio de moles δ) y compara RTCA vs. RTFP con gráficos de Levenspiel."
    )

    tab_c1, tab_c2 = st.tabs([
        "Reacción Irreversible (Líquido o Gas con δ e inertes)",
        "Reacción Reversible en Fase Gaseosa (A ⇌ bB con Kp)"
    ])

    # --- TAB C1: IRREVERSIBLE LIQUIDO O GAS ---
    with tab_c1:
        preset_c1 = st.selectbox(
            "🎓 Cargar ejemplo de clase:",
            [
                "Ejemplo 1 (4 Nov): RTFP líquido A → B (Q=10 L/min, k=0.23, X=90%)",
                "Ejemplo 2 (19 Oct): Acetaldehído en RTCA (520°C, 1 atm, 2do orden, X=75%)",
                "Ejemplo 3 (28 Oct): Mezcla con 50% inertes (Q=6 L/s, 10 atm, 149°C, X=80%)",
                "Ejemplo 4 (28 Oct): Gas 2A → 4B en RTFP (215°C, 5 atm, 2do orden, X=80%)",
                "Ejemplo 5 (4 Nov): Etano a Etileno C2H6 → C2H4 + H2 (140,000 ton/año, X=80%)",
                "Ingresar mis propios datos"
            ]
        )

        cfg = {
            "Ejemplo 1": dict(fase="Líquida (δ = 0)", n=1.0, k=0.23, X=0.90, modo_f="Flujo volumétrico Q y CA0", Q=10.0, CA0=1.0, FA0=10.0, T=298.15, P=1.0, yA0=1.0, delta=0.0, u_t="min", u_v="L"),
            "Ejemplo 2": dict(fase="Gaseosa (gas ideal con expansión δ)", n=2.0, k=0.43, X=0.75, modo_f="Flujo molar FA0 (calcula Q por gas ideal)", Q=1.0, CA0=0.0153, FA0=0.0022727, T=793.15, P=1.0, yA0=1.0, delta=1.0, u_t="s", u_v="m³"),
            "Ejemplo 3": dict(fase="Gaseosa (gas ideal con expansión δ)", n=1.0, k=0.0434, X=0.80, modo_f="Flujo volumétrico Q (calcula CA0 por gas ideal)", Q=6.0, CA0=0.1444, FA0=0.867, T=422.15, P=10.0, yA0=0.5, delta=0.0, u_t="s", u_v="L"),
            "Ejemplo 4": dict(fase="Gaseosa (gas ideal con expansión δ)", n=2.0, k=0.0115, X=0.80, modo_f="Flujo volumétrico Q (calcula CA0 por gas ideal)", Q=1.0, CA0=0.1249, FA0=0.1249, T=488.15, P=5.0, yA0=1.0, delta=1.0, u_t="s", u_v="L"),
            "Ejemplo 5": dict(fase="Gaseosa (gas ideal con expansión δ)", n=1.0, k=3.066, X=0.80, modo_f="Flujo molar FA0 (calcula Q por gas ideal)", Q=1.0, CA0=0.06647, FA0=197.8, T=1100.0, P=6.0, yA0=1.0, delta=1.0, u_t="s", u_v="L"),
        }
        p_key = next((k for k in cfg if preset_c1.startswith(k)), None)
        d = cfg[p_key] if p_key else dict(fase="Líquida (δ = 0)", n=1.0, k=0.1, X=0.80, modo_f="Flujo volumétrico Q y CA0", Q=10.0, CA0=1.0, FA0=10.0, T=300.0, P=1.0, yA0=1.0, delta=0.0, u_t="min", u_v="L")

        c1, c2 = st.columns(2)
        with c1:
            fase_c = st.radio(
                "Fase de la reacción:",
                ["Líquida (δ = 0)", "Gaseosa (gas ideal con expansión δ)"],
                index=0 if "Líquida" in d["fase"] else 1,
                key=f"fc_{preset_c1}"
            )
            u_v_c = st.radio("🧪 Unidad de volumen de entrada (k y Q):", UNIDADES_VOLUMEN, index=UNIDADES_VOLUMEN.index(d["u_v"]), horizontal=True, key=f"uv_{preset_c1}")
            u_t_c = st.radio("⏱️ Unidad de tiempo de entrada (k y Q):", UNIDADES_TIEMPO, index=UNIDADES_TIEMPO.index(d["u_t"]), horizontal=True, key=f"ut_{preset_c1}")
            n_c = st.number_input("Orden de reacción (n)", value=d["n"], step=0.5, key=f"nc_{preset_c1}")
            k_c = st.number_input(f"Constante cinética k (base {u_v_c} y {u_t_c})", value=d["k"], min_value=1e-9, format="%.6f", key=f"kc_{preset_c1}")
            X_c = st.slider("Conversión deseada (X)", 0.01, 0.99, d["X"], 0.01, key=f"xc_{preset_c1}")

        u_mol_c = "kmol" if u_v_c == "m³" else "mol"
        with c2:
            if "Líquida" in fase_c:
                Q_c = st.number_input(f"Flujo volumétrico Q ({u_v_c}/{u_t_c})", value=d["Q"], min_value=1e-9, format="%.4f", key=f"qc_{preset_c1}")
                CA0_c = st.number_input(f"Concentración inicial CA0 ({u_mol_c}/{u_v_c})", value=d["CA0"], min_value=1e-9, format="%.5f", key=f"ca0c_{preset_c1}")
                FA0_c = Q_c * CA0_c
                eps_c = 0.0
            else:
                R_gas = 0.08206  # L·atm/(mol·K) == m³·atm/(kmol·K)
                g1, g2 = st.columns(2)
                T_c = g1.number_input("Temperatura T (K)", value=d["T"], min_value=1.0, key=f"tc_{preset_c1}")
                P_c = g2.number_input("Presión P (atm)", value=d["P"], min_value=0.001, key=f"pc_{preset_c1}")
                yA0_c = g1.number_input("Fracción molar inicial yA0 (sin inertes = 1)", value=d["yA0"], min_value=0.01, max_value=1.0, key=f"ya0c_{preset_c1}")
                delta_c = g2.number_input("Cambio de moles δ = (n_prod - n_react)/n_react", value=d["delta"], step=0.5, help="Ej. A → B + C tiene δ = +1; 2A → 4B tiene δ = +1.", key=f"delc_{preset_c1}")

                eps_c = yA0_c * delta_c
                CA0_mol_L = (yA0_c * P_c) / (R_gas * T_c)
                if u_v_c == "m³":
                    CA0_c = CA0_mol_L  # kmol/m³ == mol/L
                else:
                    CA0_c = CA0_mol_L * VOL_TO_L[u_v_c]  # mol / u_v_c
                st.info(f"Por gas ideal: **CA0 = {CA0_c:.5f} {u_mol_c}/{u_v_c}** | Factor efectivo **εA = yA0·δ = {eps_c:.3f}**")

                modo_flujo = st.radio(
                    "¿Qué dato de flujo conoces?",
                    ["Flujo volumétrico Q (calcula FA0 = Q·CA0)", "Flujo molar FA0 (calcula Q = FA0/CA0)"],
                    index=0 if "volumétrico" in d["modo_f"] else 1,
                    key=f"mf_{preset_c1}"
                )
                if "volumétrico" in modo_flujo:
                    Q_c = st.number_input(f"Flujo volumétrico Q ({u_v_c}/{u_t_c})", value=d["Q"], min_value=1e-9, format="%.5f", key=f"qcg_{preset_c1}")
                    FA0_c = Q_c * CA0_c
                else:
                    FA0_c = st.number_input(f"Flujo molar inicial FA0 ({u_mol_c}/{u_t_c})", value=d["FA0"], min_value=1e-9, format="%.6f", key=f"fa0cg_{preset_c1}")
                    Q_c = FA0_c / CA0_c

        if st.button("Calcular y comparar RTCA vs RTFP", type="primary"):
            def rA_cont(x):
                ca = CA0_c * (1.0 - x) / (1.0 + eps_c * x)
                return k_c * (ca ** n_c)

            rA_sal = rA_cont(X_c)
            V_rtca_in = (FA0_c * X_c) / rA_sal
            th_rtca_in = V_rtca_in / Q_c

            V_rtfp_in, _ = quad(lambda x: FA0_c / rA_cont(x), 0.0, X_c)
            th_rtfp_in = V_rtfp_in / Q_c

            # Conversión a unidades de salida preferidas
            V_rtca_L = conv_vol(V_rtca_in, u_v_c, "L")
            V_rtfp_L = conv_vol(V_rtfp_in, u_v_c, "L")
            V_rtca_out = conv_vol(V_rtca_L, "L", u_vol_out)
            V_rtfp_out = conv_vol(V_rtfp_L, "L", u_vol_out)

            th_rtca_out = conv_time(th_rtca_in, u_t_c, u_tiempo_out)
            th_rtfp_out = conv_time(th_rtfp_in, u_t_c, u_tiempo_out)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric(f"Volumen RTCA ({u_vol_out})", f"{V_rtca_out:.3f} {u_vol_out}", f"US: {conv_vol(V_rtca_L,'L','gal US'):.2f} gal | UK: {conv_vol(V_rtca_L,'L','gal UK'):.2f} gal")
            m2.metric(f"Residencia θ RTCA ({u_tiempo_out})", f"{th_rtca_out:.3f} {u_tiempo_out}")
            m3.metric(f"Volumen RTFP ({u_vol_out})", f"{V_rtfp_out:.3f} {u_vol_out}", f"US: {conv_vol(V_rtfp_L,'L','gal US'):.2f} gal | UK: {conv_vol(V_rtfp_L,'L','gal UK'):.2f} gal")
            m4.metric(f"Residencia θ RTFP ({u_tiempo_out})", f"{th_rtfp_out:.3f} {u_tiempo_out}")

            if V_rtfp_in < V_rtca_in:
                ahorro = (1.0 - V_rtfp_in / V_rtca_in) * 100.0
                st.success(f"💡 Para esta cinética de orden n = {n_c}, el **RTFP requiere {ahorro:.1f}% menos volumen** que el RTCA para lograr la misma conversión ({X_c*100:.0f}%).")

            with st.expander("🔄 Ver tabla de equivalencias (RTCA y RTFP en cm³, L, m³, gal US, gal UK y s, min, h)"):
                eq_v = pd.DataFrame({
                    "Unidad de Volumen": [ETIQUETAS_VOLUMEN[u] for u in UNIDADES_VOLUMEN],
                    "RTCA (CSTR)": [conv_vol(V_rtca_L, "L", u) for u in UNIDADES_VOLUMEN],
                    "RTFP (PFR)": [conv_vol(V_rtfp_L, "L", u) for u in UNIDADES_VOLUMEN]
                })
                eq_t = pd.DataFrame({
                    "Unidad de Tiempo": [ETIQUETAS_TIEMPO[u] for u in UNIDADES_TIEMPO],
                    "θ RTCA": [conv_time(th_rtca_in, u_t_c, u) for u in UNIDADES_TIEMPO],
                    "θ RTFP": [conv_time(th_rtfp_in, u_t_c, u) for u in UNIDADES_TIEMPO]
                })
                ce1, ce2 = st.columns(2)
                ce1.dataframe(eq_v.style.format({"RTCA (CSTR)": "{:,.4f}", "RTFP (PFR)": "{:,.4f}"}), use_container_width=True, hide_index=True)
                ce2.dataframe(eq_t.style.format({"θ RTCA": "{:,.4f}", "θ RTFP": "{:,.4f}"}), use_container_width=True, hide_index=True)

            # Gráficos de Levenspiel convertidos a u_vol_out
            factor_v_plot = VOL_TO_L[u_v_c] / VOL_TO_L[u_vol_out]
            xg = np.linspace(0, min(0.96, X_c + 0.06), 200)
            yg = [(FA0_c / rA_cont(xi)) * factor_v_plot for xi in xg]
            xf = np.linspace(0, X_c, 150)
            yf = [(FA0_c / rA_cont(xi)) * factor_v_plot for xi in xf]
            y_sal = (FA0_c / rA_sal) * factor_v_plot

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.1))
            ax1.plot(xg, yg, color=PALETA["indigo"], linewidth=2.4)
            ax1.fill_between([0, X_c], [y_sal, y_sal], color=PALETA["coral"], alpha=0.35, label=f"V RTCA = {V_rtca_out:.2f} {u_vol_out}")
            ax1.plot([0, X_c, X_c], [y_sal, y_sal, 0], linestyle="--", color=PALETA["coral"], linewidth=1.8)
            ax1.set_title("Levenspiel: RTCA (Rectángulo)", color=PALETA["oscuro"], fontweight="bold")
            ax1.set_xlabel("Conversión X")
            ax1.set_ylabel(f"FA0 / (-rA)  [{u_vol_out}]")
            estilizar_ax(ax1)
            ax1.legend()

            ax2.plot(xg, yg, color=PALETA["indigo"], linewidth=2.4)
            ax2.fill_between(xf, yf, color=PALETA["menta"], alpha=0.38, label=f"V RTFP = {V_rtfp_out:.2f} {u_vol_out}")
            ax2.set_title("Levenspiel: RTFP (Área bajo la curva)", color=PALETA["oscuro"], fontweight="bold")
            ax2.set_xlabel("Conversión X")
            ax2.set_ylabel(f"FA0 / (-rA)  [{u_vol_out}]")
            estilizar_ax(ax2)
            ax2.legend()
            plt.tight_layout()
            st.pyplot(fig)

            with st.expander("📖 Ver ecuaciones de diseño"):
                st.latex(r"V_{\text{RTCA}} = \frac{F_{A0}\,X}{-r_A\big|_X}, \qquad V_{\text{RTFP}} = F_{A0}\int_0^X \frac{dX}{-r_A}, \qquad \theta = \frac{V}{Q}")
                st.latex(r"C_A = C_{A0}\left(\frac{1 - X}{1 + \varepsilon_A X}\right), \qquad C_{A0} = \frac{y_{A0} P}{RT}")

    # --- TAB C2: REVERSIBLE EN FASE GASEOSA A <=> 2B CON Kp ---
    with tab_c2:
        st.markdown("""
        <div class="tip-card">
        <b>💡 Ejemplo de clase (9 Nov):</b> Reacción reversible en fase gaseosa <b>A ⇌ 2B</b> con constante de equilibrio en presiones <b>Kp</b>. Primero verificamos la conversión máxima al equilibrio <b>Xeq</b> y luego calculamos el volumen del RTFP y RTCA.
        </div>
        """, unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        FA0_rg = c1.number_input("FA0 (kmol/h)", value=1.0, min_value=1e-6)
        T_rg = c1.number_input("Temperatura T (K)", value=1219.0, min_value=1.0)
        P_rg = c2.number_input("Presión P (atm)", value=1.0, min_value=0.001)
        k1_rg = c2.number_input("Constante directa k₁ (1/h)", value=200.0, min_value=1e-6)
        Kp_rg = c3.number_input("Constante de equilibrio Kp (atm)", value=1.0, min_value=1e-6)
        X_rg = c3.slider("Conversión deseada (X)", 0.01, 0.95, 0.40, 0.01)

        R_g = 0.08206
        CA0_rg = P_rg / (R_g * T_rg)
        Kc_rg = Kp_rg / (R_g * T_rg)
        k2_rg = k1_rg / Kc_rg

        def rA_rg(x):
            ca = CA0_rg * (1.0 - x) / (1.0 + x)
            cb = CA0_rg * (2.0 * x) / (1.0 + x)
            return k1_rg * ca - k2_rg * (cb ** 2)

        Xeq_rg = brentq(rA_rg, 0.0, 0.99999)
        st.info(
            f"**CA0 = {CA0_rg:.5f} kmol/m³** | **Kc = {Kc_rg:.5f} kmol/m³** | **k₂ = {k2_rg:.2f} m³/(kmol·h)** | "
            f"**Conversión al equilibrio Xeq = {Xeq_rg*100:.2f}%**"
        )

        if st.button("Calcular volumen (A ⇌ 2B en fase gas)", type="primary"):
            if X_rg >= Xeq_rg:
                st.error(
                    f"⛔ Limitación termodinámica: la conversión deseada ({X_rg*100:.1f}%) supera o iguala "
                    f"el equilibrio ({Xeq_rg*100:.2f}%). Baja X por debajo de {Xeq_rg:.4f}."
                )
            else:
                V_pfr_m3, _ = quad(lambda x: FA0_rg / rA_rg(x), 0.0, X_rg)
                V_cstr_m3 = (FA0_rg * X_rg) / rA_rg(X_rg)
                V_pfr_L = conv_vol(V_pfr_m3, "m³", "L")
                V_cstr_L = conv_vol(V_cstr_m3, "m³", "L")

                m1, m2, m3 = st.columns(3)
                m1.metric("Conversión al equilibrio (Xeq)", f"{Xeq_rg*100:.2f}%")
                m2.metric(f"Volumen RTFP ({u_vol_out})", f"{conv_vol(V_pfr_L, 'L', u_vol_out):.4f} {u_vol_out}", f"{V_pfr_m3:.4f} m³")
                m3.metric(f"Volumen RTCA ({u_vol_out})", f"{conv_vol(V_cstr_L, 'L', u_vol_out):.4f} {u_vol_out}", f"{V_cstr_m3:.4f} m³")

                with st.expander("🔄 Ver equivalencias de volumen (RTFP y RTCA)"):
                    st.dataframe(pd.DataFrame({
                        "Unidad": [ETIQUETAS_VOLUMEN[u] for u in UNIDADES_VOLUMEN],
                        "RTFP (PFR)": [conv_vol(V_pfr_L, "L", u) for u in UNIDADES_VOLUMEN],
                        "RTCA (CSTR)": [conv_vol(V_cstr_L, "L", u) for u in UNIDADES_VOLUMEN]
                    }).style.format({"RTFP (PFR)": "{:,.4f}", "RTCA (CSTR)": "{:,.4f}"}), use_container_width=True, hide_index=True)

                with st.expander("📖 Ver desarrollo matemático de clase"):
                    st.latex(r"A \underset{k_2}{\overset{k_1}{\rightleftharpoons}} 2B, \qquad K_c = \frac{K_p}{RT} = \frac{k_1}{k_2}")
                    st.latex(r"-r_A = k_1 C_{A0}\left(\frac{1-X}{1+X}\right) - k_2 C_{A0}^2\left(\frac{2X}{1+X}\right)^2")
                    st.latex(r"\text{En el equilibrio } (-r_A = 0): \quad X_{eq} = " + f"{Xeq_rg:.4f}")


# ==============================================================================
# MÓDULO 8: ARREGLOS DE REACTORES (SERIE, PARALELO Y CASCADA DE N RTCA)
# ==============================================================================
elif modulo == MODULOS_ARREGLOS[0]:
    mostrar_encabezado(
        "🔗 Arreglos de Reactores: Serie, Paralelo y Combinados",
        "Descubre por qué conectar reactores en serie mejora la conversión y cómo N tanques agitados se aproximan a un reactor tubular."
    )

    tab_a1, tab_a2 = st.tabs([
        "Comparador de arreglos (volumen total fijo, 1er orden)",
        "Cascada de N RTCA en serie vs 1 RTFP (Polimerización)"
    ])

    # --- TAB A1: COMPARADOR DE ARREGLOS (18 NOV) ---
    with tab_a1:
        st.markdown("""
        <div class="tip-card">
        <b>💡 Ejemplo de clase (18 Nov):</b> Con un volumen total disponible (ej. 5 L) y un flujo <i>Q</i>, comparamos qué arreglo da la mayor conversión final para una reacción de 1er orden (<i>-rA = k·CA</i>). Puedes mezclar libremente unidades de volumen y tiempo.
        </div>
        """, unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        with c1:
            k_a1 = st.number_input("Constante cinética k", value=0.158, min_value=1e-6, format="%.5f")
            u_tk_a1 = st.radio("Unidad de tiempo de k (1/t):", UNIDADES_TIEMPO, index=1, horizontal=True, key="utka1")
        with c2:
            Q_val_a1 = st.number_input("Flujo volumétrico Q", value=500.0, min_value=1e-6)
            u_vq_a1 = st.selectbox("Volumen de Q", UNIDADES_VOLUMEN, index=0, key="uvqa1")
            u_tq_a1 = st.selectbox("Tiempo de Q", UNIDADES_TIEMPO, index=1, key="utqa1")
        with c3:
            V_val_a1 = st.number_input("Volumen total disponible", value=5.0, min_value=1e-6)
            u_vv_a1 = st.selectbox("Unidad de volumen total", UNIDADES_VOLUMEN, index=1, key="uvva1")

        if st.button("Comparar los 5 arreglos", type="primary"):
            # Todo convertido a base consistente: Litros y segundos
            k_s = k_a1 / TIME_TO_S[u_tk_a1]  # 1/s
            Q_L_s = conv_vol(Q_val_a1, u_vq_a1, "L") / TIME_TO_S[u_tq_a1]  # L/s
            V_tot_L = conv_vol(V_val_a1, u_vv_a1, "L")  # L
            V_tot_out = conv_vol(V_tot_L, "L", u_vol_out)

            th_tot_s = V_tot_L / Q_L_s
            th_half_s = (V_tot_L / 2.0) / Q_L_s
            th_par_s = (V_tot_L / 2.0) / (Q_L_s / 2.0)

            th_tot_out = conv_time(th_tot_s, "s", u_tiempo_out)
            th_half_out = conv_time(th_half_s, "s", u_tiempo_out)
            th_par_out = conv_time(th_par_s, "s", u_tiempo_out)

            X_1rtca = 1.0 - 1.0 / (k_s * th_tot_s + 1.0)
            X_2par = 1.0 - 1.0 / (k_s * th_par_s + 1.0)
            X1_ser = 1.0 - 1.0 / (k_s * th_half_s + 1.0)
            X2_ser = 1.0 - 1.0 / ((k_s * th_half_s + 1.0) ** 2)
            X_comb = 1.0 - (1.0 - X1_ser) * np.exp(-k_s * th_half_s)
            X_1rtfp = 1.0 - np.exp(-k_s * th_tot_s)

            df_comp = pd.DataFrame({
                "Configuración": [
                    f"1 RTCA ({V_tot_out:.2f} {u_vol_out})",
                    f"2 RTCA en paralelo ({V_tot_out/2:.2f} {u_vol_out} c/u, Q/2)",
                    f"2 RTCA en serie ({V_tot_out/2:.2f} {u_vol_out} c/u)",
                    f"RTCA ({V_tot_out/2:.2f} {u_vol_out}) + RTFP ({V_tot_out/2:.2f} {u_vol_out})",
                    f"1 RTFP ({V_tot_out:.2f} {u_vol_out})"
                ],
                f"θ por etapa ({u_tiempo_out})": [
                    f"{th_tot_out:.3f}",
                    f"{th_par_out:.3f}",
                    f"{th_half_out:.3f} + {th_half_out:.3f}",
                    f"{th_half_out:.3f} + {th_half_out:.3f}",
                    f"{th_tot_out:.3f}"
                ],
                "Conversión X₁ (%)": [
                    X_1rtca * 100,
                    X_2par * 100,
                    X1_ser * 100,
                    X1_ser * 100,
                    X_1rtfp * 100
                ],
                "Conversión Final (%)": [
                    X_1rtca * 100,
                    X_2par * 100,
                    X2_ser * 100,
                    X_comb * 100,
                    X_1rtfp * 100
                ]
            })

            st.dataframe(
                df_comp.style.format({"Conversión X₁ (%)": "{:.2f}%", "Conversión Final (%)": "{:.2f}%"}),
                use_container_width=True
            )

            mostrar_tabla_equivalencias(vol_L=V_tot_L, tiempo_s=th_tot_s, titulo="🔄 Ver volumen total y θ total en todas las unidades")

            fig, ax = plt.subplots(figsize=(8.8, 4.0))
            colores = [PALETA["coral"], PALETA["naranja"], PALETA["azul"], PALETA["turquesa"], PALETA["menta"]]
            bars = ax.barh(df_comp["Configuración"], df_comp["Conversión Final (%)"], color=colores, edgecolor="white", linewidth=1.2)
            for bar, val in zip(bars, df_comp["Conversión Final (%)"]):
                ax.text(val + 1.0, bar.get_y() + bar.get_height()/2, f"{val:.2f}%", va="center", fontweight="bold", color=PALETA["oscuro"])
            ax.set_xlim(0, 108)
            ax.set_xlabel("Conversión Final (%)")
            ax.set_title("Comparación de Desempeño por Arreglo de Reactores", color=PALETA["oscuro"], fontweight="bold")
            estilizar_ax(ax)
            st.pyplot(fig)

            st.info(
                "🎓 **Conclusión didáctica:** Dividir un RTCA en 2 en paralelo con flujo simétrico da la misma conversión, "
                "pero ponerlos en **serie** aumenta la conversión, combinar con un **RTFP** la mejora aún más, "
                "y un **RTFP único** logra el máximo desempeño para cinéticas de orden positivo."
            )

    # --- TAB A2: CASCADA DE N RTCA EN SERIE VS RTFP (POLIMERIZACIÓN) ---
    with tab_a2:
        st.markdown("""
        <div class="tip-card">
        <b>💡 Ejemplo de clase (Polimerización):</b> Determina el tiempo de residencia total necesario al emplear <i>N</i> reactores RTCA iguales en serie y comprueba que cuando <i>N → ∞</i> el sistema equivale a un RTFP.
        </div>
        """, unsafe_allow_html=True)

        origen_k = st.radio(
            "¿Cómo conoces la constante cinética k (1er orden)?",
            [
                "Calcular k desde un experimento Batch (como en el problema de polimerización)",
                "Ingresar k directamente"
            ]
        )

        if "Batch" in origen_k:
            b1, b2, b3 = st.columns(3)
            X_batch_ref = b1.number_input("Conversión lograda en Batch (0 a 1)", value=0.95, min_value=0.01, max_value=0.999, format="%.3f")
            t_batch_ref = b2.number_input("Tiempo de esa prueba Batch", value=6.0, min_value=0.01)
            u_t_pol_in = b3.radio("Unidad de tiempo:", UNIDADES_TIEMPO, index=2, horizontal=True, key="ut_pol_b")
            k_pol_in = -np.log(1.0 - X_batch_ref) / t_batch_ref
            st.info(f"Constante cinética calculada: **k = -ln(1 - X) / t = {k_pol_in:.6f} {u_t_pol_in}⁻¹**")
        else:
            b1, b2 = st.columns(2)
            k_pol_in = b1.number_input("Constante cinética k", value=0.499289, min_value=1e-6, format="%.6f")
            u_t_pol_in = b2.radio("Unidad de tiempo de k (1/t):", UNIDADES_TIEMPO, index=2, horizontal=True, key="ut_pol_k")

        p1, p2 = st.columns(2)
        X_obj_pol = p1.slider("Conversión objetivo en la serie de reactores (X)", 0.10, 0.99, 0.95, 0.01)
        lista_N_str = p2.text_input("Cantidades de reactores N a comparar (separadas por coma)", value="1, 3, 5, 8, 100, 1000")

        if st.button("Calcular cascada de N RTCA vs RTFP", type="primary"):
            try:
                Ns = sorted(list(set(int(x.strip()) for x in lista_N_str.split(",") if int(x.strip()) >= 1)))
            except ValueError:
                st.error("Ingresa números enteros positivos separados por comas, por ejemplo: 1, 3, 5, 8, 100, 1000.")
                Ns = []

            if Ns:
                th_rtfp_in = -np.log(1.0 - X_obj_pol) / k_pol_in
                th_rtfp_out = conv_time(th_rtfp_in, u_t_pol_in, u_tiempo_out)
                filas_n = []
                for N in Ns:
                    th_i_in = (1.0 / k_pol_in) * ((1.0 / (1.0 - X_obj_pol)) ** (1.0 / N) - 1.0)
                    th_T_in = N * th_i_in
                    filas_n.append({
                        "Configuración": f"{N} RTCA en serie",
                        "N": N,
                        f"θ por reactor ({u_tiempo_out})": conv_time(th_i_in, u_t_pol_in, u_tiempo_out),
                        f"θ total = N·θᵢ ({u_tiempo_out})": conv_time(th_T_in, u_t_pol_in, u_tiempo_out),
                        "Relación respecto a RTFP": th_T_in / th_rtfp_in
                    })
                filas_n.append({
                    "Configuración": "1 RTFP (límite N → ∞)",
                    "N": np.nan,
                    f"θ por reactor ({u_tiempo_out})": th_rtfp_out,
                    f"θ total = N·θᵢ ({u_tiempo_out})": th_rtfp_out,
                    "Relación respecto a RTFP": 1.0
                })

                df_n = pd.DataFrame(filas_n)
                st.dataframe(
                    df_n.style.format({
                        f"θ por reactor ({u_tiempo_out})": "{:.4f}",
                        f"θ total = N·θᵢ ({u_tiempo_out})": "{:.4f}",
                        "Relación respecto a RTFP": "{:.2f}×"
                    }, na_rep="—"),
                    use_container_width=True
                )

                df_plot = df_n.dropna(subset=["N"])
                fig, ax = plt.subplots(figsize=(8.2, 4.0))
                ax.plot(df_plot["N"], df_plot[f"θ total = N·θᵢ ({u_tiempo_out})"], marker="o", markersize=8, linewidth=2.6, color=PALETA["indigo"], label="θ total (N RTCA en serie)")
                ax.axhline(th_rtfp_out, color=PALETA["menta"], linestyle="--", linewidth=2.4, label=f"Límite 1 RTFP = {th_rtfp_out:.3f} {u_tiempo_out}")
                ax.set_xscale("log")
                ax.set_xlabel("Número de reactores RTCA en serie (N, escala log)")
                ax.set_ylabel(f"Tiempo de residencia total θT ({u_tiempo_out})")
                ax.set_title(f"Convergencia de N RTCA en Serie hacia 1 RTFP (X = {X_obj_pol*100:.0f}%)", color=PALETA["oscuro"], fontweight="bold")
                estilizar_ax(ax)
                ax.legend()
                st.pyplot(fig)

                with st.expander("📖 Ver fórmula de N reactores en serie (1er orden)"):
                    st.latex(r"\theta_i = \frac{1}{k}\left[\left(\frac{1}{1 - X}\right)^{1/N} - 1\right], \qquad \theta_T = N\,\theta_i, \qquad \theta_{\text{RTFP}} = \frac{-\ln(1 - X)}{k}")
