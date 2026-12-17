import csv
import glob
import re
from datetime import datetime, timedelta

try:
    import openpyxl
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    OPENPYXL_OK = True
except ImportError:      # sin openpyxl el detalle de cada sismo se guarda como CSV aparte
    OPENPYXL_OK = False
import math
import os
import platform
import subprocess
import sys
import time
import unicodedata
from collections import deque
from functools import lru_cache

import cv2
import numpy as np

VERDE = (153, 211, 52)
AMARILLO = (36, 191, 251)
NARANJA = (60, 146, 251)
ROJO = (68, 68, 239)
GRIS = (175, 163, 156)
BLANCO = (245, 245, 245)
CIAN = (240, 210, 60)
PANEL = (30, 20, 14)

TIPO_DE_LETRA = cv2.FONT_HERSHEY_DUPLEX
SUAVIZADO_BORDES = cv2.LINE_AA
COLORES_DE_NIVELES = (VERDE, AMARILLO, NARANJA, ROJO)

# Camara FIJA: sensibilidad calibrada para movimiento de objetos (px por cuadro).
MOVIMIENTO_MINIMO_PX = 0.35
LIMITE_SISMO_FUERTE_PX = 4.5
LIMITE_TERREMOTO_PX = 12.0

# Parametros anti-falsos positivos (personas caminando u objetos pasando por encima)
FRACCION_MINIMA_DE_ACUERDO = 0.55      # Al menos 55% de las areas o codigos visibles deben moverse juntos
DIFERENCIA_MAXIMA_ENTRE_MOVIMIENTOS_PX = 3.0     # Tolerancia (px) de diferencia entre objetivos para movimiento rigido
CAMBIOS_DE_SENTIDO_MINIMOS = 2       # Cambios de sentido (vaiven) requeridos para confirmar sismo
OBJETIVOS_MINIMOS_MOVIENDOSE = 1       # Areas o codigos minimos que deben moverse juntos
FRACCION_MINIMA_VISIBLE = 0.5      # Fraccion minima de areas o codigos NO tapados para poder evaluar un sismo

# Parametros de oclusion (persona / mano / objeto que tapa un punto)
ERROR_MAXIMO_IDA_Y_VUELTA_PX = 2.0              # Error (px) maximo de flujo ida-y-vuelta; si es mayor ese detalle se descarta
# Barra de intensidad: sigue la ENVOLVENTE del movimiento (no el valor de un solo cuadro)
SEGUNDOS_DE_INTENSIDAD = 0.5      # Ventana (s) para medir la intensidad sostenida del sismo
PERCENTIL_INTENSIDAD = 80       # Ignora picos de un solo cuadro y huecos de un cuadro
SUAVIZADO_SUBIDA_BARRA_S = 0.08         # s: la barra sube rapido...
SUAVIZADO_BAJADA_BARRA_S = 0.25         # s: ...y baja suave
SUAVIZADO_BAJADA_NORMAL_S = 0.10        # s: baja rapido cuando el estado ya volvio a Normal


CARPETA_GRABACIONES = "grabaciones_sismos"
ARCHIVO_REGISTRO_CSV = os.path.join(CARPETA_GRABACIONES, "registro_sismos.csv")
ARCHIVO_REGISTRO_XLSX = os.path.join(CARPETA_GRABACIONES, "registro_sismos.xlsx")   # 1 hoja por sismo
ARCHIVO_REGISTRO_ANTERIOR = os.path.join(CARPETA_GRABACIONES, "registro_sismos_formato_anterior.csv")
ARCHIVO_REGISTRO_PENDIENTE = os.path.join(CARPETA_GRABACIONES, "registro_sismos_pendiente.csv")
# Separador decimal de los CSV. "," para Excel en espanol (Chile, España...), "." si tu Excel usa punto.
SEPARADOR_DECIMAL_CSV = ","

# FPS de la camara (se determinan UNA vez al iniciar y quedan fijos en pantalla)
FPS_COMUNES = (5, 10, 15, 20, 24, 25, 30, 50, 60, 90, 120, 144, 240)

# Area de interes (se dibuja arrastrando con el mouse sobre la camara)
CAMBIO_MINIMO_DE_BRILLO = 20       # Cambio de brillo (0-255) para considerar que un pixel se movio
TAMANO_MINIMO_MANCHA_PX = 150        # Area minima (px) de una mancha en movimiento (ignora ruido)
ESQUINAS_MINIMAS = 3      # Detalles (esquinas) minimos para poder medir un area
FRACCION_ESQUINAS_MOVIENDOSE = 0.15  # Parte de los detalles del area que debe moverse
SEGUNDOS_AVISO_AREA = 0.5     # Mantiene el aviso este tiempo para que no parpadee

# Referencia "quieto": cada area guarda la imagen en reposo y se compara con la imagen actual
LADO_PARCHE_INICIAL = 48             # Lado (px) de la ventana que sigue al punto manual (teclas + / - para cambiarlo)
LADO_PARCHE_MIN, LADO_PARCHE_MAX, PASO_LADO_PARCHE = 16, 128, 8
RADIO_BUSQUEDA_PX = 24               # Cuanto puede moverse el objeto entre dos cuadros y seguir siendo seguido (px)
MARGEN_SEGUIMIENTO_PX = 48           # Cuanto puede salirse la ventana del area dibujada (px): si la camara se sacude, la escena se mueve
PUNTAJE_MINIMO_SEGUIMIENTO = 0.35    # Parecido minimo (0-1) con la imagen quieta (con la camara sacudida la imagen sale borrosa)
PUNTAJE_MINIMO_RECUPERAR = 0.70      # Parecido minimo para recuperar el objeto buscando en toda el area
LADO_MINIMO_AREA_PX = 32             # Lado minimo (px) de un area dibujada con el mouse
DESVIACION_MINIMA_DETALLE = 4.0      # Detalle minimo del recuadro (si es liso no hay nada que medir)
# Precision: tras tomar la imagen quieta se mide el ruido de la camara en reposo y se descarta
SEGUNDOS_CALIBRACION = 1.0           # Tiempo (s) quieto tras colocar el punto para medir el ruido de la camara
SEGUNDOS_VENTANA_AMPLITUD = 0.4      # Ventana (s) donde se mide cuanto se mueve el punto de ida a vuelta
FACTOR_RUIDO = 3.0                   # El movimiento debe superar el ruido medido por este factor
AMPLITUD_MINIMA_PX = 0.5             # Aunque la camara sea muy estable, no se cuenta menos que esto (px)
AMPLITUD_MAXIMA_UMBRAL_PX = 2.0      # Tope del umbral (si el ruido lo supera, se avisa y se pide repetir con C)
FRACCION_BANDA_ESTABLE = 0.6         # El punto dibujado no se mueve mientras la medicion quede dentro de esta banda (fraccion del umbral)
BANDA_MINIMA_PX = 0.5                # Banda minima (px) del punto dibujado

lado_parche = LADO_PARCHE_INICIAL

# Tapado: si algo cubre el punto o la zona (persona, objeto caido) no se cuenta sismo
CAMBIO_MINIMO_TAPADO = 30            # Diferencia de brillo (0-255) contra la imagen quieta para decir que esa parte cambio
FRACCION_VENTANA_TAPADA = 0.25       # Si cambio mas de esta fraccion de la ventana del punto, esta tapado
FRACCION_ZONA_TAPADA = 0.20          # Si cambio mas de esta fraccion de la zona (ya alineada con la camara), esta tapada
SEGUNDOS_PERDIDA_TAPADA = 0.5        # Si el punto no se encuentra durante este tiempo, se considera tapado
SEGUNDOS_AVISO_PULSA_C = 5.0         # Tapada tanto tiempo: se avisa que se puede renovar la referencia con C

# ArUco: filtros contra falsas detecciones (un patron cualquiera de la pared o un reflejo puede parecer un codigo)
CODIGOS_PERMITIDOS = {"4x4": {5}, "5x5": {0, 1, 3, 6}}  # IDs que se usan de verdad; vacio {} = aceptar cualquiera
CUADROS_PARA_CONFIRMAR_CODIGO = 4    # Un codigo debe verse en este numero de cuadros...
SEGUNDOS_PARA_CONFIRMAR_CODIGO = 0.6 # ...dentro de este tiempo para empezar a contar
SEGUNDOS_OLVIDAR_CANDIDATO = 0.5     # Un posible codigo que deja de verse se descarta (no se dibuja ni se mide)
SEGUNDOS_CODIGO_ACTIVO = 0.6         # Un codigo confirmado sigue "visible" aunque falle la deteccion en algunos cuadros; solo es PERDIDO pasado este tiempo
LADO_MINIMO_CODIGO_PX = 14           # Codigos mas pequenos que esto (px por lado) se ignoran
RELACION_MAXIMA_LADOS_CODIGO = 2.0   # Un codigo real es casi cuadrado: lado mayor / lado menor no pasa de esto

# Alguien que pasa por un area no cuenta
ANCHO_ORILLA_PX = 5               # Franja del borde del area que se vigila
PIXELES_ORILLA_PARA_IGNORAR = 30  # Cambio en esa franja que indica que algo entra o sale
SEGUNDOS_IGNORAR_AREA = 1.0       # El area no se mide mientras cruzan y hasta este tiempo despues

# Codigos ArUco
SEGUNDOS_PARA_OLVIDAR_CODIGO = 1.0     # s que se recuerda un codigo que dejo de verse

posicion_acumulada_x = 0.0
posicion_acumulada_y = 0.0

# Detector HOG para identificar personas y no tratarlas como objetos ni sismo
detector_de_personas = cv2.HOGDescriptor()
detector_de_personas.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())


def mezclar_colores(color_a, color_b, proporcion):
    return tuple(int(color_a[i] * (1 - proporcion) + color_b[i] * proporcion) for i in range(3))


def oscurecer_color(color_base, factor):
    return tuple(int(v * factor) for v in color_base)


@lru_cache(maxsize=128)
def mascara_redondeada(alto, ancho, radio):
    radio = max(1, min(radio, alto // 2, ancho // 2))
    mascara = np.zeros((alto, ancho), np.uint8)
    cv2.rectangle(mascara, (radio, 0), (ancho - 1 - radio, alto - 1), 255, -1)
    cv2.rectangle(mascara, (0, radio), (ancho - 1, alto - 1 - radio), 255, -1)
    for centro_x, centro_y in ((radio, radio), (ancho - 1 - radio, radio), (radio, alto - 1 - radio), (ancho - 1 - radio, alto - 1 - radio)):
        cv2.circle(mascara, (centro_x, centro_y), radio, 255, -1, SUAVIZADO_BORDES)
    return (mascara.astype(np.float32) / 255.0)[:, :, None]


@lru_cache(maxsize=128)
def mascara_del_borde(alto, ancho, radio):
    externo = mascara_redondeada(alto, ancho, radio)
    interno = np.zeros_like(externo)
    if alto > 4 and ancho > 4:
        interno[1:-1, 1:-1] = mascara_redondeada(alto - 2, ancho - 2, max(1, radio - 1))
    return np.clip(externo - interno, 0, 1)


def ancho_texto(cadena, escala, grosor=1, espaciado=0):
    if espaciado == 0:
        return cv2.getTextSize(cadena, TIPO_DE_LETRA, escala, grosor)[0][0]
    return sum(cv2.getTextSize(letra, TIPO_DE_LETRA, escala, grosor)[0][0] for letra in cadena) + espaciado * (len(cadena) - 1)


def escribir_texto(imagen, cadena, posicion, escala, color, grosor=1, espaciado=0, ancla="izq", sombra=False):
    x, y = posicion
    ancho_total = ancho_texto(cadena, escala, grosor, espaciado)
    if ancla == "der":
        x -= ancho_total
    elif ancla == "centro":
        x -= ancho_total // 2

    def dibujar(desfase_x, desfase_y, color_trazo, grosor_trazo):
        if espaciado == 0:
            cv2.putText(imagen, cadena, (x + desfase_x, y + desfase_y), TIPO_DE_LETRA, escala, color_trazo, grosor_trazo, SUAVIZADO_BORDES)
        else:
            cursor_x = x + desfase_x
            for letra in cadena:
                cv2.putText(imagen, letra, (cursor_x, y + desfase_y), TIPO_DE_LETRA, escala, color_trazo, grosor_trazo, SUAVIZADO_BORDES)
                cursor_x += cv2.getTextSize(letra, TIPO_DE_LETRA, escala, grosor)[0][0] + espaciado

    if sombra:
        dibujar(1, 2, (10, 10, 10), grosor)
    dibujar(0, 0, color, grosor)
    return ancho_total


def dibujar_barra(imagen, x, y, ancho, alto, color):
    radio = alto // 2
    if ancho <= alto:
        cv2.circle(imagen, (x + radio, y + radio), radio, color, -1, SUAVIZADO_BORDES)
        return
    cv2.rectangle(imagen, (x + radio, y), (x + ancho - radio - 1, y + alto - 1), color, -1)
    cv2.circle(imagen, (x + radio, y + radio), radio, color, -1, SUAVIZADO_BORDES)
    cv2.circle(imagen, (x + ancho - radio - 1, y + radio), radio, color, -1, SUAVIZADO_BORDES)


limite_fuerte_actual = LIMITE_SISMO_FUERTE_PX
limite_terremoto_actual = LIMITE_TERREMOTO_PX


def calcular_limites_de_nivel(ancho_imagen, fps):
    """Umbrales (px/cuadro) de 'fuerte' y 'terremoto' que de verdad usa la clasificacion segun resolucion y fps."""
    factor = float(max(1, ancho_imagen)) / (max(1.0, float(fps)) * 100.0)
    return min(LIMITE_SISMO_FUERTE_PX, 8.0 * factor), min(LIMITE_TERREMOTO_PX, 22.0 * factor)


def actualizar_limites_barra(ancho_imagen, fps):
    """Alinea los segmentos de la barra con los niveles reales (antes la barra podia mostrar 'naranja' con TERREMOTO)."""
    global limite_fuerte_actual, limite_terremoto_actual
    limite_fuerte_actual, limite_terremoto_actual = calcular_limites_de_nivel(ancho_imagen, fps)


def posicion_en_barra_nivel(intensidad):
    """0-1: sin movimiento | 1-2: leve | 2-3: fuerte | 3-4: terremoto."""
    minimo = MOVIMIENTO_MINIMO_PX
    if intensidad <= 0.0:
        return 0.0
    if intensidad < minimo:
        return intensidad / minimo
    if intensidad < limite_fuerte_actual:
        return 1.0 + math.sqrt((intensidad - minimo) / max(0.01, limite_fuerte_actual - minimo))
    if intensidad < limite_terremoto_actual:
        return 2.0 + (intensidad - limite_fuerte_actual) / max(0.01, limite_terremoto_actual - limite_fuerte_actual)
    return min(4.0, 3.0 + (intensidad - limite_terremoto_actual) / 9.0)


def calcular_intensidad_sostenida(intensidades):
    """Intensidad sostenida del movimiento: percentil de los ultimos cuadros (robusto a picos y huecos)."""
    if len(intensidades) == 0:
        return 0.0
    return float(np.percentile(np.fromiter(intensidades, dtype=float), PERCENTIL_INTENSIDAD))


@lru_cache(maxsize=4)
def mascara_vineta(alto, ancho):
    filas, columnas = np.mgrid[0:alto, 0:ancho].astype(np.float32)
    distancia = np.sqrt(((columnas - ancho / 2) / (ancho / 2)) ** 2 + ((filas - alto / 2) / (alto / 2)) ** 2)
    mascara = np.clip((distancia - 0.50) / 0.90, 0, 1) ** 1.5
    return (mascara * 255).astype(np.uint8)


def dibujar_borde_de_alerta(imagen_camara, color, fuerza):
    alto, ancho = imagen_camara.shape[:2]
    mascara = cv2.convertScaleAbs(mascara_vineta(alto, ancho), alpha=fuerza)
    inversa = cv2.cvtColor(255 - mascara, cv2.COLOR_GRAY2BGR)
    oscurecida = cv2.multiply(imagen_camara, inversa, scale=1 / 255.0)
    tinte = cv2.merge([cv2.convertScaleAbs(mascara, alpha=canal / 255.0) for canal in color])
    imagen_camara[:] = cv2.add(oscurecida, tinte)


# =============================================================================
#  DETECCION DE LA CAMARA EN USO
# =============================================================================
def quitar_tildes(cadena):
    """El texto de OpenCV (Hershey) no soporta tildes ni enie: se normaliza a ASCII."""
    return unicodedata.normalize("NFKD", str(cadena)).encode("ascii", "ignore").decode("ascii").strip()


def ejecutar_comando(comando, timeout=8):
    try:
        resultado = subprocess.run(comando, capture_output=True, text=True, timeout=timeout, errors="ignore")
        return resultado.stdout
    except Exception:
        return ""


def detectar_nombre_camara(indice):
    try:
        from pygrabber.dshow_graph import FilterGraph
        nombres = FilterGraph().get_input_devices()
        if 0 <= indice < len(nombres):
            return quitar_tildes(nombres[indice]), True
    except Exception:
        pass

    try:
        from cv2_enumerate_cameras import enumerate_cameras
        for camara_hallada in enumerate_cameras():
            if camara_hallada.index % 100 == indice:
                return quitar_tildes(camara_hallada.name), True
    except Exception:
        pass

    sistema = platform.system()
    if sistema == "Linux":
        try:
            with open(f"/sys/class/video4linux/video{indice}/name", encoding="utf-8", errors="ignore") as archivo:
                nombre = quitar_tildes(archivo.read())
                if nombre:
                    return nombre, True
        except Exception:
            pass
    elif sistema == "Windows":
        salida = ejecutar_comando([
            "powershell", "-NoProfile", "-Command",
            "Get-PnpDevice -Class Camera,Image -Status OK | Select-Object -ExpandProperty FriendlyName",
        ])
        nombres = [quitar_tildes(linea) for linea in salida.splitlines() if linea.strip()]
        if nombres:
            return nombres[min(indice, len(nombres) - 1)], len(nombres) == 1
    elif sistema == "Darwin":
        salida = ejecutar_comando(["system_profiler", "SPCameraDataType"])
        nombres = [quitar_tildes(linea.strip().rstrip(":")) for linea in salida.splitlines()
                   if linea.startswith("    ") and not linea.startswith("     ") and linea.strip().endswith(":")]
        if nombres:
            return nombres[min(indice, len(nombres) - 1)], len(nombres) == 1

    return None, False


def leer_propiedad_camara(camara, propiedad):
    try:
        valor = camara.get(propiedad)
    except Exception:
        return None
    if valor is None or math.isnan(valor) or valor == -1.0:
        return None
    return float(valor)


def nombre_formato_video(valor):
    if valor is None or int(valor) <= 0:
        return "N/D"
    numero = int(valor)
    letras = "".join(chr((numero >> (8 * i)) & 0xFF) for i in range(4))
    return letras.strip().upper() if letras.isprintable() and letras.strip() else "N/D"


def calcular_relacion_aspecto(ancho, alto):
    conocidas = ((16, 9, "16:9"), (4, 3, "4:3"), (16, 10, "16:10"), (3, 2, "3:2"),
                 (5, 4, "5:4"), (21, 9, "21:9"), (1, 1, "1:1"))
    proporcion = ancho / float(alto)
    for lado_a, lado_b, nombre in conocidas:
        if abs(proporcion - lado_a / lado_b) < 0.02:
            return nombre
    return f"{proporcion:.2f}:1"


def formatear_numero(valor):
    if valor is None:
        return "N/D"
    return f"{valor:.2f}".rstrip("0").rstrip(".") or "0"


def obtener_info_camara(camara, indice, controlador, ancho, alto, fps_informado):
    nombre, exacto = detectar_nombre_camara(indice)

    formato = nombre_formato_video(leer_propiedad_camara(camara, cv2.CAP_PROP_FOURCC))

    autoenfoque = leer_propiedad_camara(camara, cv2.CAP_PROP_AUTOFOCUS)
    enfoque = "N/D" if autoenfoque is None else ("AUTO" if autoenfoque >= 1 else "MANUAL")

    temperatura_color = leer_propiedad_camara(camara, cv2.CAP_PROP_WB_TEMPERATURE)
    balance_automatico = leer_propiedad_camara(camara, cv2.CAP_PROP_AUTO_WB)
    if temperatura_color and temperatura_color > 0:
        balance = f"{temperatura_color:.0f} K"
    elif balance_automatico and balance_automatico >= 1:
        balance = "AUTO"
    else:
        balance = "N/D"

    propiedades = [
        ("RESOLUCION", f"{ancho} x {alto}"),
        ("RELACION", calcular_relacion_aspecto(ancho, alto)),
        ("MEGAPIXELES", f"{ancho * alto / 1e6:.2f} MP"),
        ("FORMATO (FOURCC)", formato),
        ("BRILLO", formatear_numero(leer_propiedad_camara(camara, cv2.CAP_PROP_BRIGHTNESS))),
        ("CONTRASTE", formatear_numero(leer_propiedad_camara(camara, cv2.CAP_PROP_CONTRAST))),
        ("SATURACION", formatear_numero(leer_propiedad_camara(camara, cv2.CAP_PROP_SATURATION))),
        ("EXPOSICION", formatear_numero(leer_propiedad_camara(camara, cv2.CAP_PROP_EXPOSURE))),
        ("ENFOQUE", enfoque),
        ("BALANCE BLANCOS", balance),
    ]
    return {
        "nombre": nombre or "CAMARA GENERICA",
        "nombre_detectado": nombre is not None,
        "nombre_exacto": exacto,
        "indice": indice,
        "backend": quitar_tildes(controlador) or "?",
        "ancho": ancho,
        "alto": alto,
        "fps_nominal": fps_informado,
        "propiedades": propiedades,
    }


def imprimir_info_camara(info):
    print("=" * 52)
    print(f" CAMARA EN USO: {info['nombre']}  (indice {info['indice']}, backend {info['backend']})")
    if not info["nombre_detectado"]:
        print(" (No se pudo leer el nombre. Instala: pip install pygrabber  o  pip install cv2-enumerate-cameras)")
    elif not info["nombre_exacto"]:
        print(" (Nombre estimado: hay varias camaras y el sistema no confirma cual es el indice)")
    nominal = f"{info['fps_nominal']:.0f} Hz" if info["fps_nominal"] > 0 else "N/D"
    print(f" FPS nominal: {nominal}")
    for etiqueta, valor in info["propiedades"]:
        print(f"   {etiqueta:<18} {valor}")
    print("=" * 52)


# =============================================================================
#  INTERFAZ  (ventana "Monitor Sismico")
# =============================================================================
ANCHO_PANEL, ALTO_PANEL = 1200, 700
MARGEN, SEPARACION = 24, 16

CUADRO_ESTADO = (MARGEN, 96, 640, 176)
CUADRO_EJE_X = (MARGEN, 288, 312, 100)
CUADRO_EJE_Y = (MARGEN + 328, 288, 312, 100)
CUADRO_TRAYECTORIA = (MARGEN, 404, 312, 256)
CUADRO_EVENTO = (MARGEN + 328, 404, 312, 256)
CUADRO_CAMARA = (680, 96, 496, 340)
CUADRO_INTENSIDAD = (680, 452, 496, 208)
CUADRO_RELOJ = (ANCHO_PANEL - MARGEN - 170, MARGEN, 170, 56)

FONDO_ARRIBA = (46, 31, 21)
FONDO_ABAJO = (15, 10, 7)
COLOR_TARJETA = (44, 31, 23)
COLOR_TARJETA_OSCURA = (31, 21, 15)
COLOR_BORDE_TARJETA = (88, 70, 55)
GRIS_TENUE = (122, 110, 102)

BARRA_NIVEL_X, BARRA_NIVEL_Y, BARRA_NIVEL_ALTO, BARRA_NIVEL_HUECO = CUADRO_ESTADO[0] + 28, CUADRO_ESTADO[1] + CUADRO_ESTADO[3] - 58, 12, 6
BARRA_NIVEL_ANCHO = CUADRO_ESTADO[2] - 56
ANCHO_TRAMO_BARRA = (BARRA_NIVEL_ANCHO - 3 * BARRA_NIVEL_HUECO) // 4
GRAFICO_TRAYECTORIA = (CUADRO_TRAYECTORIA[0] + 20, CUADRO_TRAYECTORIA[1] + 48, CUADRO_TRAYECTORIA[2] - 40, CUADRO_TRAYECTORIA[3] - 48 - 20)
GRAFICO_INTENSIDAD = (CUADRO_INTENSIDAD[0] + 24, CUADRO_INTENSIDAD[1] + 46, CUADRO_INTENSIDAD[2] - 48, CUADRO_INTENSIDAD[3] - 46 - 22)


def crear_fondo(alto, ancho):
    degradado_vertical = np.linspace(0, 1, alto, dtype=np.float32)[:, None, None]
    degradado_horizontal = np.linspace(0, 1, ancho, dtype=np.float32)[None, :, None]
    fondo = np.array(FONDO_ARRIBA, np.float32) * (1 - degradado_vertical) + np.array(FONDO_ABAJO, np.float32) * degradado_vertical
    fondo = fondo * (1 - 0.30 * np.abs(degradado_horizontal - 0.5) * 2)
    fondo = np.clip(fondo, 0, 255).astype(np.uint8)
    puntitos = fondo[14::28, 14::28].astype(np.int16) + 9
    fondo[14::28, 14::28] = np.clip(puntitos, 0, 255).astype(np.uint8)
    return fondo


def dibujar_tarjeta(imagen, x, y, ancho, alto, radio=16, relleno=COLOR_TARJETA, borde=COLOR_BORDE_TARJETA, opacidad=0.93, brillo=0.07):
    alto_lienzo, ancho_lienzo = imagen.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(ancho_lienzo, x + ancho), min(alto_lienzo, y + alto)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return
    ancho, alto = x1 - x0, y1 - y0
    recorte = imagen[y0:y1, x0:x1]
    mascara = mascara_redondeada(alto, ancho, radio) * opacidad
    degradado = np.linspace(1.0 + brillo, 1.0 - brillo, alto, dtype=np.float32)[:, None, None]
    color_relleno = np.array(relleno, np.float32)[None, None, :] * degradado
    mezcla = recorte.astype(np.float32) * (1 - mascara) + color_relleno * mascara
    mascara_orilla = mascara_del_borde(alto, ancho, radio)
    mezcla = mezcla * (1 - mascara_orilla) + np.array(borde, np.float32) * mascara_orilla
    recorte[:] = np.clip(mezcla, 0, 255).astype(np.uint8)


def dibujar_titulo_tarjeta(imagen, x, y, titulo, acento=CIAN):
    cv2.rectangle(imagen, (x + 20, y + 17), (x + 23, y + 30), acento, -1)
    escribir_texto(imagen, titulo, (x + 33, y + 29), 0.40, GRIS, 1, espaciado=2)


def recortar_texto(cadena, escala, ancho_maximo, grosor=1):
    if ancho_texto(cadena, escala, grosor) <= ancho_maximo:
        return cadena
    while len(cadena) > 1 and ancho_texto(cadena + "...", escala, grosor) > ancho_maximo:
        cadena = cadena[:-1]
    return cadena.rstrip() + "..."


def dibujar_etiqueta(imagen, x, y, cadena, color, alto=26, ancla="izq", punto=True, pulso=1.0, escala=0.36):
    ancho_del_texto = ancho_texto(cadena, escala, 1, 1)
    ancho = ancho_del_texto + 28 + (16 if punto else 0)
    ancho = ((ancho + 7) // 8) * 8
    if ancla == "der":
        x -= ancho
    dibujar_tarjeta(imagen, x, y, ancho, alto, alto // 2, relleno=mezclar_colores(COLOR_TARJETA_OSCURA, color, 0.24),
            borde=mezclar_colores(COLOR_TARJETA_OSCURA, color, 0.70), opacidad=0.97, brillo=0.0)
    texto_x = x + 14
    if punto:
        cv2.circle(imagen, (texto_x + 4, y + alto // 2), 4, mezclar_colores(oscurecer_color(color, 0.45), color, pulso), -1, SUAVIZADO_BORDES)
        texto_x += 16
    escribir_texto(imagen, cadena, (texto_x, y + alto // 2 + 4), escala, BLANCO, 1, espaciado=1)
    return ancho


def dibujar_logo(imagen, centro_x, centro_y, radio, color):
    cv2.circle(imagen, (centro_x, centro_y), radio, mezclar_colores(FONDO_ABAJO, color, 0.14), -1, SUAVIZADO_BORDES)
    cv2.circle(imagen, (centro_x, centro_y), radio, mezclar_colores(FONDO_ABAJO, color, 0.75), 2, SUAVIZADO_BORDES)
    puntos = ((-0.68, 0.0), (-0.38, 0.0), (-0.22, -0.55), (0.0, 0.62), (0.20, -0.38), (0.36, 0.0), (0.68, 0.0))
    linea = np.array([(int(centro_x + punto_x * radio), int(centro_y + punto_y * radio * 0.9)) for punto_x, punto_y in puntos], np.int32)
    cv2.polylines(imagen, [linea], False, color, 2, SUAVIZADO_BORDES)


def dibujar_icono_camara(imagen, x, y, ancho, alto, color):
    color_fondo = mezclar_colores(COLOR_TARJETA, color, 0.14)
    cv2.rectangle(imagen, (x + 2, y + 6), (x + ancho, y + alto), color_fondo, -1, SUAVIZADO_BORDES)
    cv2.rectangle(imagen, (x + 2, y + 6), (x + ancho, y + alto), mezclar_colores(COLOR_TARJETA, color, 0.85), 2, SUAVIZADO_BORDES)
    cv2.rectangle(imagen, (x + ancho // 2 - 7, y + 1), (x + ancho // 2 + 7, y + 6), mezclar_colores(COLOR_TARJETA, color, 0.85), -1, SUAVIZADO_BORDES)
    cv2.circle(imagen, (x + ancho // 2 + 1, y + 6 + (alto - 6) // 2), (alto - 6) // 3 + 2, mezclar_colores(COLOR_TARJETA, color, 0.85), 2, SUAVIZADO_BORDES)
    cv2.circle(imagen, (x + ancho // 2 + 1, y + 6 + (alto - 6) // 2), 3, color, -1, SUAVIZADO_BORDES)


def dibujar_flecha(imagen, centro_x, centro_y, radio, direccion, color):
    cv2.circle(imagen, (centro_x, centro_y), radio, mezclar_colores(COLOR_TARJETA, color, 0.16), -1, SUAVIZADO_BORDES)
    cv2.circle(imagen, (centro_x, centro_y), radio, mezclar_colores(COLOR_TARJETA, color, 0.75), 1, SUAVIZADO_BORDES)
    if direccion == "cero":
        cv2.circle(imagen, (centro_x, centro_y), 3, color, -1, SUAVIZADO_BORDES)
        return
    vector = {"der": (1, 0), "izq": (-1, 0), "arr": (0, -1), "abj": (0, 1)}[direccion]
    largo = int(radio * 0.55)
    cv2.arrowedLine(imagen, (centro_x - vector[0] * largo, centro_y - vector[1] * largo), (centro_x + vector[0] * largo, centro_y + vector[1] * largo),
                    color, 2, SUAVIZADO_BORDES, tipLength=0.55)


def construir_fondo_panel(datos):
    imagen = crear_fondo(ALTO_PANEL, ANCHO_PANEL).copy()

    dibujar_logo(imagen, MARGEN + 28, MARGEN + 28, 25, CIAN)
    escribir_texto(imagen, "MONITOR SISMICO", (MARGEN + 70, MARGEN + 27), 0.92, BLANCO, 1, espaciado=3, sombra=True)
    escribir_texto(imagen, "CAMARA FIJA  |  SOLO OBJETOS (SIN PERSONAS)", (MARGEN + 71, MARGEN + 48), 0.36, GRIS, 1, espaciado=2)

    for recuadro in (CUADRO_RELOJ, CUADRO_ESTADO, CUADRO_EJE_X, CUADRO_EJE_Y, CUADRO_TRAYECTORIA, CUADRO_EVENTO, CUADRO_CAMARA, CUADRO_INTENSIDAD):
        dibujar_tarjeta(imagen, *recuadro, radio=14 if recuadro is CUADRO_RELOJ else 18)

    x, y, ancho, alto = CUADRO_ESTADO
    dibujar_titulo_tarjeta(imagen, x, y, "NIVEL DE ACTIVIDAD")
    for i, color_nivel in enumerate(COLORES_DE_NIVELES):
        tramo_x = BARRA_NIVEL_X + i * (ANCHO_TRAMO_BARRA + BARRA_NIVEL_HUECO)
        dibujar_barra(imagen, tramo_x, BARRA_NIVEL_Y, ANCHO_TRAMO_BARRA, BARRA_NIVEL_ALTO, mezclar_colores(COLOR_TARJETA, color_nivel, 0.26))
        escribir_texto(imagen, ("ESTABLE", "LEVE", "FUERTE", "TERREMOTO")[i], (tramo_x + ANCHO_TRAMO_BARRA // 2, BARRA_NIVEL_Y + BARRA_NIVEL_ALTO + 19),
              0.33, mezclar_colores(GRIS_TENUE, color_nivel, 0.45), 1, espaciado=1, ancla="centro")
    escribir_texto(imagen, "0", (BARRA_NIVEL_X, BARRA_NIVEL_Y - 8), 0.34, GRIS_TENUE, 1)
    for i, etiqueta in enumerate((f"{MOVIMIENTO_MINIMO_PX:g}", f"{limite_fuerte_actual:.1f}", f"{limite_terremoto_actual:.1f}"), start=1):
        escribir_texto(imagen, etiqueta, (BARRA_NIVEL_X + i * (ANCHO_TRAMO_BARRA + BARRA_NIVEL_HUECO) - BARRA_NIVEL_HUECO // 2, BARRA_NIVEL_Y - 8), 0.34, GRIS_TENUE, 1,
              ancla="centro")

    dibujar_titulo_tarjeta(imagen, CUADRO_EJE_X[0], CUADRO_EJE_X[1], "EJE X   IZQUIERDA / DERECHA")
    dibujar_titulo_tarjeta(imagen, CUADRO_EJE_Y[0], CUADRO_EJE_Y[1], "EJE Y   ABAJO / ARRIBA")

    dibujar_titulo_tarjeta(imagen, CUADRO_TRAYECTORIA[0], CUADRO_TRAYECTORIA[1], "TRAYECTORIA (X, Y)")
    tray_x, tray_y, tray_ancho, tray_alto = GRAFICO_TRAYECTORIA
    centro_x, centro_y = tray_x + tray_ancho // 2, tray_y + tray_alto // 2
    cv2.rectangle(imagen, (tray_x, tray_y), (tray_x + tray_ancho, tray_y + tray_alto), mezclar_colores(COLOR_TARJETA, GRIS, 0.22), 1, SUAVIZADO_BORDES)
    cv2.line(imagen, (tray_x, centro_y), (tray_x + tray_ancho, centro_y), mezclar_colores(COLOR_TARJETA, GRIS, 0.32), 1, SUAVIZADO_BORDES)
    cv2.line(imagen, (centro_x, tray_y), (centro_x, tray_y + tray_alto), mezclar_colores(COLOR_TARJETA, GRIS, 0.32), 1, SUAVIZADO_BORDES)
    radio_maximo = min(tray_ancho, tray_alto) // 2
    cv2.circle(imagen, (centro_x, centro_y), radio_maximo // 2, mezclar_colores(COLOR_TARJETA, GRIS, 0.2), 1, SUAVIZADO_BORDES)
    cv2.circle(imagen, (centro_x, centro_y), radio_maximo, mezclar_colores(COLOR_TARJETA, GRIS, 0.2), 1, SUAVIZADO_BORDES)
    escribir_texto(imagen, "+X", (tray_x + tray_ancho - 6, centro_y - 6), 0.34, GRIS, 1, ancla="der")
    escribir_texto(imagen, "+Y", (centro_x + 6, tray_y + 13), 0.34, GRIS, 1)
    escribir_texto(imagen, "ORIGEN (0,0)", (tray_x + 6, tray_y + tray_alto - 6), 0.32, GRIS_TENUE, 1, espaciado=1)

    x, y, ancho, alto = CUADRO_EVENTO
    dibujar_titulo_tarjeta(imagen, x, y, "EVENTO Y REGISTRO")
    ancho_casilla = (ancho - 40 - 12) // 2
    for numero, etiqueta in enumerate(("IZQUIERDA (-X)", "DERECHA (+X)", "ABAJO (-Y)", "ARRIBA (+Y)")):
        casilla_x = x + 20 + (numero % 2) * (ancho_casilla + 12)
        casilla_y = y + 82 + (numero // 2) * 64
        dibujar_tarjeta(imagen, casilla_x, casilla_y, ancho_casilla, 52, 12, relleno=COLOR_TARJETA_OSCURA, borde=mezclar_colores(COLOR_BORDE_TARJETA, COLOR_TARJETA, 0.4),
                opacidad=1.0, brillo=0.0)
        escribir_texto(imagen, etiqueta, (casilla_x + 12, casilla_y + 19), 0.32, GRIS, 1, espaciado=1)
    cv2.line(imagen, (x + 20, y + 208), (x + ancho - 20, y + 208), mezclar_colores(COLOR_TARJETA, GRIS, 0.22), 1, SUAVIZADO_BORDES)
    escribir_texto(imagen, "OBJETIVOS SEGUIDOS", (x + 20, y + 229), 0.36, GRIS, 1, espaciado=1)
    escribir_texto(imagen, "EVENTOS REGISTRADOS", (x + 20, y + 248), 0.36, GRIS, 1, espaciado=1)

    x, y, ancho, alto = CUADRO_CAMARA
    dibujar_titulo_tarjeta(imagen, x, y, "CAMARA EN USO")
    dibujar_etiqueta(imagen, x + ancho - 20, y + 14, "ACTIVA", VERDE, ancla="der", punto=False)
    dibujar_icono_camara(imagen, x + 22, y + 44, 46, 34, CIAN)
    nombre = recortar_texto(datos["nombre"].upper(), 0.62, 262)
    escribir_texto(imagen, nombre, (x + 86, y + 62), 0.62, BLANCO, 1)
    subtitulo = f"INDICE #{datos['indice']}   |   BACKEND {datos['backend'].upper()}"
    if not datos["nombre_detectado"]:
        subtitulo += "   |   NOMBRE N/D"
    escribir_texto(imagen, subtitulo, (x + 86, y + 84), 0.34, GRIS, 1, espaciado=1)
    dibujar_barra(imagen, x + 22, y + 98, ancho - 44, 8, mezclar_colores(COLOR_TARJETA, GRIS, 0.20))
    fps_texto = str(datos["fps_fijo"]) if datos["fps_fijo"] else "N/D"
    escribir_texto(imagen, fps_texto, (x + ancho - 22, y + 72), 1.2, VERDE, 2, ancla="der", sombra=True)
    escribir_texto(imagen, "FPS  /  Hz", (x + ancho - 22, y + 92), 0.36, GRIS, 1, espaciado=1, ancla="der")
    dibujar_barra(imagen, x + 22, y + 98, ancho - 44, 8, VERDE)
    origen = "SEGUN CONTROLADOR" if datos["fps_nominal"] > 0 else "CALCULADO AL INICIO"
    escribir_texto(imagen, origen, (x + 22, y + 124), 0.34, GRIS, 1, espaciado=1)
    escribir_texto(imagen, f"MEDIDOS AL INICIO: {datos['fps_inicio']:.1f}", (x + ancho - 22, y + 124), 0.34, GRIS, 1,
          espaciado=1, ancla="der")
    cv2.line(imagen, (x + 22, y + 136), (x + ancho - 22, y + 136), mezclar_colores(COLOR_TARJETA, GRIS, 0.22), 1, SUAVIZADO_BORDES)
    ancho_columna = (ancho - 44) // 2
    for i, (etiqueta, valor) in enumerate(datos["propiedades"]):
        dato_x = x + 22 + (i % 2) * ancho_columna
        dato_y = y + 160 + (i // 2) * 34
        escribir_texto(imagen, etiqueta, (dato_x, dato_y), 0.32, GRIS_TENUE, 1, espaciado=1)
        sin_dato = valor == "N/D"
        escribir_texto(imagen, valor, (dato_x, dato_y + 17), 0.52, GRIS_TENUE if sin_dato else BLANCO, 1)
    cv2.line(imagen, (x + 22 + ancho_columna - 12, y + 148), (x + 22 + ancho_columna - 12, y + alto - 18), mezclar_colores(COLOR_TARJETA, GRIS, 0.14), 1, SUAVIZADO_BORDES)

    x, y, ancho, alto = CUADRO_INTENSIDAD
    dibujar_titulo_tarjeta(imagen, x, y, "INTENSIDAD DE MOVIMIENTO  (px / cuadro)")
    inten_x, inten_y, inten_ancho, inten_alto = GRAFICO_INTENSIDAD
    alto_tramo = inten_alto / 4.0
    for i, color_nivel in enumerate(COLORES_DE_NIVELES):
        borde_superior, borde_inferior = int(inten_y + inten_alto - (i + 1) * alto_tramo), int(inten_y + inten_alto - i * alto_tramo)
        cv2.rectangle(imagen, (inten_x, borde_superior), (inten_x + inten_ancho, borde_inferior), mezclar_colores(COLOR_TARJETA, color_nivel, 0.13), -1)
        cv2.line(imagen, (inten_x, borde_superior), (inten_x + inten_ancho, borde_superior), mezclar_colores(COLOR_TARJETA, color_nivel, 0.38), 1, SUAVIZADO_BORDES)
    for i, etiqueta in enumerate((f"{MOVIMIENTO_MINIMO_PX:g}", f"{limite_fuerte_actual:.1f}", f"{limite_terremoto_actual:.1f}"), start=1):
        escribir_texto(imagen, etiqueta, (inten_x + inten_ancho - 6, int(inten_y + inten_alto - i * alto_tramo) - 5), 0.33, GRIS, 1, ancla="der")

    escribir_texto(imagen, "CAMARA:  M MODO  |  ARRASTRAR = AREA   CLIC = PUNTO   CLIC DER = QUITAR  |  C NUEVA REFERENCIA   +/- VENTANA   Z BORRAR   R RESET   Q SALIR",
          (MARGEN, ALTO_PANEL - 16), 0.36, GRIS_TENUE, 1, espaciado=1)
    return imagen


def dibujar_tarjeta_eje(imagen, recuadro, valor, color, nombres, direcciones):
    x, y, ancho, alto = recuadro
    if valor > 0.25:
        direccion, etiqueta = direcciones[1], nombres[1]
    elif valor < -0.25:
        direccion, etiqueta = direcciones[0], nombres[0]
    else:
        direccion, etiqueta = "cero", "CENTRO"
    ancho_numero = escribir_texto(imagen, f"{valor:+.2f}", (x + 24, y + 78), 1.3, color, 2, sombra=True)
    escribir_texto(imagen, "px", (x + 24 + ancho_numero + 8, y + 78), 0.5, GRIS, 1)
    dibujar_flecha(imagen, x + ancho - 52, y + 56, 24, direccion, color)
    escribir_texto(imagen, etiqueta, (x + ancho - 52, y + 94), 0.34, GRIS, 1, espaciado=1, ancla="centro")


def dibujar_panel(
    imagen, trayectoria, historial, estado, nivel, color, posicion_barra_nivel, momento, posicion_x, posicion_y, intensidad,
    datos, cantidad_objetivos, grabando, segundos_grabando, picos, total_sismos
):
    pulso = 0.5 + 0.5 * math.sin(momento * 2 * math.pi * (1.6 if nivel == 3 else 0.8))

    reloj_x, reloj_y, reloj_ancho, reloj_alto = CUADRO_RELOJ
    escribir_texto(imagen, time.strftime("%H:%M:%S"), (reloj_x + reloj_ancho // 2, reloj_y + 29), 0.82, BLANCO, 1, ancla="centro")
    escribir_texto(imagen, time.strftime("%d/%m/%Y"), (reloj_x + reloj_ancho // 2, reloj_y + 47), 0.36, GRIS, 1, espaciado=1, ancla="centro")
    if grabando:
        minutos, segundos = int(segundos_grabando) // 60, int(segundos_grabando) % 60
        dibujar_etiqueta(imagen, reloj_x - 12, MARGEN + 15, f"REC  {minutos:02d}:{segundos:02d}", ROJO, ancla="der", pulso=pulso)
    else:
        dibujar_etiqueta(imagen, reloj_x - 12, MARGEN + 15, "MONITOREANDO", VERDE, ancla="der", pulso=pulso)

    if nivel == 3:
        caja_ancho, caja_alto = 340, 40
        dibujar_tarjeta(imagen, 450, MARGEN + 8, caja_ancho, caja_alto, caja_alto // 2, relleno=mezclar_colores(COLOR_TARJETA_OSCURA, ROJO, 0.55 + 0.35 * pulso),
                borde=ROJO, opacidad=0.95, brillo=0.0)
        escribir_texto(imagen, "ALERTA: TERREMOTO", (450 + caja_ancho // 2, MARGEN + 8 + caja_alto // 2 + 7), 0.78, BLANCO, 2,
              ancla="centro", sombra=True)

    x, y, ancho, alto = CUADRO_ESTADO
    nombre, _, subtitulo = estado.partition(" - ")
    nombre = nombre.upper()
    if not subtitulo and nivel == 0:
        subtitulo = "SIN MOVIMIENTO DE OBJETOS"
    luz_x, luz_y = x + 44, y + 64
    cv2.circle(imagen, (luz_x, luz_y), 11 + int(7 * pulso), oscurecer_color(color, 0.25 + 0.5 * (1 - pulso)), 1, SUAVIZADO_BORDES)
    cv2.circle(imagen, (luz_x, luz_y), 9, color, -1, SUAVIZADO_BORDES)
    escribir_texto(imagen, nombre, (x + 74, y + 74), 1.1, BLANCO, 2, sombra=True)
    if subtitulo:
        escribir_texto(imagen, subtitulo, (x + 75, y + 97), 0.38, mezclar_colores(BLANCO, color, 0.40), 1, espaciado=2)
    escribir_texto(imagen, "INTENSIDAD  (px / cuadro)", (x + ancho - 28, y + 50), 0.34, GRIS, 1, espaciado=1, ancla="der")
    escribir_texto(imagen, f"{intensidad:.2f}", (x + ancho - 28, y + 88), 1.4, color, 2, ancla="der", sombra=True)

    for i, color_nivel in enumerate(COLORES_DE_NIVELES):
        if posicion_barra_nivel > i:
            tramo_x = BARRA_NIVEL_X + i * (ANCHO_TRAMO_BARRA + BARRA_NIVEL_HUECO)
            dibujar_barra(imagen, tramo_x, BARRA_NIVEL_Y, max(BARRA_NIVEL_ALTO, int(ANCHO_TRAMO_BARRA * min(1.0, posicion_barra_nivel - i))), BARRA_NIVEL_ALTO, color_nivel)
    i = min(int(posicion_barra_nivel), 3)
    fraccion = 1.0 if posicion_barra_nivel >= 4 else posicion_barra_nivel - i
    marca_x = BARRA_NIVEL_X + i * (ANCHO_TRAMO_BARRA + BARRA_NIVEL_HUECO) + int(fraccion * ANCHO_TRAMO_BARRA)
    marca_y = BARRA_NIVEL_Y + BARRA_NIVEL_ALTO // 2
    cv2.circle(imagen, (marca_x, marca_y), 9, (20, 14, 10), -1, SUAVIZADO_BORDES)
    cv2.circle(imagen, (marca_x, marca_y), 6, BLANCO, -1, SUAVIZADO_BORDES)

    dibujar_tarjeta_eje(imagen, CUADRO_EJE_X, posicion_x, color, ("IZQ", "DER"), ("izq", "der"))
    dibujar_tarjeta_eje(imagen, CUADRO_EJE_Y, posicion_y, color, ("ABAJO", "ARRIBA"), ("abj", "arr"))

    tray_x, tray_y, tray_ancho, tray_alto = GRAFICO_TRAYECTORIA
    centro_x, centro_y = tray_x + tray_ancho // 2, tray_y + tray_alto // 2
    puntos = list(trayectoria)
    rango = 10.0
    if puntos:
        rango = max(10.0, 1.25 * max(max(abs(punto_x), abs(punto_y)) for punto_x, punto_y in puntos))
    escala_grafico = min(tray_ancho / 2, tray_alto / 2) / rango

    def a_pantalla(punto_x, punto_y):
        return int(centro_x + punto_x * escala_grafico), int(centro_y - punto_y * escala_grafico)

    cantidad = len(puntos)
    for j in range(1, cantidad):
        cv2.line(imagen, a_pantalla(*puntos[j - 1]), a_pantalla(*puntos[j]),
                 mezclar_colores(COLOR_TARJETA, color, 0.15 + 0.85 * j / cantidad), 2, SUAVIZADO_BORDES)
    if puntos:
        ultimo_x, ultimo_y = a_pantalla(*puntos[-1])
        cv2.circle(imagen, (ultimo_x, ultimo_y), 9, (20, 14, 10), -1, SUAVIZADO_BORDES)
        cv2.circle(imagen, (ultimo_x, ultimo_y), 6, color, -1, SUAVIZADO_BORDES)
        cv2.circle(imagen, (ultimo_x, ultimo_y), 2, BLANCO, -1, SUAVIZADO_BORDES)
    escribir_texto(imagen, f"+-{rango:.0f} px", (tray_x + tray_ancho - 6, tray_y + tray_alto - 6), 0.32, GRIS_TENUE, 1, ancla="der")

    x, y, ancho, alto = CUADRO_EVENTO
    if grabando:
        minutos, segundos = int(segundos_grabando) // 60, int(segundos_grabando) % 60
        dibujar_etiqueta(imagen, x + 20, y + 40, f"GRABANDO  {minutos:02d}:{segundos:02d}", ROJO, pulso=pulso)
    else:
        dibujar_etiqueta(imagen, x + 20, y + 40, "SIN EVENTO", GRIS, punto=False)
    escribir_texto(imagen, f"PICO {max(picos):.1f} px", (x + ancho - 20, y + 58), 0.40, BLANCO, 1, espaciado=1, ancla="der")
    ancho_casilla = (ancho - 40 - 12) // 2
    for numero, valor in enumerate(picos):
        casilla_x = x + 20 + (numero % 2) * (ancho_casilla + 12)
        casilla_y = y + 82 + (numero // 2) * 64
        ancho_numero = escribir_texto(imagen, f"{valor:.1f}", (casilla_x + 12, casilla_y + 43), 0.66, color if valor > 0 else GRIS_TENUE, 1)
        escribir_texto(imagen, "px", (casilla_x + 12 + ancho_numero + 6, casilla_y + 43), 0.36, GRIS, 1)
    escribir_texto(imagen, f"{cantidad_objetivos}", (x + ancho - 20, y + 229), 0.46, ROJO if cantidad_objetivos == 0 else CIAN, 1, ancla="der")
    escribir_texto(imagen, f"{total_sismos}", (x + ancho - 20, y + 248), 0.46, BLANCO, 1, ancla="der")

    caja_x, caja_y, caja_ancho, caja_alto = GRAFICO_INTENSIDAD
    valores = list(historial)
    if len(valores) >= 2:
        paso = caja_ancho / max(1, (historial.maxlen or len(valores)) - 1)
        puntos_x = [caja_x + caja_ancho - (len(valores) - 1 - j) * paso for j in range(len(valores))]
        puntos_y = [caja_y + caja_alto - (posicion_en_barra_nivel(valor) / 4.0) * caja_alto for valor in valores]
        linea = np.array(list(zip(puntos_x, puntos_y)), np.int32)
        relleno = np.vstack([linea, [[int(puntos_x[-1]), caja_y + caja_alto], [int(puntos_x[0]), caja_y + caja_alto]]]).astype(np.int32)
        recorte = imagen[caja_y:caja_y + caja_alto + 1, caja_x:caja_x + caja_ancho + 1]
        capa = recorte.copy()
        cv2.fillPoly(capa, [relleno - np.array([caja_x, caja_y], np.int32)], color)
        cv2.addWeighted(capa, 0.28, recorte, 0.72, 0, recorte)
        cv2.polylines(imagen, [linea.reshape(-1, 1, 2)], False, color, 2, SUAVIZADO_BORDES)
        cv2.circle(imagen, (int(puntos_x[-1]), int(puntos_y[-1])), 5, color, -1, SUAVIZADO_BORDES)
        cv2.circle(imagen, (int(puntos_x[-1]), int(puntos_y[-1])), 5, BLANCO, 1, SUAVIZADO_BORDES)

    if nivel == 3:
        dibujar_borde_de_alerta(imagen, ROJO, 0.55 + 0.45 * pulso)
        cv2.rectangle(imagen, (0, 0), (ANCHO_PANEL - 1, ALTO_PANEL - 1), mezclar_colores(oscurecer_color(ROJO, 0.55), ROJO, pulso), 6)


def detectar_personas(imagen_gris):
    """Devuelve cajas (x1, y1, x2, y2) expandidas de personas detectadas en la escena."""
    alto, ancho = imagen_gris.shape
    escala = 0.5 if ancho >= 640 else 1.0
    if escala != 1.0:
        reducida = cv2.resize(imagen_gris, (int(ancho * escala), int(alto * escala)))
    else:
        reducida = imagen_gris

    rectangulos, _ = detector_de_personas.detectMultiScale(
        reducida, winStride=(8, 8), padding=(8, 8), scale=1.05
    )
    cajas = []
    for (persona_x, persona_y, persona_ancho, persona_alto) in rectangulos:
        x1 = max(0, int(persona_x / escala) - 10)
        y1 = max(0, int(persona_y / escala) - 10)
        x2 = min(ancho, int((persona_x + persona_ancho) / escala) + 10)
        y2 = min(alto, int((persona_y + persona_alto) / escala) + 10)
        cajas.append((x1, y1, x2, y2))
    return cajas


def contar_cambios_de_sentido(movimientos, minimo):
    """Cuenta cuantas veces el movimiento cambia de sentido (vaiven sismico)."""
    if len(movimientos) < 2:
        return 0
    matriz = np.array(movimientos)
    eje = matriz[:, 0] if np.ptp(matriz[:, 0]) > np.ptp(matriz[:, 1]) else matriz[:, 1]
    signos = np.sign(eje[np.abs(eje) >= minimo])
    if len(signos) < 2:
        return 0
    return int(np.sum(np.diff(signos) != 0))


def decidir_si_es_sismo(se_mueven_juntos, magnitud, objetivos_en_movimiento, objetivos_visibles, objetivos_totales, oscilaciones, sismo_en_curso):
    """
    Un movimiento es sismico solo si:
      - las areas o codigos que se pueden medir se mueven juntos (movimiento rigido),
      - hay suficientes areas sin tapar para opinar (si una persona tapa la mayoria, no se decide),
      - el movimiento hace vaiven (cambia de sentido), como un sismo y no como un empujon o alguien
        que pasa; una vez confirmado el sismo se mantiene mientras siga moviendose.
    """
    if not se_mueven_juntos or objetivos_totales <= 0 or magnitud < MOVIMIENTO_MINIMO_PX:
        return False
    if objetivos_totales >= 2:
        minimo = max(2, int(math.ceil(FRACCION_MINIMA_VISIBLE * objetivos_totales)))
        if objetivos_visibles < minimo:
            return False
    if objetivos_en_movimiento < min(OBJETIVOS_MINIMOS_MOVIENDOSE, max(1, objetivos_visibles)):
        return False
    return oscilaciones >= CAMBIOS_DE_SENTIDO_MINIMOS or sismo_en_curso


def clasificar_nivel(magnitud, ancho_imagen=640, fps=30.0):
    """Clasifica el tipo de sismo segun magnitud y velocidad relativa de movimiento de objetos."""
    if magnitud <= 0.0:
        return "Normal", VERDE, 0

    limite_fuerte, limite_terremoto = calcular_limites_de_nivel(ancho_imagen, fps)

    if magnitud >= limite_terremoto:
        return "TERREMOTO - ALERTA ROJA", ROJO, 3
    if magnitud >= limite_fuerte:
        return "Sismo Fuerte - ALERTA NARANJA", NARANJA, 2
    return "Sismo Leve - ALERTA AMARILLA", AMARILLO, 1


def nombre_nivel_para_archivo(nivel):
    return {1: "SISMO_LEVE", 2: "SISMO_FUERTE", 3: "TERREMOTO"}.get(nivel, "NORMAL")


def nombre_tipo_sismo(nivel):
    return {
        1: "Leve",
        2: "Fuerte",
        3: "Terremoto",
    }.get(nivel, "Normal")


# ======================= CSV DE RESUMEN (1 fila por sismo) =======================
ENCABEZADOS_CSV = [
    "Evento",
    "Fecha",
    "Inicio",
    "Fin",
    "Duración (s)",
    "Tipo",
    "Max Izq (px)",
    "Max Der (px)",
    "Max Abj (px)",
    "Max Arr (px)",
    "Archivo de Video",
    "Detalle por segundo",
]


def numero_para_csv(valor, decimales=2):
    """Numero listo para el CSV, con el separador decimal que lee tu Excel (ver CSV_DECIMAL)."""
    return f"{valor:.{decimales}f}".replace(".", SEPARADOR_DECIMAL_CSV)


def numeros_de_sismo_en_csv(ruta):
    """Numeros de evento (#001, #002...) que ya existen en un CSV de registro."""
    numeros = []
    if not os.path.exists(ruta):
        return numeros
    try:
        with open(ruta, mode="r", encoding="utf-8-sig", errors="replace") as archivo:
            for fila in csv.reader(archivo, delimiter=";"):
                if fila:
                    coincidencia = re.fullmatch(r"#?(\d+)", fila[0].strip())
                    if coincidencia:
                        numeros.append(int(coincidencia.group(1)))
    except OSError:
        pass
    return numeros


def es_registro_antiguo(ruta):
    try:
        with open(ruta, mode="r", encoding="utf-8-sig", errors="replace") as archivo:
            return archivo.readline().strip().startswith("REGISTRO DE MONITOREO")
    except OSError:
        return False


def crear_carpeta_registro():
    os.makedirs(CARPETA_GRABACIONES, exist_ok=True)


def preparar_csv_resumen():
    """Solo se usa en el respaldo en CSV (sin Excel). Deja listo registro_sismos.csv con su encabezado."""
    global ARCHIVO_REGISTRO_CSV
    crear_carpeta_registro()

    if os.path.exists(ARCHIVO_REGISTRO_CSV) and es_registro_antiguo(ARCHIVO_REGISTRO_CSV):
        destino = ARCHIVO_REGISTRO_ANTERIOR
        if os.path.exists(destino):
            destino = destino.replace(".csv", f"_{int(time.time())}.csv")
        try:
            os.replace(ARCHIVO_REGISTRO_CSV, destino)
            print(f"[Registro] El registro anterior se conservo en {destino}; se creo uno nuevo con formato limpio.")
        except OSError:
            ARCHIVO_REGISTRO_CSV = ARCHIVO_REGISTRO_CSV.replace(".csv", "_nuevo.csv")
            print(f"[Registro] No se pudo mover el registro anterior (¿abierto en Excel?). Se usa {ARCHIVO_REGISTRO_CSV}")

    if not os.path.exists(ARCHIVO_REGISTRO_CSV) or os.path.getsize(ARCHIVO_REGISTRO_CSV) == 0:
        with open(ARCHIVO_REGISTRO_CSV, mode="w", newline="", encoding="utf-8-sig") as archivo:
            csv.writer(archivo, delimiter=";").writerow(ENCABEZADOS_CSV)


def numeros_de_sismo_en_excel(ruta):
    """Numeros de sismo ya registrados en la hoja 'Resumen' del Excel."""
    numeros = []
    if not OPENPYXL_OK or not os.path.exists(ruta):
        return numeros
    try:
        libro = openpyxl.load_workbook(ruta, read_only=True)
        if "Resumen" in libro.sheetnames:
            for fila in libro["Resumen"].iter_rows(min_col=1, max_col=1, values_only=True):
                coincidencia = re.fullmatch(r"#?(\d+)", str(fila[0]).strip()) if fila and fila[0] is not None else None
                if coincidencia:
                    numeros.append(int(coincidencia.group(1)))
        libro.close()
    except Exception:
        pass
    return numeros


def obtener_siguiente_numero_sismo():
    """Siguiente numero de sismo: el mayor ya usado (Excel, CSV o detalles sueltos) mas uno."""
    numeros = numeros_de_sismo_en_excel(ARCHIVO_REGISTRO_XLSX)
    for ruta in glob.glob(os.path.join(CARPETA_GRABACIONES, "registro_sismos*.csv")):
        numeros += numeros_de_sismo_en_csv(ruta)
    for ruta in glob.glob(os.path.join(CARPETA_GRABACIONES, "sismo_*_detalle.*")):
        coincidencia = re.search(r"sismo_(\d+)_detalle", os.path.basename(ruta))
        if coincidencia:
            numeros.append(int(coincidencia.group(1)))
    return (max(numeros) if numeros else 0) + 1


def agregar_fila_resumen_csv(num_evento, fecha_ini, hora_ini, hora_fin, duracion, nivel_max, max_izq, max_der, max_abj,
                       max_arr, nombre_archivo, nombre_detalle=""):
    """Respaldo: agrega el sismo a registro_sismos.csv (solo se usa cuando no se pudo guardar en Excel)."""
    preparar_csv_resumen()
    fecha_formateada = time.strftime("%d/%m/%Y", time.strptime(fecha_ini, "%Y-%m-%d"))
    fila = [
        f"#{num_evento:03d}", fecha_formateada, hora_ini, hora_fin, numero_para_csv(duracion), nombre_tipo_sismo(nivel_max),
        numero_para_csv(max_izq), numero_para_csv(max_der), numero_para_csv(max_abj), numero_para_csv(max_arr), nombre_archivo, nombre_detalle,
    ]
    try:
        with open(ARCHIVO_REGISTRO_CSV, mode="a", newline="", encoding="utf-8-sig") as archivo:
            csv.writer(archivo, delimiter=";").writerow(fila)
    except PermissionError:
        es_nuevo = not os.path.exists(ARCHIVO_REGISTRO_PENDIENTE) or os.path.getsize(ARCHIVO_REGISTRO_PENDIENTE) == 0
        with open(ARCHIVO_REGISTRO_PENDIENTE, mode="a", newline="", encoding="utf-8-sig") as archivo:
            escritor = csv.writer(archivo, delimiter=";")
            if es_nuevo:
                escritor.writerow(ENCABEZADOS_CSV)
            escritor.writerow(fila)
        print(f"[Registro] {os.path.basename(ARCHIVO_REGISTRO_CSV)} esta abierto: el sismo #{num_evento:03d} "
              f"se guardo en {ARCHIVO_REGISTRO_PENDIENTE}")
    return num_evento


def guardar_sismo_en_csv(num_evento, fecha_ini, hora_ini, hora_fin, duracion, nivel_max, max_izq, max_der, max_abj,
                         max_arr, nombre_archivo, muestras, ancho_imagen, fps):
    """Respaldo sin Excel: fila en registro_sismos.csv + un CSV con el detalle por segundo (mismo nombre del video)."""
    nombre_detalle = os.path.splitext(nombre_archivo)[0] + ".csv"
    filas = agrupar_por_segundo(muestras, fecha_ini, hora_ini, ancho_imagen, fps)
    escribir_csv_detalle(os.path.join(CARPETA_GRABACIONES, nombre_detalle), filas)
    agregar_fila_resumen_csv(num_evento, fecha_ini, hora_ini, hora_fin, duracion, nivel_max, max_izq, max_der, max_abj,
                       max_arr, nombre_archivo, nombre_detalle)
    return os.path.join(CARPETA_GRABACIONES, nombre_detalle)


# ======================= DETALLE POR SEGUNDO (1 hoja de Excel y 1 CSV por sismo) =======================
ENCABEZADOS_DETALLE = [
    "Segundo",
    "Hora",
    "En el video",
    "Amplitud X (px)",
    "Amplitud Y (px)",
    "Tipo",
]
ANCHOS_DETALLE = [15, 11, 12, 16, 16, 13, 14, 14]
COLOR_POR_TIPO_EXCEL = {"Leve": "FFE699", "Fuerte": "F4B183", "Terremoto": "FF7C80", "Residual": "E2EFDA"}


def tipo_de_cada_segundo(nivel):
    return {1: "Leve", 2: "Fuerte", 3: "Terremoto"}.get(nivel, "Residual")


def formato_minutos_segundos(segundos):
    segundos = max(0, int(segundos))
    return f"{segundos // 60}:{segundos % 60:02d}"


def agrupar_por_segundo(muestras, fecha_ini, hora_ini, ancho_imagen, fps):
    if not muestras:
        return []
    momento_inicial = datetime.strptime(f"{fecha_ini} {hora_ini}", "%Y-%m-%d %H:%M:%S")
    total_segundos = int(muestras[-1][0]) + 1
    filas = []
    x_anterior = muestras[0][5] - muestras[0][1]
    y_anterior = muestras[0][6] - muestras[0][2]
    video_anterior = muestras[0][7] - 1.0
    for segundo in range(total_segundos):
        muestras_del_segundo = [muestra for muestra in muestras if int(muestra[0]) == segundo]
        if muestras_del_segundo:
            valores_x = [x_anterior] + [muestra[5] for muestra in muestras_del_segundo]
            valores_y = [y_anterior] + [muestra[6] for muestra in muestras_del_segundo]
            amplitud_x = max(valores_x) - min(valores_x)
            amplitud_y = max(valores_y) - min(valores_y)
            intensidad_maxima = max(muestra[4] for muestra in muestras_del_segundo)
            segundo_video = muestras_del_segundo[0][7]
            x_anterior, y_anterior = muestras_del_segundo[-1][5], muestras_del_segundo[-1][6]
            nivel = clasificar_nivel(intensidad_maxima, ancho_imagen, fps)[2]
        else:
            amplitud_x = amplitud_y = intensidad_maxima = 0.0
            segundo_video = video_anterior + 1.0
            nivel = 0
        video_anterior = segundo_video
        filas.append([
            segundo + 1,
            (momento_inicial + timedelta(seconds=segundo)).strftime("%H:%M:%S"),
            formato_minutos_segundos(segundo_video),
            round(amplitud_x, 2),
            round(amplitud_y, 2),
            tipo_de_cada_segundo(nivel),
        ])
    return filas


def escribir_csv_detalle(ruta, filas):
    with open(ruta, mode="w", newline="", encoding="utf-8-sig") as archivo:
        escritor = csv.writer(archivo, delimiter=";")
        escritor.writerow(ENCABEZADOS_DETALLE)
        for fila in filas:
            escritor.writerow([numero_para_csv(valor) if isinstance(valor, float) else valor for valor in fila])


def px_con_signo(valor, signo):
    return f"{signo}{valor:.2f} px" if round(valor, 2) > 0 else "0.00 px"


def escribir_hoja_sismo(hoja, num_evento, fecha_ini, hora_ini, hora_fin, duracion, nivel_max,
                          max_izq, max_der, max_abj, max_arr, nombre_archivo, filas):
    linea_fina = Side(style="thin", color="BFBFBF")
    borde = Border(left=linea_fina, right=linea_fina, top=linea_fina, bottom=linea_fina)
    centro = Alignment(horizontal="center", vertical="center")
    fecha_linda = time.strftime("%d/%m/%Y", time.strptime(fecha_ini, "%Y-%m-%d"))

    hoja["A1"] = f"SISMO #{num_evento:03d} - {nombre_tipo_sismo(nivel_max)}"
    hoja["A1"].font = Font(bold=True, size=14, color="1F3864")
    datos_resumen = [
        ("Fecha", fecha_linda), ("Inicio", hora_ini), ("Fin", hora_fin), ("Duración", f"{duracion:.2f} s"),
        ("Max Izq (-X)", px_con_signo(max_izq, "-")), ("Max Der (+X)", px_con_signo(max_der, "+")),
        ("Max Abj (-Y)", px_con_signo(max_abj, "-")), ("Max Arr (+Y)", px_con_signo(max_arr, "+")),
    ]
    for i, (etiqueta, valor) in enumerate(datos_resumen):
        fila, columna = 2 + i // 4, 1 + (i % 4) * 2
        hoja.cell(row=fila, column=columna, value=etiqueta).font = Font(bold=True, color="595959")
        hoja.cell(row=fila, column=columna + 1, value=valor).alignment = Alignment(horizontal="left", indent=1)
    hoja["A4"] = "Video"
    hoja["A4"].font = Font(bold=True, color="595959")
    hoja["B4"] = nombre_archivo
    hoja["A5"] = "Cada fila es un segundo del sismo   |   X: + derecha / - izquierda   |   Y: + arriba / - abajo"
    hoja["A5"].font = Font(italic=True, color="7F7F7F")

    fila_encabezado = 7
    for j, encabezado in enumerate(ENCABEZADOS_DETALLE, start=1):
        celda = hoja.cell(row=fila_encabezado, column=j, value=encabezado)
        celda.font = Font(bold=True, color="FFFFFF")
        celda.fill = PatternFill("solid", fgColor="1F3864")
        celda.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        celda.border = borde
    hoja.row_dimensions[fila_encabezado].height = 32

    for i, fila in enumerate(filas):
        numero_fila = fila_encabezado + 1 + i
        for j, valor_celda in enumerate(fila, start=1):
            celda = hoja.cell(row=numero_fila, column=j, value=valor_celda)
            celda.alignment = centro
            celda.border = borde
            if isinstance(valor_celda, float):
                celda.number_format = "0.00"
        tipo = hoja.cell(row=numero_fila, column=len(ENCABEZADOS_DETALLE))
        tipo.fill = PatternFill("solid", fgColor=COLOR_POR_TIPO_EXCEL.get(tipo.value, "FFFFFF"))
        tipo.font = Font(bold=True)

    for j, ancho in enumerate(ANCHOS_DETALLE, start=1):
        hoja.column_dimensions[openpyxl.utils.get_column_letter(j)].width = ancho
    hoja.freeze_panes = hoja.cell(row=fila_encabezado + 1, column=1)


def crear_hoja_resumen(libro):
    hoja = libro.create_sheet("Resumen", 0)
    hoja["A1"] = "REGISTRO DE MONITOREO SÍSMICO CARTESIANO"
    hoja["A1"].font = Font(bold=True, size=14, color="1F3864")
    encabezados = ENCABEZADOS_CSV[:-1] + ["Hoja del sismo"]
    for j, encabezado in enumerate(encabezados, start=1):
        celda = hoja.cell(row=3, column=j, value=encabezado)
        celda.font = Font(bold=True, color="FFFFFF")
        celda.fill = PatternFill("solid", fgColor="1F3864")
        celda.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for j, ancho in enumerate([10, 12, 10, 10, 13, 14, 13, 13, 13, 13, 48, 24], start=1):
        hoja.column_dimensions[openpyxl.utils.get_column_letter(j)].width = ancho
    hoja.freeze_panes = "A4"
    return hoja


def guardar_sismo_en_excel(num_evento, fecha_ini, hora_ini, hora_fin, duracion, nivel_max,
                          max_izq, max_der, max_abj, max_arr, nombre_archivo, muestras, ancho_imagen, fps):
    filas = agrupar_por_segundo(muestras, fecha_ini, hora_ini, ancho_imagen, fps)
    datos_hoja = (num_evento, fecha_ini, hora_ini, hora_fin, duracion, nivel_max,
                 max_izq, max_der, max_abj, max_arr, nombre_archivo, filas)

    nombre_hoja = f"Sismo {num_evento:03d} {hora_ini.replace(':', '-')}"
    try:
        libro = None
        if os.path.exists(ARCHIVO_REGISTRO_XLSX):
            try:
                libro = openpyxl.load_workbook(ARCHIVO_REGISTRO_XLSX)
            except PermissionError:
                raise
            except Exception:
                danado = ARCHIVO_REGISTRO_XLSX.replace(".xlsx", f"_danado_{int(time.time())}.xlsx")
                os.replace(ARCHIVO_REGISTRO_XLSX, danado)
                print(f"[Registro] registro_sismos.xlsx estaba danado: se guardo como {danado}")
                libro = None
        if libro is None:
            libro = openpyxl.Workbook()
            libro.remove(libro.active)
            crear_hoja_resumen(libro)
        if "Resumen" not in libro.sheetnames:
            crear_hoja_resumen(libro)
        nombre_base, numero = nombre_hoja, 2
        while nombre_hoja in libro.sheetnames:
            nombre_hoja, numero = f"{nombre_base} ({numero})", numero + 1

        hoja = libro.create_sheet(nombre_hoja)
        escribir_hoja_sismo(hoja, *datos_hoja)

        resumen = libro["Resumen"]
        fecha_formateada = time.strftime("%d/%m/%Y", time.strptime(fecha_ini, "%Y-%m-%d"))
        resumen.append([
            f"#{num_evento:03d}", fecha_formateada, hora_ini, hora_fin, round(duracion, 2), nombre_tipo_sismo(nivel_max),
            round(max_izq, 2), round(max_der, 2), round(max_abj, 2), round(max_arr, 2), nombre_archivo, nombre_hoja,
        ])
        numero_fila = resumen.max_row
        for j, celda in enumerate(resumen[numero_fila], start=1):
            celda.alignment = Alignment(horizontal="center")
            if j in (5, 7, 8, 9, 10):
                celda.number_format = "0.00"
        enlace = resumen.cell(row=numero_fila, column=12)
        enlace.hyperlink = f"#'{nombre_hoja}'!A1"
        enlace.font = Font(color="0563C1", underline="single")
        temporal = ARCHIVO_REGISTRO_XLSX + ".tmp"
        libro.save(temporal)
        os.replace(temporal, ARCHIVO_REGISTRO_XLSX)
        return ARCHIVO_REGISTRO_XLSX
    except PermissionError:
        try:
            os.remove(ARCHIVO_REGISTRO_XLSX + ".tmp")
        except OSError:
            pass
        ruta = os.path.join(CARPETA_GRABACIONES, f"sismo_{num_evento:03d}_detalle.xlsx")
        libro_aparte = openpyxl.Workbook()
        hoja_aparte = libro_aparte.active
        hoja_aparte.title = nombre_hoja
        escribir_hoja_sismo(hoja_aparte, *datos_hoja)
        libro_aparte.save(ruta)
        print(f"[Registro] registro_sismos.xlsx esta abierto: el sismo #{num_evento:03d} se guardo en {ruta}")
        return ruta


def medir_movimiento_area(gris_anterior, gris_actual, rectangulo, cajas_personas, parametros_flujo_optico):
    """Desplazamiento (dx, dy) de lo que hay dentro de un area. None si no se puede medir."""
    x1, y1, x2, y2 = rectangulo
    mascara = np.full(gris_anterior.shape, 255, np.uint8)
    for (persona_x1, persona_y1, persona_x2, persona_y2) in cajas_personas:                  # las personas no cuentan
        mascara[persona_y1:persona_y2, persona_x1:persona_x2] = 0
    mascara = mascara[y1:y2, x1:x2]
    if cv2.countNonZero(mascara) < 0.5 * mascara.size:
        return None                                      # una persona tapa el area
    esquinas = cv2.goodFeaturesToTrack(gris_anterior[y1:y2, x1:x2], 60, 0.01, 5, mask=mascara)
    if esquinas is None or len(esquinas) < ESQUINAS_MINIMAS:
        return None                                      # area lisa, sin nada que seguir
    esquinas = esquinas + np.array([x1, y1], np.float32)
    esquinas_movidas, encontradas, _ = cv2.calcOpticalFlowPyrLK(gris_anterior, gris_actual, esquinas, None, **parametros_flujo_optico)
    esquinas_de_vuelta, encontradas_de_vuelta, _ = cv2.calcOpticalFlowPyrLK(gris_actual, gris_anterior, esquinas_movidas, None, **parametros_flujo_optico)
    error_ida_y_vuelta = np.linalg.norm((esquinas_de_vuelta - esquinas).reshape(-1, 2), axis=1)
    validas = (encontradas.ravel() == 1) & (encontradas_de_vuelta.ravel() == 1) & (error_ida_y_vuelta < ERROR_MAXIMO_IDA_Y_VUELTA_PX)
    if validas.sum() < ESQUINAS_MINIMAS:
        return None
    desplazamientos = (esquinas_movidas - esquinas).reshape(-1, 2)[validas]
    en_movimiento = desplazamientos[np.linalg.norm(desplazamientos, axis=1) >= MOVIMIENTO_MINIMO_PX]
    if len(en_movimiento) < max(ESQUINAS_MINIMAS, FRACCION_ESQUINAS_MOVIENDOSE * len(desplazamientos)):
        return np.zeros(2, np.float32)                   # casi todo quieto
    return np.median(en_movimiento, axis=0)


def normalizar_parche(imagen):
    """Suaviza y normaliza brillo/contraste: asi un cambio de exposicion de la camara no parece movimiento."""
    parche = cv2.GaussianBlur(imagen, (3, 3), 0).astype(np.float32)
    return (parche - parche.mean()) / max(float(parche.std()), 1.0)


def amplitud_reciente(area, momento, desplazamiento_x, desplazamiento_y):
    """Cuanto se movio el punto de ida a vuelta (px) en los ultimos instantes. En reposo solo queda el ruido."""
    ventana = area["ventana_amplitud"]
    ventana.append((momento, desplazamiento_x, desplazamiento_y))
    while ventana[0][0] < momento - SEGUNDOS_VENTANA_AMPLITUD:
        ventana.popleft()
    valores = np.array(ventana)
    return float(math.hypot(np.ptp(valores[:, 1]), np.ptp(valores[:, 2])))


def buscar_en_ventana(gris, referencia, posicion, limites, radio):
    """Busca el recuadro de referencia cerca de 'posicion' (su esquina sup. izq.). Devuelve (x, y, parecido 0-1) o None."""
    lado = referencia.shape[0]
    minimo_x, minimo_y, maximo_x, maximo_y = limites
    x0, x1 = max(minimo_x, posicion[0] - radio), min(maximo_x, posicion[0] + radio)
    y0, y1 = max(minimo_y, posicion[1] - radio), min(maximo_y, posicion[1] + radio)
    if x1 < x0 or y1 < y0:
        return None
    region = cv2.GaussianBlur(gris[y0:y1 + lado, x0:x1 + lado], (3, 3), 0).astype(np.float32)
    resultado = cv2.matchTemplate(region, referencia, cv2.TM_CCOEFF_NORMED)
    _, mejor, _, lugar = cv2.minMaxLoc(resultado)
    if not math.isfinite(mejor):
        return None
    return x0 + lugar[0], y0 + lugar[1], float(mejor)


def fraccion_cambiada(referencia, actual):
    """Fraccion (0-1) de la imagen que cambio de verdad respecto a la de reposo.
    Compensa brillo y contraste (exposicion automatica) para que un cambio de luz no cuente como algo tapando."""
    ganancia = min(1.6, max(0.6, float(referencia.std()) / max(float(actual.std()), 1.0)))
    actual = (actual - float(actual.mean())) * ganancia + float(referencia.mean())
    return float(np.mean(np.abs(referencia - actual) > CAMBIO_MINIMO_TAPADO))


def tapa_algo_la_zona(area, gris_actual, desplazamiento_x, desplazamiento_y):
    """Compara toda la zona con su imagen de reposo, ya corrida lo que se movio la camara.
    Si el sismo solo mueve la imagen, coincide; si algo pasa por delante o cae encima, no coincide."""
    x1, y1, x2, y2 = area["rectangulo"]
    alto_imagen, ancho_imagen = gris_actual.shape
    corrimiento_x, corrimiento_y = int(round(desplazamiento_x)), int(round(desplazamiento_y))
    desde_x, hasta_x = max(x1, -corrimiento_x), min(x2, ancho_imagen - corrimiento_x)
    desde_y, hasta_y = max(y1, -corrimiento_y), min(y2, alto_imagen - corrimiento_y)
    if hasta_x - desde_x < 16 or hasta_y - desde_y < 16:
        return False
    referencia = area["zona_referencia"][desde_y - y1:hasta_y - y1, desde_x - x1:hasta_x - x1]
    actual = cv2.GaussianBlur(gris_actual[desde_y + corrimiento_y:hasta_y + corrimiento_y, desde_x + corrimiento_x:hasta_x + corrimiento_x], (7, 7), 0).astype(np.float32)
    return fraccion_cambiada(referencia, actual) > FRACCION_ZONA_TAPADA


def marcar_tapada(area, momento):
    """Anota que el punto o la zona estan tapados: no se mide ni se cuenta sismo mientras dure (y 1 s despues)."""
    area["momento_ocupada"] = momento
    area["desplazamiento_anterior"] = None
    if area.get("tapada_desde") is None:
        area["tapada_desde"] = momento


def tomar_referencia_area(area, gris, momento):
    """Guarda la imagen QUIETA del recuadro que rodea al punto manual (lo que se va a seguir)."""
    x1, y1, x2, y2 = area["rectangulo"]
    punto_x, punto_y = area["punto"]                       # lo coloca la persona con un clic
    punto_x, punto_y = max(x1, min(x2, int(punto_x))), max(y1, min(y2, int(punto_y)))
    area["punto"] = (punto_x, punto_y)
    lado = min(lado_parche, x2 - x1, y2 - y1)
    lado -= lado % 2
    parche_x = max(x1, min(punto_x - lado // 2, x2 - lado))      # el recuadro siempre queda dentro del area
    parche_y = max(y1, min(punto_y - lado // 2, y2 - lado))
    area["parche"] = (parche_x, parche_y, lado)                  # donde estaba QUIETO
    area["posicion"] = (parche_x, parche_y)                      # donde esta ahora (la ventana sigue al objeto)
    imagen = gris[parche_y:parche_y + lado, parche_x:parche_x + lado]
    area["referencia"] = normalizar_parche(imagen)
    area["parche_referencia"] = cv2.GaussianBlur(imagen, (7, 7), 0).astype(np.float32)
    area["zona_referencia"] = cv2.GaussianBlur(gris[y1:y2, x1:x2], (7, 7), 0).astype(np.float32)
    area["momento_ocupada"] = 0.0
    area["tapada_desde"] = None
    area["perdida_desde"] = None
    area["ventana"] = cv2.createHanningWindow((lado, lado), cv2.CV_32F)
    area["sin_detalle"] = float(cv2.meanStdDev(imagen)[1][0][0]) < DESVIACION_MINIMA_DETALLE
    area["desplazamiento"] = (0.0, 0.0)
    area["mostrado"] = (0.0, 0.0)                          # donde se DIBUJA el punto (estable, sigue al objeto sin temblar)
    area["desplazamiento_anterior"] = (0.0, 0.0)
    area["correlacion"] = 0.0
    area["momento_referencia"] = momento
    area["ventana_amplitud"] = deque()
    area["ruido_medido"] = 0.0
    area["ruido_alto"] = False
    area["umbral_amplitud"] = None                         # se fija al terminar la calibracion


def medir_movimiento_area_contra_referencia(area, gris_actual, cajas_personas, momento):
    """Busca el objeto del punto manual en la imagen ACTUAL comparandolo con su imagen QUIETA.
    La ventana sigue al objeto. Devuelve cuanto se movio desde el cuadro anterior (dx, dy en px). None si no se puede medir."""
    if "referencia" not in area:                          # aun no se coloca el punto manual
        return None
    if area["sin_detalle"]:
        return None
    lado = area["parche"][2]
    posicion_x, posicion_y = area["posicion"]
    for (persona_x1, persona_y1, persona_x2, persona_y2) in cajas_personas:      # una persona tapa la ventana
        ancho_comun = min(posicion_x + lado, persona_x2) - max(posicion_x, persona_x1)
        alto_comun = min(posicion_y + lado, persona_y2) - max(posicion_y, persona_y1)
        if ancho_comun > 0 and alto_comun > 0 and ancho_comun * alto_comun > 0.2 * lado * lado:
            marcar_tapada(area, momento)
            return None
    alto_imagen, ancho_imagen = gris_actual.shape
    x1, y1, x2, y2 = area["rectangulo"]
    limites = (max(0, x1 - MARGEN_SEGUIMIENTO_PX), max(0, y1 - MARGEN_SEGUIMIENTO_PX),
               min(ancho_imagen - lado, x2 + MARGEN_SEGUIMIENTO_PX - lado), min(alto_imagen - lado, y2 + MARGEN_SEGUIMIENTO_PX - lado))
    hallado = buscar_en_ventana(gris_actual, area["referencia"], (posicion_x, posicion_y), limites, RADIO_BUSQUEDA_PX)
    if hallado is None or hallado[2] < PUNTAJE_MINIMO_SEGUIMIENTO:
        hallado = buscar_en_ventana(gris_actual, area["referencia"], (posicion_x, posicion_y), limites, 10 ** 6)   # perdido: buscarlo en toda el area
        if hallado is not None and hallado[2] < PUNTAJE_MINIMO_RECUPERAR:
            hallado = None
    if hallado is None:                                   # no se encuentra: tapado (o imagen muy borrosa). Si dura, no se cuenta
        area["desplazamiento_anterior"] = None
        if area.get("perdida_desde") is None:
            area["perdida_desde"] = momento
        elif momento - area["perdida_desde"] > SEGUNDOS_PERDIDA_TAPADA:
            marcar_tapada(area, momento)
        return None
    area["perdida_desde"] = None
    nuevo_x, nuevo_y, puntaje = hallado
    # comprobar que lo que se ve en el punto y en la zona sigue siendo lo mismo que en reposo (la camara solo lo corrio)
    parche_actual = cv2.GaussianBlur(gris_actual[nuevo_y:nuevo_y + lado, nuevo_x:nuevo_x + lado], (7, 7), 0).astype(np.float32)
    if (fraccion_cambiada(area["parche_referencia"], parche_actual) > FRACCION_VENTANA_TAPADA
            or tapa_algo_la_zona(area, gris_actual, nuevo_x - area["parche"][0], nuevo_y - area["parche"][1])):
        marcar_tapada(area, momento)
        return None
    area["tapada_desde"] = None
    area["correlacion"] = puntaje
    area["posicion"] = (nuevo_x, nuevo_y)
    # afinado: la busqueda da pixeles enteros; aqui se mide la fraccion de pixel que falta
    actual = normalizar_parche(gris_actual[nuevo_y:nuevo_y + lado, nuevo_x:nuevo_x + lado])
    try:                                                   # ECC: alineacion de sub-pixel, insensible a cambios de brillo/contraste
        _, ajuste = cv2.findTransformECC(area["referencia"], actual, np.eye(2, 3, dtype=np.float32), cv2.MOTION_TRANSLATION,
                                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-4), None, 3)
        residuo_x, residuo_y = float(ajuste[0, 2]), float(ajuste[1, 2])
    except cv2.error:                                      # si no converge, correlacion de fase como respaldo
        (residuo_x, residuo_y), _ = cv2.phaseCorrelate(area["referencia"].copy(), actual, area["ventana"])   # .copy(): OpenCV multiplica la entrada por la ventana
    if abs(residuo_x) > 1.5 or abs(residuo_y) > 1.5:
        residuo_x = residuo_y = 0.0
    desplazamiento_x = nuevo_x - area["parche"][0] + residuo_x
    desplazamiento_y = nuevo_y - area["parche"][1] + residuo_y
    anterior = area.get("desplazamiento_anterior")
    area["desplazamiento"] = (float(desplazamiento_x), float(desplazamiento_y))
    area["desplazamiento_anterior"] = area["desplazamiento"]
    # el punto dibujado solo se mueve cuando la medicion se sale de una banda: en reposo queda clavado, y si el objeto se mueve de verdad lo sigue
    banda = BANDA_MINIMA_PX if area["umbral_amplitud"] is None else max(BANDA_MINIMA_PX, FRACCION_BANDA_ESTABLE * area["umbral_amplitud"])
    mostrado_x, mostrado_y = area["mostrado"]
    falta_x, falta_y = desplazamiento_x - mostrado_x, desplazamiento_y - mostrado_y
    distancia = math.hypot(falta_x, falta_y)
    if distancia > banda:
        factor = (distancia - banda) / distancia
        area["mostrado"] = (mostrado_x + falta_x * factor, mostrado_y + falta_y * factor)
    amplitud = amplitud_reciente(area, momento, desplazamiento_x, desplazamiento_y)
    if area["umbral_amplitud"] is None:                   # CALIBRACION: con todo quieto se mide el ruido de la camara
        area["ruido_medido"] = max(area["ruido_medido"], amplitud)
        if momento - area["momento_referencia"] >= SEGUNDOS_CALIBRACION:
            area["umbral_amplitud"] = min(AMPLITUD_MAXIMA_UMBRAL_PX, max(AMPLITUD_MINIMA_PX, FACTOR_RUIDO * area["ruido_medido"]))
            area["ruido_alto"] = FACTOR_RUIDO * area["ruido_medido"] > AMPLITUD_MAXIMA_UMBRAL_PX
        return np.zeros(2, np.float32)
    if anterior is None or amplitud < area["umbral_amplitud"]:    # solo ruido: no hay movimiento
        return np.zeros(2, np.float32)
    velocidad = np.array([desplazamiento_x - anterior[0], desplazamiento_y - anterior[1]], np.float32)
    if np.linalg.norm(velocidad) >= MOVIMIENTO_MINIMO_PX:
        area["ultimo_movimiento"] = momento
    return velocidad


def medir_movimiento_conjunto(gris_anterior, gris_actual, areas, cajas_personas, parametros_flujo_optico, contra_referencia=False, momento=0.0):
    """Hay movimiento colectivo solo si la mayoria de las areas se mueve en la misma direccion."""
    if contra_referencia:
        movimientos = [medir_movimiento_area_contra_referencia(area, gris_actual, cajas_personas, momento) for area in areas]
    else:
        movimientos = [medir_movimiento_area(gris_anterior, gris_actual, area["rectangulo"], cajas_personas, parametros_flujo_optico) for area in areas]
    medibles = [vector for vector in movimientos if vector is not None]
    movidos = [vector for vector in medibles if np.linalg.norm(vector) >= MOVIMIENTO_MINIMO_PX]
    sin_movimiento = (0.0, 0.0, 0.0, 0, False, len(medibles))
    if not movidos:
        return sin_movimiento
    matriz = np.array(movidos)
    movimiento_tipico = np.median(matriz, axis=0)
    magnitud = float(np.linalg.norm(movimiento_tipico))
    coinciden = int(np.sum(np.linalg.norm(matriz - movimiento_tipico, axis=1) <= max(DIFERENCIA_MAXIMA_ENTRE_MOVIMIENTOS_PX, magnitud * 0.5)))
    if coinciden < FRACCION_MINIMA_DE_ACUERDO * len(medibles) or magnitud < MOVIMIENTO_MINIMO_PX:
        return sin_movimiento
    return magnitud, float(movimiento_tipico[0]), -float(movimiento_tipico[1]), coinciden, True, len(medibles)


# =============================================================================
#  FPS FIJOS, AREA DE INTERES Y CODIGOS ARUCO
# =============================================================================
def detectar_fps_camara(camara, cuadros=60):
    """Devuelve (fps_fijo, fps_medido_al_inicio, fps_del_controlador). Se llama una sola vez."""
    fps_controlador = camara.get(cv2.CAP_PROP_FPS)
    fps_controlador = float(fps_controlador) if fps_controlador and 1 < fps_controlador <= 240 else 0.0
    for _ in range(10):                 # los primeros cuadros salen irregulares
        camara.read()
    inicio = time.perf_counter()
    leidos = sum(1 for _ in range(cuadros) if camara.read()[0])
    segundos = time.perf_counter() - inicio
    medido = leidos / segundos if segundos > 0 else 0.0

    if fps_controlador:
        fijo = int(round(fps_controlador))
    elif medido > 1:                    # el controlador no informa: se usa lo medido
        cercano = min(FPS_COMUNES, key=lambda candidato: abs(candidato - medido))
        fijo = cercano if abs(cercano - medido) <= 0.1 * cercano else int(round(medido))
    else:
        fijo = 0
    return fijo, medido, fps_controlador


def crear_detectores_de_codigos():
    """Un detector por familia: 4x4 (ID 5) y 5x5 (ID 0, 1, 3, 6)."""
    detectores = []
    for etiqueta, familia in (("4x4", cv2.aruco.DICT_4X4_50), ("5x5", cv2.aruco.DICT_5X5_50)):
        diccionario = cv2.aruco.getPredefinedDictionary(familia)
        if hasattr(cv2.aruco, "ArucoDetector"):      # OpenCV 4.7 o superior
            parametros = cv2.aruco.DetectorParameters()
            parametros.adaptiveThreshWinSizeMax = 53      # mas tolerante con poca luz, ruido o poco contraste (por defecto 23)
            parametros.adaptiveThreshWinSizeStep = 4      # (por defecto 10)
            detectar = cv2.aruco.ArucoDetector(diccionario, parametros).detectMarkers
        else:                                        # OpenCV antiguo
            def detectar(imagen_a_revisar, diccionario_usado=diccionario):
                return cv2.aruco.detectMarkers(imagen_a_revisar, diccionario_usado)
        detectores.append((etiqueta, detectar))
    return detectores


def codigo_valido(puntos, familia, numero_id):
    """Descarta lo que no puede ser uno de tus codigos: ID que no usas, muy pequeno o con forma muy deformada."""
    if CODIGOS_PERMITIDOS and int(numero_id) not in CODIGOS_PERMITIDOS.get(familia, set()):
        return False
    lados = [float(np.linalg.norm(puntos[i] - puntos[(i + 1) % 4])) for i in range(4)]
    return min(lados) >= LADO_MINIMO_CODIGO_PX and max(lados) / max(min(lados), 1e-6) <= RELACION_MAXIMA_LADOS_CODIGO


def seguir_codigos(imagen_gris, imagen_camara, detectores, codigos_vistos, momento_actual):
    """Reconoce los codigos, y dibuja su contorno, centro, ID y el recorrido que han hecho.
    Un codigo solo cuenta cuando se ha visto varios cuadros seguidos ("confirmado"): una deteccion suelta es un falso positivo."""
    for familia, detectar in detectores:
        esquinas, numeros_id, _ = detectar(imagen_gris)
        if numeros_id is None:
            continue
        for contorno, numero_id in zip(esquinas, numeros_id.ravel()):
            puntos = contorno.reshape(4, 2)
            if not codigo_valido(puntos, familia, numero_id):
                continue
            clave = (familia, int(numero_id))
            centro = puntos.mean(axis=0)
            codigo = codigos_vistos.setdefault(clave, {"recorrido": deque(maxlen=40), "avistamientos": deque(), "confirmado": False})
            if not codigo["confirmado"] and codigo["recorrido"]:
                lado_codigo = float(np.linalg.norm(puntos[0] - puntos[1]))
                if np.linalg.norm(centro - np.array(codigo["recorrido"][-1])) > 3 * lado_codigo:     # salto: es otra cosa
                    codigo["avistamientos"].clear()
                    codigo["recorrido"].clear()
            codigo["avistamientos"].append(momento_actual)
            while codigo["avistamientos"][0] < momento_actual - SEGUNDOS_PARA_CONFIRMAR_CODIGO:
                codigo["avistamientos"].popleft()
            if len(codigo["avistamientos"]) >= CUADROS_PARA_CONFIRMAR_CODIGO:
                codigo["confirmado"] = True
            codigo["recorrido"].append(tuple(int(valor) for valor in centro))
            codigo["esquinas"] = puntos.astype(np.int32)
            codigo["ultima_vez"] = momento_actual

    for clave in list(codigos_vistos):
        codigo = codigos_vistos[clave]
        olvidar_despues = SEGUNDOS_PARA_OLVIDAR_CODIGO if codigo["confirmado"] else SEGUNDOS_OLVIDAR_CANDIDATO
        if momento_actual - codigo["ultima_vez"] > olvidar_despues:
            del codigos_vistos[clave]
            continue
        if not codigo["confirmado"]:
            continue                                  # todavia podria ser un falso positivo: no se dibuja ni se mide
        visible = momento_actual - codigo["ultima_vez"] <= SEGUNDOS_CODIGO_ACTIVO     # un cuadro sin detectar no es "perdido"
        color_codigo = VERDE if visible else GRIS
        centro_x, centro_y = codigo["recorrido"][-1]
        cv2.polylines(imagen_camara, [codigo["esquinas"]], True, color_codigo, 2, SUAVIZADO_BORDES)
        if len(codigo["recorrido"]) > 1:
            cv2.polylines(imagen_camara, [np.array(codigo["recorrido"], np.int32)], False, AMARILLO, 2, SUAVIZADO_BORDES)
        cv2.circle(imagen_camara, (centro_x, centro_y), 4, ROJO, -1, SUAVIZADO_BORDES)
        etiqueta = f"ID {clave[1]}  ({centro_x}, {centro_y})" if visible else f"ID {clave[1]}  PERDIDO"
        posicion = (int(codigo["esquinas"][:, 0].min()), max(14, int(codigo["esquinas"][:, 1].min()) - 8))
        escribir_texto(imagen_camara, etiqueta, posicion, 0.5, color_codigo, 1, sombra=True)


def rectangulo_del_codigo(esquinas, ancho, alto, margen=8):
    """Area que rodea a un codigo, para medir su movimiento igual que un area de interes."""
    x, y, ancho_codigo, alto_codigo = cv2.boundingRect(esquinas)
    return (max(0, x - margen), max(0, y - margen), min(ancho, x + ancho_codigo + margen), min(alto, y + alto_codigo + margen))


crear_carpeta_registro()

INDICE_CAMARA = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 0
camara = cv2.VideoCapture(INDICE_CAMARA)

print("Midiendo los FPS de la camara, espera unos segundos...")
fps_mostrado, fps_medido_al_inicio, fps_del_controlador = detectar_fps_camara(camara)

ret, primer_cuadro = camara.read()
if not ret:
    camara.release()
    exit()

gris_anterior = cv2.cvtColor(primer_cuadro, cv2.COLOR_BGR2GRAY)
ALTO_CAMARA, ANCHO_CAMARA = gris_anterior.shape

fps_camara = float(fps_mostrado) if fps_mostrado else 30.0

try:
    CONTROLADOR_CAMARA = camara.getBackendName()
except Exception:
    CONTROLADOR_CAMARA = "?"

DATOS_CAMARA = obtener_info_camara(camara, INDICE_CAMARA, CONTROLADOR_CAMARA, ANCHO_CAMARA, ALTO_CAMARA, fps_del_controlador)
DATOS_CAMARA["fps_fijo"] = fps_mostrado
DATOS_CAMARA["fps_inicio"] = fps_medido_al_inicio
imprimir_info_camara(DATOS_CAMARA)
print(f" FPS DE LA CAMARA (fijo): {fps_mostrado}   |   medidos al inicio: {fps_medido_al_inicio:.1f}")

MAXIMO_DE_AREAS = 10
parametros_flujo_optico = dict(
    winSize=(35, 35),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.02),
)

CUADROS_SEGUIDOS_PARA_CONFIRMAR = 2

cuadros_seguidos_con_sismo = 0
SEGUNDOS_MANTENER_ALERTA = 1.5
nivel_mostrado = 0
texto_estado_mostrado = "Normal"
color_mostrado = VERDE
momento_ultimo_pico = 0.0
intensidad_mostrada = 0.0

historial_movimientos = deque(maxlen=max(10, int(fps_camara * 1.2)))
intensidades_recientes = deque(maxlen=max(6, int(fps_camara * SEGUNDOS_DE_INTENSIDAD)))
video_previo_al_sismo = deque(maxlen=int(fps_camara * 2))
grabando = False
grabador_video = None
ruta_video_temporal = ""
fecha_inicio_sismo = ""
hora_inicio_sismo = ""
momento_inicio_sismo = 0.0
momento_ultimo_movimiento = 0.0
nivel_maximo_sismo = 0
cuadros_grabados = 0
muestras_sismo = []

maximo_izquierda = 0.0
maximo_derecha = 0.0
maximo_abajo = 0.0
maximo_arriba = 0.0

SEGUNDOS_GRABADOS_DESPUES = 2.0
posicion_barra_nivel = 0.0
intensidad_suavizada = 0.0
NOMBRE_VENTANA_CAMARA = "Camara - Seguimiento"
NOMBRE_VENTANA_INTERFAZ = "Interfaz - Monitor Sismico"
actualizar_limites_barra(ANCHO_CAMARA, fps_camara)
FONDO_DEL_PANEL = construir_fondo_panel(DATOS_CAMARA)
limites_dibujados = (round(limite_fuerte_actual * 2) / 2, round(limite_terremoto_actual * 2) / 2)
momento_ultimo_redibujo = 0.0
cantidad_sismos = obtener_siguiente_numero_sismo() - 1
if not OPENPYXL_OK:
    print("[Registro] Aviso: falta 'openpyxl' para guardar cada sismo en una hoja de Excel. "
          "Instalalo con:  pip install openpyxl   (mientras tanto, cada sismo se guarda en CSV)")

trayectoria = deque(maxlen=150)
historial_intensidad = deque(maxlen=200)
fps_de_procesamiento = 0.0
momento_cuadro_anterior = time.time()
numero_de_cuadro = 0
personas_detectadas = []

areas = []                   # areas de interes: {"rectangulo": (x1, y1, x2, y2), "t": ultimo movimiento}
inicio_arrastre = fin_arrastre = None
DETECTORES_DE_CODIGOS = crear_detectores_de_codigos()
codigos_vistos = {}
modo = "AREAS"               # "AREAS" (zona de interes + punto manual) o "CODIGO" (movimiento del ArUco); tecla M
gris_actual = gris_anterior.copy()   # el mouse lo usa para tomar la imagen quieta


def finalizar_grabacion():
    global grabando, grabador_video, cantidad_sismos, posicion_acumulada_x, posicion_acumulada_y
    if not grabando or grabador_video is None:
        return

    grabador_video.release()
    grabador_video = None
    grabando = False

    hora_fin_sismo = time.strftime("%H:%M:%S")
    duracion = max(0.1, time.time() - momento_inicio_sismo)
    nombre_nivel = nombre_nivel_para_archivo(nivel_maximo_sismo)
    pico_maximo = max(maximo_derecha, maximo_izquierda, maximo_arriba, maximo_abajo)

    nombre_video = (
        f"sismo_{fecha_inicio_sismo}_{hora_inicio_sismo.replace(':', '-')}_"
        f"{nombre_nivel}_max{pico_maximo:.1f}px.mp4"
    )
    ruta_video = os.path.join(CARPETA_GRABACIONES, nombre_video)

    if os.path.exists(ruta_video_temporal):
        os.replace(ruta_video_temporal, ruta_video)

    numero_sismo = max(obtener_siguiente_numero_sismo(), cantidad_sismos + 1)
    fps_registro = fps_de_procesamiento if fps_de_procesamiento > 5.0 else fps_camara
    datos_registro = (numero_sismo, fecha_inicio_sismo, hora_inicio_sismo, hora_fin_sismo, duracion, nivel_maximo_sismo,
                maximo_izquierda, maximo_derecha, maximo_abajo, maximo_arriba, nombre_video, list(muestras_sismo), ANCHO_CAMARA, fps_registro)

    guardado = None
    if OPENPYXL_OK:
        try:
            guardado = guardar_sismo_en_excel(*datos_registro)
        except Exception as error:
            print(f"[Registro] No se pudo guardar el sismo #{numero_sismo:03d} en Excel: {error}")
    if guardado is None:
        try:
            guardar_sismo_en_csv(*datos_registro)
        except Exception as error:
            print(f"[Registro] No se pudo guardar el sismo #{numero_sismo:03d}: {error}")
    muestras_sismo.clear()
    cantidad_sismos += 1

    posicion_acumulada_x = 0.0
    posicion_acumulada_y = 0.0
    trayectoria.clear()
    historial_movimientos.clear()


def manejar_mouse(evento_mouse, x, y, flags, param):
    """Arrastrar = nueva area de interes. Clic dentro de un area = colocar el punto manual y tomar la imagen QUIETA. Clic derecho = quitar el area."""
    global inicio_arrastre, fin_arrastre
    if modo == "CODIGO":                              # en ese modo no se dibujan areas a mano
        return
    x = max(0, min(x, ANCHO_CAMARA - 1))
    y = max(0, min(y, ALTO_CAMARA - 1))

    if evento_mouse == cv2.EVENT_LBUTTONDOWN:
        inicio_arrastre = fin_arrastre = (x, y)
    elif evento_mouse == cv2.EVENT_MOUSEMOVE and inicio_arrastre:
        fin_arrastre = (x, y)
    elif evento_mouse == cv2.EVENT_LBUTTONUP and inicio_arrastre:
        x_inicial, y_inicial = inicio_arrastre
        inicio_arrastre = fin_arrastre = None
        if abs(x - x_inicial) >= LADO_MINIMO_AREA_PX and abs(y - y_inicial) >= LADO_MINIMO_AREA_PX:
            if len(areas) >= MAXIMO_DE_AREAS:
                areas.pop(0)
            areas.append({"rectangulo": (min(x_inicial, x), min(y_inicial, y), max(x_inicial, x), max(y_inicial, y)), "ultimo_movimiento": 0.0})
        elif abs(x - x_inicial) < 6 and abs(y - y_inicial) < 6:             # clic simple: poner el punto manual
            for area in reversed(areas):
                x1, y1, x2, y2 = area["rectangulo"]
                if x1 <= x <= x2 and y1 <= y <= y2:
                    area["punto"] = (x, y)
                    tomar_referencia_area(area, gris_actual, time.time())
                    break
    elif evento_mouse == cv2.EVENT_RBUTTONDOWN:
        for i in range(len(areas) - 1, -1, -1):
            x1, y1, x2, y2 = areas[i]["rectangulo"]
            if x1 <= x <= x2 and y1 <= y <= y2:
                del areas[i]
                break


cv2.namedWindow(NOMBRE_VENTANA_CAMARA)
cv2.namedWindow(NOMBRE_VENTANA_INTERFAZ)
cv2.setMouseCallback(NOMBRE_VENTANA_CAMARA, manejar_mouse)
cv2.moveWindow(NOMBRE_VENTANA_CAMARA, 30, 40)
cv2.moveWindow(NOMBRE_VENTANA_INTERFAZ, ANCHO_CAMARA + 60, 40)

# ---------- CICLO PRINCIPAL: se repite una vez por cada imagen de la camara ----------
while camara.isOpened():
    # ---------- PASO 1: leer la imagen y pasarla a gris ----------
    ret, imagen_camara = camara.read()
    if not ret:
        break

    momento_actual = time.time()
    segundos_entre_cuadros = momento_actual - momento_cuadro_anterior
    momento_cuadro_anterior = momento_actual
    if segundos_entre_cuadros > 0:
        fps_instantaneo = 1.0 / segundos_entre_cuadros
        fps_de_procesamiento = fps_instantaneo if fps_de_procesamiento == 0.0 else fps_de_procesamiento * 0.92 + fps_instantaneo * 0.08
    gris_actual = cv2.cvtColor(imagen_camara, cv2.COLOR_BGR2GRAY)

    # ---------- PASO 2: buscar personas (cada 3 imagenes) para no confundirlas con objetos ----------
    numero_de_cuadro += 1
    if numero_de_cuadro % 3 == 1:
        personas_detectadas = detectar_personas(gris_actual)

    # ---------- PASO 3: medir cuanto se movieron las areas o los codigos ----------
    movimiento_x, movimiento_y = 0.0, 0.0
    magnitud_medida = 0.0
    objetivos_en_movimiento = 0
    se_mueven_juntos = False
    objetivos_visibles = 0

    if modo == "CODIGO":
        seguir_codigos(gris_actual, imagen_camara, DETECTORES_DE_CODIGOS, codigos_vistos, momento_actual)
        # se toleran unas decimas sin detectarlo (ruido, poca luz o imagen borrosa al sacudir)
        codigos_activos = [codigo for codigo in codigos_vistos.values() if codigo["confirmado"] and momento_actual - codigo["ultima_vez"] < SEGUNDOS_CODIGO_ACTIVO]
        objetivos = [{"rectangulo": rectangulo_del_codigo(codigo["esquinas"], ANCHO_CAMARA, ALTO_CAMARA)}
                     for codigo in codigos_activos]
        personas = []    # un codigo reconocido es un objeto: no se descarta por personas
    else:
        # (si la camara se mueve por un sismo cambia todo el borde de la imagen: no se usa ese filtro; una persona
        #  delante del punto se descarta porque tapa la ventana que se sigue)
        objetivos, personas = areas, personas_detectadas

    # las areas por donde esta pasando alguien no se miden
    objetivos_libres = [o for o in objetivos
                        if momento_actual - o.get("momento_ocupada", 0.0) >= SEGUNDOS_IGNORAR_AREA]
    if objetivos_libres:
        magnitud_medida, desplazamiento_x, desplazamiento_y, objetivos_en_movimiento, se_mueven_juntos, objetivos_visibles = medir_movimiento_conjunto(
            gris_anterior, gris_actual, objetivos_libres, personas, parametros_flujo_optico,
            contra_referencia=(modo == "AREAS"), momento=momento_actual)
        if abs(desplazamiento_x) >= MOVIMIENTO_MINIMO_PX:
            movimiento_x = desplazamiento_x
        if abs(desplazamiento_y) >= MOVIMIENTO_MINIMO_PX:
            movimiento_y = desplazamiento_y

    historial_movimientos.append((movimiento_x, movimiento_y))

    if modo == "AREAS":
        for numero, area in enumerate(areas, start=1):
            nombre_area, rectangulo = f"AREA {numero}", area["rectangulo"]
            if momento_actual - area.get("momento_ocupada", 0.0) < SEGUNDOS_IGNORAR_AREA:
                cv2.rectangle(imagen_camara, rectangulo[:2], rectangulo[2:], GRIS, 2)
                tapada_desde = area.get("tapada_desde")
                aviso_c = " - pulsa C si algo se quedo encima" if tapada_desde is not None and momento_actual - tapada_desde > SEGUNDOS_AVISO_PULSA_C else ""
                escribir_texto(imagen_camara, f"{nombre_area}: TAPADA (no cuenta){aviso_c}",
                               (rectangulo[0] + 4, max(14, rectangulo[1] - 8)), 0.5, GRIS, 1, sombra=True)
                continue
            if "referencia" not in area:
                cv2.rectangle(imagen_camara, rectangulo[:2], rectangulo[2:], AMARILLO, 2)
                escribir_texto(imagen_camara, f"{nombre_area}: HAZ CLIC DENTRO PARA PONER EL PUNTO (con todo quieto)",
                               (rectangulo[0] + 4, max(14, rectangulo[1] - 8)), 0.5, AMARILLO, 1, sombra=True)
                continue
            hay_movimiento = (momento_actual - area["ultimo_movimiento"]) < SEGUNDOS_AVISO_AREA
            color_area = ROJO if hay_movimiento else VERDE
            parche_x, parche_y, lado = area["parche"]
            desplazamiento_x, desplazamiento_y = area["mostrado"]
            ventana_x, ventana_y = int(round(parche_x + desplazamiento_x)), int(round(parche_y + desplazamiento_y))
            cv2.rectangle(imagen_camara, (ventana_x, ventana_y), (ventana_x + lado, ventana_y + lado), CIAN, 1)   # lo que se sigue
            punto_x, punto_y = area["punto"]
            actual_x, actual_y = punto_x + desplazamiento_x, punto_y + desplazamiento_y
            cv2.circle(imagen_camara, (int(round(actual_x * 16)), int(round(actual_y * 16))), 2 * 16, BLANCO, -1, SUAVIZADO_BORDES, 4)                       # el punto: pequeño y blanco
            cv2.rectangle(imagen_camara, rectangulo[:2], rectangulo[2:], color_area, 2)
            if area["sin_detalle"]:
                texto_area, color_texto = f"{nombre_area}: SIN DETALLE - pon el punto sobre un objeto", AMARILLO
            elif area["umbral_amplitud"] is None:
                texto_area, color_texto = f"{nombre_area}: CALIBRANDO RUIDO - no muevas nada", AMARILLO
            else:
                texto_area = f"{nombre_area}: " + ("EN MOVIMIENTO" if hay_movimiento else "QUIETA")
                color_texto = color_area
            escribir_texto(imagen_camara, texto_area, (rectangulo[0] + 4, max(14, rectangulo[1] - 8)), 0.5, color_texto, 1, sombra=True)
    if inicio_arrastre:
        cv2.rectangle(imagen_camara, inicio_arrastre, fin_arrastre, BLANCO, 1)

    nombre_modo = {"AREAS": "AREA DE INTERES", "CODIGO": "DETECTOR DE ARUCO"}[modo]
    escribir_texto(imagen_camara, f"MODO: {nombre_modo}  (M = cambiar)", (10, ALTO_CAMARA - 12), 0.5, BLANCO, 1, sombra=True)

    # ---------- PASO 4: decidir si es sismo y de que nivel ----------
    cantidad_objetivos = len(objetivos)
    magnitud_movimiento = magnitud_medida
    oscilaciones = contar_cambios_de_sentido(historial_movimientos, MOVIMIENTO_MINIMO_PX)

    es_movimiento_sismico = decidir_si_es_sismo(
        se_mueven_juntos, magnitud_movimiento, objetivos_en_movimiento, objetivos_visibles, cantidad_objetivos, oscilaciones, nivel_mostrado > 0
    )

    if es_movimiento_sismico:
        cuadros_seguidos_con_sismo += 1
    else:
        cuadros_seguidos_con_sismo = 0

    intensidad_actual = magnitud_movimiento if cuadros_seguidos_con_sismo >= CUADROS_SEGUIDOS_PARA_CONFIRMAR else 0.0

    intensidades_recientes.append(intensidad_actual)
    intensidad_sostenida = calcular_intensidad_sostenida(intensidades_recientes)
    actualizar_limites_barra(ANCHO_CAMARA, fps_de_procesamiento if fps_de_procesamiento > 5.0 else fps_camara)
    limites_nuevos = (round(limite_fuerte_actual * 2) / 2, round(limite_terremoto_actual * 2) / 2)
    if limites_nuevos != limites_dibujados and (momento_actual - momento_ultimo_redibujo) > 1.0:
        FONDO_DEL_PANEL = construir_fondo_panel(DATOS_CAMARA)
        limites_dibujados = limites_nuevos
        momento_ultimo_redibujo = momento_actual

    if cantidad_objetivos == 0:
        intensidades_recientes.clear()
        intensidad_sostenida = 0.0
        nivel_mostrado = 0
        texto_estado_mostrado = "Sin Areas - EN ESPERA" if modo == "AREAS" else "Sin Codigos - EN ESPERA"
        color_mostrado = GRIS
        intensidad_mostrada = 0.0
        cuadros_seguidos_con_sismo = 0
    else:
        if es_movimiento_sismico:
            posicion_acumulada_x += movimiento_x
            posicion_acumulada_y += movimiento_y

        fps_referencia = fps_de_procesamiento if fps_de_procesamiento > 5.0 else fps_camara
        estado_actual, color_actual, nivel_actual = clasificar_nivel(intensidad_sostenida, ANCHO_CAMARA, fps_referencia)

        if nivel_actual >= nivel_mostrado and nivel_actual > 0:
            nivel_mostrado = nivel_actual
            texto_estado_mostrado = estado_actual
            color_mostrado = color_actual
            intensidad_mostrada = max(intensidad_mostrada, intensidad_sostenida)
            momento_ultimo_pico = momento_actual
        elif nivel_mostrado > 0:
            if intensidad_sostenida >= intensidad_mostrada * 0.6:
                intensidad_mostrada = intensidad_sostenida
            if (momento_actual - momento_ultimo_pico) > SEGUNDOS_MANTENER_ALERTA:
                nivel_mostrado = nivel_actual
                texto_estado_mostrado = estado_actual
                color_mostrado = color_actual
                intensidad_mostrada = intensidad_sostenida
                if nivel_actual > 0:
                    momento_ultimo_pico = momento_actual
        elif nivel_mostrado == 0:
            texto_estado_mostrado = estado_actual
            color_mostrado = color_actual
            intensidad_mostrada = intensidad_sostenida

    # ---------- PASO 5: dibujar el panel ----------
    paso_barra = min(0.25, max(1e-3, segundos_entre_cuadros))
    if intensidad_sostenida > intensidad_suavizada:
        suavizado_barra = SUAVIZADO_SUBIDA_BARRA_S
    else:
        suavizado_barra = SUAVIZADO_BAJADA_BARRA_S if nivel_mostrado > 0 else SUAVIZADO_BAJADA_NORMAL_S
    intensidad_suavizada += (intensidad_sostenida - intensidad_suavizada) * (1.0 - math.exp(-paso_barra / suavizado_barra))
    if intensidad_sostenida <= 0.0 and intensidad_suavizada < 0.03:
        intensidad_suavizada = 0.0
    intensidad_barra = intensidad_suavizada
    posicion_barra_nivel = posicion_en_barra_nivel(intensidad_barra)

    trayectoria.append((posicion_acumulada_x, posicion_acumulada_y))
    historial_intensidad.append(intensidad_barra)

    panel = FONDO_DEL_PANEL.copy()
    dibujar_panel(
        panel, trayectoria, historial_intensidad, texto_estado_mostrado, nivel_mostrado, color_mostrado,
        posicion_barra_nivel, momento_actual, posicion_acumulada_x, posicion_acumulada_y, intensidad_barra, DATOS_CAMARA,
        cantidad_objetivos, grabando, (momento_actual - momento_inicio_sismo) if grabando else 0.0,
        (maximo_izquierda, maximo_derecha, maximo_abajo, maximo_arriba), cantidad_sismos
    )

    # ---------- PASO 6: grabar video y datos mientras dure el sismo ----------
    if nivel_mostrado > 0:
        momento_ultimo_movimiento = momento_actual
        if not grabando:
            grabando = True
            fecha_inicio_sismo = time.strftime("%Y-%m-%d")
            hora_inicio_sismo = time.strftime("%H:%M:%S")
            momento_inicio_sismo = momento_actual
            nivel_maximo_sismo = nivel_mostrado
            muestras_sismo.clear()

            maximo_izquierda = abs(min(0.0, posicion_acumulada_x))
            maximo_derecha = max(0.0, posicion_acumulada_x)
            maximo_abajo = abs(min(0.0, posicion_acumulada_y))
            maximo_arriba = max(0.0, posicion_acumulada_y)

            ruta_video_temporal = os.path.join(CARPETA_GRABACIONES, f"grabando_{int(momento_actual)}.mp4")
            codec_video = cv2.VideoWriter_fourcc(*"mp4v")
            grabador_video = cv2.VideoWriter(ruta_video_temporal, codec_video, fps_camara, (ANCHO_CAMARA, ALTO_CAMARA))

            cuadros_grabados = len(video_previo_al_sismo)
            for cuadro_previo in video_previo_al_sismo:
                grabador_video.write(cuadro_previo)
            video_previo_al_sismo.clear()
        else:
            if nivel_mostrado > nivel_maximo_sismo:
                nivel_maximo_sismo = nivel_mostrado

            if posicion_acumulada_x < 0 and abs(posicion_acumulada_x) > maximo_izquierda:
                maximo_izquierda = abs(posicion_acumulada_x)
            if posicion_acumulada_x > 0 and posicion_acumulada_x > maximo_derecha:
                maximo_derecha = posicion_acumulada_x
            if posicion_acumulada_y < 0 and abs(posicion_acumulada_y) > maximo_abajo:
                maximo_abajo = abs(posicion_acumulada_y)
            if posicion_acumulada_y > 0 and posicion_acumulada_y > maximo_arriba:
                maximo_arriba = posicion_acumulada_y

        muestras_sismo.append((
            momento_actual - momento_inicio_sismo,
            movimiento_x if es_movimiento_sismico else 0.0,
            movimiento_y if es_movimiento_sismico else 0.0,
            magnitud_movimiento if es_movimiento_sismico else 0.0,
            intensidad_sostenida, posicion_acumulada_x, posicion_acumulada_y,
            cuadros_grabados / float(fps_camara),
        ))

        if grabador_video is not None:
            grabador_video.write(imagen_camara)
            cuadros_grabados += 1
    else:
        if grabando:
            if grabador_video is not None:
                grabador_video.write(imagen_camara)
            if (momento_actual - momento_ultimo_movimiento) >= SEGUNDOS_GRABADOS_DESPUES:
                finalizar_grabacion()
        else:
            video_previo_al_sismo.append(imagen_camara.copy())

    if nivel_mostrado > 0:
        cv2.rectangle(imagen_camara, (0, 0), (ANCHO_CAMARA - 1, ALTO_CAMARA - 1), color_mostrado, 6)

    cv2.imshow(NOMBRE_VENTANA_CAMARA, imagen_camara)
    cv2.imshow(NOMBRE_VENTANA_INTERFAZ, panel)

    gris_anterior = gris_actual.copy()

    # ---------- PASO 7: leer el teclado ----------
    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord("q"):
        break
    if tecla in (ord("m"), ord("M")):
        modo = {"AREAS": "CODIGO", "CODIGO": "AREAS"}[modo]
        inicio_arrastre = fin_arrastre = None
        codigos_vistos.clear()
        historial_movimientos.clear()
        intensidades_recientes.clear()
        cuadros_seguidos_con_sismo = 0
    if tecla == ord("z"):
        areas.clear()
    if tecla in (ord("+"), ord("="), ord("-"), ord("_")):          # tamano de la ventana que sigue al punto
        lado_parche = max(LADO_PARCHE_MIN, min(LADO_PARCHE_MAX, lado_parche + (PASO_LADO_PARCHE if tecla in (ord("+"), ord("=")) else -PASO_LADO_PARCHE)))
        for area in areas:
            if "referencia" in area:
                tomar_referencia_area(area, gris_actual, momento_actual)
    if tecla in (ord("c"), ord("C")):                 # nueva imagen quieta de todas las areas
        for area in areas:
            if "referencia" in area:
                tomar_referencia_area(area, gris_actual, momento_actual)
    if tecla == ord("r"):
        posicion_acumulada_x = 0.0
        posicion_acumulada_y = 0.0
        trayectoria.clear()
        historial_movimientos.clear()

if grabando:
    finalizar_grabacion()

camara.release()
cv2.destroyAllWindows()
