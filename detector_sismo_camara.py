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

FUENTE = cv2.FONT_HERSHEY_DUPLEX
AA = cv2.LINE_AA
COLORES_SEGMENTOS = (VERDE, AMARILLO, NARANJA, ROJO)

# Camara FIJA: sensibilidad calibrada para movimiento de objetos (px por cuadro).
UMBRAL_MOVIMIENTO_EJE = 0.12
UMBRAL_FUERTE_PX = 4.5
UMBRAL_TERREMOTO_PX = 12.0

# Parametros anti-falsos positivos (personas caminando u objetos pasando por encima)
PORCENTAJE_CONSENSO = 0.55      # Al menos 55% de los puntos visibles deben moverse juntos
MAX_DISPERSION_VECTOR = 3.0     # Tolerancia (px) de diferencia entre puntos para movimiento rigido
MIN_INVERSIONES_SISMO = 2       # Cambios de sentido (vaiven) requeridos para confirmar sismo
MIN_PUNTOS_COLECTIVOS = 1       # Puntos minimos que deben moverse juntos
MIN_FRACCION_VISIBLE = 0.5      # Fraccion minima de puntos NO tapados para poder evaluar un sismo

# Parametros de oclusion (persona / mano / objeto que tapa un punto)
ERROR_FB_MAX = 2.0              # Error (px) maximo de flujo ida-y-vuelta; si es mayor el punto esta tapado
UMBRAL_RECUPERACION = 0.60      # Parecido minimo con el patron ORIGINAL para reenganchar un punto tapado
CUADROS_RECUPERACION = 8        # Cuadros seguidos viendo el patron original antes de reenganchar
UMBRAL_ACTUALIZAR_PATRON = 0.75 # Solo se aprende el patron nuevo si aun se parece mucho al original
# Barra de intensidad: sigue la ENVOLVENTE del movimiento (no el valor de un solo cuadro)
VENTANA_ENVOLVENTE_S = 0.5      # Ventana (s) para medir la intensidad sostenida del sismo
PERCENTIL_ENVOLVENTE = 80       # Ignora picos de un solo cuadro y huecos de un cuadro
TAU_SUBIDA_BARRA = 0.08         # s: la barra sube rapido...
TAU_BAJADA_BARRA = 0.25         # s: ...y baja suave
TAU_BAJADA_NORMAL = 0.10        # s: baja rapido cuando el estado ya volvio a Normal

MARGEN_CENTRO_X = 0.20          # Los puntos automaticos (tecla C) solo se ubican en el centro de la imagen:
MARGEN_CENTRO_Y = 0.20          # se descarta este % de cada borde (0.20 = usa el 60% central en cada eje)
UMBRAL_COLOR = 45.0             # Distancia maxima (BGR) entre el color medio del patron y el de la imagen (siguiendo)
UMBRAL_COLOR_RECUPERACION = 32.0  # Mas estricto para REENGANCHAR un punto perdido (evita pegarse a una mano o la pared)

CARPETA_GRABACIONES = "grabaciones_sismos"
ARCHIVO_REGISTRO_CSV = os.path.join(CARPETA_GRABACIONES, "registro_sismos.csv")
ARCHIVO_REGISTRO_XLSX = os.path.join(CARPETA_GRABACIONES, "registro_sismos.xlsx")   # 1 hoja por sismo
ARCHIVO_REGISTRO_ANTERIOR = os.path.join(CARPETA_GRABACIONES, "registro_sismos_formato_anterior.csv")
ARCHIVO_REGISTRO_PENDIENTE = os.path.join(CARPETA_GRABACIONES, "registro_sismos_pendiente.csv")
# Separador decimal de los CSV. "," para Excel en espanol (Chile, España...), "." si tu Excel usa punto.
CSV_DECIMAL = ","

pos_total_x = 0.0
pos_total_y = 0.0

# Detector HOG para identificar personas y no tratarlas como objetos ni sismo
hog_persona = cv2.HOGDescriptor()
hog_persona.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())


def mezclar(a, b, k):
    return tuple(int(a[i] * (1 - k) + b[i] * k) for i in range(3))


def oscurecer(c, k):
    return tuple(int(v * k) for v in c)


@lru_cache(maxsize=128)
def _mascara(h, w, r):
    r = max(1, min(r, h // 2, w // 2))
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (r, 0), (w - 1 - r, h - 1), 255, -1)
    cv2.rectangle(m, (0, r), (w - 1, h - 1 - r), 255, -1)
    for cx, cy in ((r, r), (w - 1 - r, r), (r, h - 1 - r), (w - 1 - r, h - 1 - r)):
        cv2.circle(m, (cx, cy), r, 255, -1, AA)
    return (m.astype(np.float32) / 255.0)[:, :, None]


@lru_cache(maxsize=128)
def _borde(h, w, r):
    externo = _mascara(h, w, r)
    interno = np.zeros_like(externo)
    if h > 4 and w > 4:
        interno[1:-1, 1:-1] = _mascara(h - 2, w - 2, max(1, r - 1))
    return np.clip(externo - interno, 0, 1)


def ancho_texto(s, escala, grosor=1, espaciado=0):
    if espaciado == 0:
        return cv2.getTextSize(s, FUENTE, escala, grosor)[0][0]
    return sum(cv2.getTextSize(c, FUENTE, escala, grosor)[0][0] for c in s) + espaciado * (len(s) - 1)


def texto(img, s, org, escala, color, grosor=1, espaciado=0, ancla="izq", sombra=False):
    x, y = org
    tw = ancho_texto(s, escala, grosor, espaciado)
    if ancla == "der":
        x -= tw
    elif ancla == "centro":
        x -= tw // 2

    def dibujar(dx_t, dy_t, col, gr):
        if espaciado == 0:
            cv2.putText(img, s, (x + dx_t, y + dy_t), FUENTE, escala, col, gr, AA)
        else:
            cx = x + dx_t
            for c in s:
                cv2.putText(img, c, (cx, y + dy_t), FUENTE, escala, col, gr, AA)
                cx += cv2.getTextSize(c, FUENTE, escala, grosor)[0][0] + espaciado

    if sombra:
        dibujar(1, 2, (10, 10, 10), grosor + 1)
    dibujar(0, 0, color, grosor)
    return tw


def barra(img, x, y, w, h, color):
    r = h // 2
    if w <= h:
        cv2.circle(img, (x + r, y + r), r, color, -1, AA)
        return
    cv2.rectangle(img, (x + r, y), (x + w - r - 1, y + h - 1), color, -1)
    cv2.circle(img, (x + r, y + r), r, color, -1, AA)
    cv2.circle(img, (x + w - r - 1, y + r), r, color, -1, AA)


_U_FUERTE = UMBRAL_FUERTE_PX
_U_TERR = UMBRAL_TERREMOTO_PX


def umbrales_efectivos(ancho_img, fps):
    """Umbrales (px/cuadro) de 'fuerte' y 'terremoto' que de verdad usa la clasificacion segun resolucion y fps."""
    k = float(max(1, ancho_img)) / (max(1.0, float(fps)) * 100.0)
    return min(UMBRAL_FUERTE_PX, 8.0 * k), min(UMBRAL_TERREMOTO_PX, 22.0 * k)


def actualizar_umbrales_gauge(ancho_img, fps):
    """Alinea los segmentos de la barra con los niveles reales (antes la barra podia mostrar 'naranja' con TERREMOTO)."""
    global _U_FUERTE, _U_TERR
    _U_FUERTE, _U_TERR = umbrales_efectivos(ancho_img, fps)


def pos_gauge(v):
    """0-1: sin movimiento | 1-2: leve | 2-3: fuerte | 3-4: terremoto."""
    u = UMBRAL_MOVIMIENTO_EJE
    if v <= 0.0:
        return 0.0
    if v < u:
        return v / u
    if v < _U_FUERTE:
        return 1.0 + math.sqrt((v - u) / max(0.01, _U_FUERTE - u))
    if v < _U_TERR:
        return 2.0 + (v - _U_FUERTE) / max(0.01, _U_TERR - _U_FUERTE)
    return min(4.0, 3.0 + (v - _U_TERR) / 9.0)


def envolvente_intensidad(ventana):
    """Intensidad sostenida del movimiento: percentil de los ultimos cuadros (robusto a picos y huecos)."""
    if len(ventana) == 0:
        return 0.0
    return float(np.percentile(np.fromiter(ventana, dtype=float), PERCENTIL_ENVOLVENTE))


@lru_cache(maxsize=4)
def _vineta(h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    a = np.clip((d - 0.50) / 0.90, 0, 1) ** 1.5
    return (a * 255).astype(np.uint8)


def vineta_alerta(frame, color, fuerza):
    h, w = frame.shape[:2]
    a = cv2.convertScaleAbs(_vineta(h, w), alpha=fuerza)
    inv = cv2.cvtColor(255 - a, cv2.COLOR_GRAY2BGR)
    base = cv2.multiply(frame, inv, scale=1 / 255.0)
    tinte = cv2.merge([cv2.convertScaleAbs(a, alpha=c / 255.0) for c in color])
    frame[:] = cv2.add(base, tinte)


# =============================================================================
#  DETECCION DE LA CAMARA EN USO
# =============================================================================
def _ascii(s):
    """El texto de OpenCV (Hershey) no soporta tildes ni enie: se normaliza a ASCII."""
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii").strip()


def _ejecutar(cmd, timeout=8):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, errors="ignore")
        return r.stdout
    except Exception:
        return ""


def detectar_nombre_camara(indice):
    try:
        from pygrabber.dshow_graph import FilterGraph
        nombres = FilterGraph().get_input_devices()
        if 0 <= indice < len(nombres):
            return _ascii(nombres[indice]), True
    except Exception:
        pass

    try:
        from cv2_enumerate_cameras import enumerate_cameras
        for c in enumerate_cameras():
            if c.index % 100 == indice:
                return _ascii(c.name), True
    except Exception:
        pass

    sistema = platform.system()
    if sistema == "Linux":
        try:
            with open(f"/sys/class/video4linux/video{indice}/name", encoding="utf-8", errors="ignore") as f:
                nombre = _ascii(f.read())
                if nombre:
                    return nombre, True
        except Exception:
            pass
    elif sistema == "Windows":
        salida = _ejecutar([
            "powershell", "-NoProfile", "-Command",
            "Get-PnpDevice -Class Camera,Image -Status OK | Select-Object -ExpandProperty FriendlyName",
        ])
        nombres = [_ascii(l) for l in salida.splitlines() if l.strip()]
        if nombres:
            return nombres[min(indice, len(nombres) - 1)], len(nombres) == 1
    elif sistema == "Darwin":
        salida = _ejecutar(["system_profiler", "SPCameraDataType"])
        nombres = [_ascii(l.strip().rstrip(":")) for l in salida.splitlines()
                   if l.startswith("    ") and not l.startswith("     ") and l.strip().endswith(":")]
        if nombres:
            return nombres[min(indice, len(nombres) - 1)], len(nombres) == 1

    return None, False


def leer_prop(cap, prop):
    try:
        v = cap.get(prop)
    except Exception:
        return None
    if v is None or math.isnan(v) or v == -1.0:
        return None
    return float(v)


def decodificar_fourcc(valor):
    if valor is None or int(valor) <= 0:
        return "N/D"
    n = int(valor)
    s = "".join(chr((n >> (8 * i)) & 0xFF) for i in range(4))
    return s.strip().upper() if s.isprintable() and s.strip() else "N/D"


def relacion_aspecto(w, h):
    conocidas = ((16, 9, "16:9"), (4, 3, "4:3"), (16, 10, "16:10"), (3, 2, "3:2"),
                 (5, 4, "5:4"), (21, 9, "21:9"), (1, 1, "1:1"))
    r = w / float(h)
    for a, b, nombre in conocidas:
        if abs(r - a / b) < 0.02:
            return nombre
    return f"{r:.2f}:1"


def _fmt(v):
    if v is None:
        return "N/D"
    return f"{v:.2f}".rstrip("0").rstrip(".") or "0"


def obtener_info_camara(cap, indice, backend, w, h, fps_rep):
    nombre, exacto = detectar_nombre_camara(indice)

    fourcc = decodificar_fourcc(leer_prop(cap, cv2.CAP_PROP_FOURCC))

    af = leer_prop(cap, cv2.CAP_PROP_AUTOFOCUS)
    enfoque = "N/D" if af is None else ("AUTO" if af >= 1 else "MANUAL")

    wb_k = leer_prop(cap, cv2.CAP_PROP_WB_TEMPERATURE)
    wb_auto = leer_prop(cap, cv2.CAP_PROP_AUTO_WB)
    if wb_k and wb_k > 0:
        balance = f"{wb_k:.0f} K"
    elif wb_auto and wb_auto >= 1:
        balance = "AUTO"
    else:
        balance = "N/D"

    props = [
        ("RESOLUCION", f"{w} x {h}"),
        ("RELACION", relacion_aspecto(w, h)),
        ("MEGAPIXELES", f"{w * h / 1e6:.2f} MP"),
        ("FORMATO (FOURCC)", fourcc),
        ("BRILLO", _fmt(leer_prop(cap, cv2.CAP_PROP_BRIGHTNESS))),
        ("CONTRASTE", _fmt(leer_prop(cap, cv2.CAP_PROP_CONTRAST))),
        ("SATURACION", _fmt(leer_prop(cap, cv2.CAP_PROP_SATURATION))),
        ("EXPOSICION", _fmt(leer_prop(cap, cv2.CAP_PROP_EXPOSURE))),
        ("ENFOQUE", enfoque),
        ("BALANCE BLANCOS", balance),
    ]
    return {
        "nombre": nombre or "CAMARA GENERICA",
        "nombre_detectado": nombre is not None,
        "nombre_exacto": exacto,
        "indice": indice,
        "backend": _ascii(backend) or "?",
        "ancho": w,
        "alto": h,
        "fps_nominal": fps_rep,
        "props": props,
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
    for etiqueta, valor in info["props"]:
        print(f"   {etiqueta:<18} {valor}")
    print("=" * 52)


# =============================================================================
#  INTERFAZ  (ventana "Monitor Sismico")
# =============================================================================
W_UI, H_UI = 1200, 700
M, G = 24, 16

R_ESTADO = (M, 96, 640, 176)
R_EJE_X = (M, 288, 312, 100)
R_EJE_Y = (M + 328, 288, 312, 100)
R_TRAY = (M, 404, 312, 256)
R_EVENTO = (M + 328, 404, 312, 256)
R_CAM = (680, 96, 496, 340)
R_INT = (680, 452, 496, 208)
R_RELOJ = (W_UI - M - 170, M, 170, 56)

FONDO_ARRIBA = (46, 31, 21)
FONDO_ABAJO = (15, 10, 7)
CARD = (44, 31, 23)
CARD_OSCURA = (31, 21, 15)
CARD_BORDE = (88, 70, 55)
GRIS_TENUE = (122, 110, 102)

GAUGE_X, GAUGE_Y, GAUGE_H, HUECO = R_ESTADO[0] + 28, R_ESTADO[1] + R_ESTADO[3] - 58, 12, 6
GAUGE_W = R_ESTADO[2] - 56
SEG_W = (GAUGE_W - 3 * HUECO) // 4
PLOT_TRAY = (R_TRAY[0] + 20, R_TRAY[1] + 48, R_TRAY[2] - 40, R_TRAY[3] - 48 - 20)
PLOT_INT = (R_INT[0] + 24, R_INT[1] + 46, R_INT[2] - 48, R_INT[3] - 46 - 22)


def fondo_interfaz(h, w):
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    xx = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
    base = np.array(FONDO_ARRIBA, np.float32) * (1 - yy) + np.array(FONDO_ABAJO, np.float32) * yy
    base = base * (1 - 0.30 * np.abs(xx - 0.5) * 2)
    base = np.clip(base, 0, 255).astype(np.uint8)
    sub = base[14::28, 14::28].astype(np.int16) + 9
    base[14::28, 14::28] = np.clip(sub, 0, 255).astype(np.uint8)
    return base


def tarjeta(img, x, y, w, h, r=16, relleno=CARD, borde=CARD_BORDE, alpha=0.93, brillo=0.07):
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return
    w, h = x1 - x0, y1 - y0
    roi = img[y0:y1, x0:x1]
    m = _mascara(h, w, r) * alpha
    grad = np.linspace(1.0 + brillo, 1.0 - brillo, h, dtype=np.float32)[:, None, None]
    fill = np.array(relleno, np.float32)[None, None, :] * grad
    out = roi.astype(np.float32) * (1 - m) + fill * m
    b = _borde(h, w, r)
    out = out * (1 - b) + np.array(borde, np.float32) * b
    roi[:] = np.clip(out, 0, 255).astype(np.uint8)


def titulo_tarjeta(img, x, y, s, acento=CIAN):
    cv2.rectangle(img, (x + 20, y + 17), (x + 23, y + 30), acento, -1)
    texto(img, s, (x + 33, y + 29), 0.40, GRIS, 1, espaciado=2)


def recortar(s, escala, max_w, grosor=1):
    if ancho_texto(s, escala, grosor) <= max_w:
        return s
    while len(s) > 1 and ancho_texto(s + "...", escala, grosor) > max_w:
        s = s[:-1]
    return s.rstrip() + "..."


def chip(img, x, y, s, color, h=26, ancla="izq", punto=True, pulso=1.0, esc=0.36):
    tw = ancho_texto(s, esc, 1, 1)
    w = tw + 28 + (16 if punto else 0)
    w = ((w + 7) // 8) * 8
    if ancla == "der":
        x -= w
    tarjeta(img, x, y, w, h, h // 2, relleno=mezclar(CARD_OSCURA, color, 0.24),
            borde=mezclar(CARD_OSCURA, color, 0.70), alpha=0.97, brillo=0.0)
    tx = x + 14
    if punto:
        cv2.circle(img, (tx + 4, y + h // 2), 4, mezclar(oscurecer(color, 0.45), color, pulso), -1, AA)
        tx += 16
    texto(img, s, (tx, y + h // 2 + 4), esc, BLANCO, 1, espaciado=1)
    return w


def logo(img, cx, cy, r, color):
    cv2.circle(img, (cx, cy), r, mezclar(FONDO_ABAJO, color, 0.14), -1, AA)
    cv2.circle(img, (cx, cy), r, mezclar(FONDO_ABAJO, color, 0.75), 2, AA)
    pts = ((-0.68, 0.0), (-0.38, 0.0), (-0.22, -0.55), (0.0, 0.62), (0.20, -0.38), (0.36, 0.0), (0.68, 0.0))
    poly = np.array([(int(cx + px * r), int(cy + py * r * 0.9)) for px, py in pts], np.int32)
    cv2.polylines(img, [poly], False, color, 2, AA)


def icono_camara(img, x, y, w, h, color):
    col_fondo = mezclar(CARD, color, 0.14)
    cv2.rectangle(img, (x + 2, y + 6), (x + w, y + h), col_fondo, -1, AA)
    cv2.rectangle(img, (x + 2, y + 6), (x + w, y + h), mezclar(CARD, color, 0.85), 2, AA)
    cv2.rectangle(img, (x + w // 2 - 7, y + 1), (x + w // 2 + 7, y + 6), mezclar(CARD, color, 0.85), -1, AA)
    cv2.circle(img, (x + w // 2 + 1, y + 6 + (h - 6) // 2), (h - 6) // 3 + 2, mezclar(CARD, color, 0.85), 2, AA)
    cv2.circle(img, (x + w // 2 + 1, y + 6 + (h - 6) // 2), 3, color, -1, AA)


def flecha_dir(img, cx, cy, r, d, color):
    cv2.circle(img, (cx, cy), r, mezclar(CARD, color, 0.16), -1, AA)
    cv2.circle(img, (cx, cy), r, mezclar(CARD, color, 0.75), 1, AA)
    if d == "cero":
        cv2.circle(img, (cx, cy), 3, color, -1, AA)
        return
    v = {"der": (1, 0), "izq": (-1, 0), "arr": (0, -1), "abj": (0, 1)}[d]
    a = int(r * 0.55)
    cv2.arrowedLine(img, (cx - v[0] * a, cy - v[1] * a), (cx + v[0] * a, cy + v[1] * a),
                    color, 2, AA, tipLength=0.55)


def construir_base(info):
    img = fondo_interfaz(H_UI, W_UI).copy()

    logo(img, M + 28, M + 28, 25, CIAN)
    texto(img, "MONITOR SISMICO", (M + 70, M + 27), 0.92, BLANCO, 1, espaciado=3, sombra=True)
    texto(img, "CAMARA FIJA  |  SOLO OBJETOS (SIN PERSONAS)", (M + 71, M + 48), 0.36, GRIS, 1, espaciado=2)

    for rect in (R_RELOJ, R_ESTADO, R_EJE_X, R_EJE_Y, R_TRAY, R_EVENTO, R_CAM, R_INT):
        tarjeta(img, *rect, r=14 if rect is R_RELOJ else 18)

    x, y, w, h = R_ESTADO
    titulo_tarjeta(img, x, y, "NIVEL DE ACTIVIDAD")
    for i, col in enumerate(COLORES_SEGMENTOS):
        sx = GAUGE_X + i * (SEG_W + HUECO)
        barra(img, sx, GAUGE_Y, SEG_W, GAUGE_H, mezclar(CARD, col, 0.26))
        texto(img, ("ESTABLE", "LEVE", "FUERTE", "TERREMOTO")[i], (sx + SEG_W // 2, GAUGE_Y + GAUGE_H + 19),
              0.33, mezclar(GRIS_TENUE, col, 0.45), 1, espaciado=1, ancla="centro")
    texto(img, "0", (GAUGE_X, GAUGE_Y - 8), 0.34, GRIS_TENUE, 1)
    for i, etiqueta in enumerate((f"{UMBRAL_MOVIMIENTO_EJE:g}", f"{_U_FUERTE:.1f}", f"{_U_TERR:.1f}"), start=1):
        texto(img, etiqueta, (GAUGE_X + i * (SEG_W + HUECO) - HUECO // 2, GAUGE_Y - 8), 0.34, GRIS_TENUE, 1,
              ancla="centro")

    titulo_tarjeta(img, R_EJE_X[0], R_EJE_X[1], "EJE X   IZQUIERDA / DERECHA")
    titulo_tarjeta(img, R_EJE_Y[0], R_EJE_Y[1], "EJE Y   ABAJO / ARRIBA")

    titulo_tarjeta(img, R_TRAY[0], R_TRAY[1], "TRAYECTORIA (X, Y)")
    ax0, ay0, aw, ah = PLOT_TRAY
    cx, cy = ax0 + aw // 2, ay0 + ah // 2
    cv2.rectangle(img, (ax0, ay0), (ax0 + aw, ay0 + ah), mezclar(CARD, GRIS, 0.22), 1, AA)
    cv2.line(img, (ax0, cy), (ax0 + aw, cy), mezclar(CARD, GRIS, 0.32), 1, AA)
    cv2.line(img, (cx, ay0), (cx, ay0 + ah), mezclar(CARD, GRIS, 0.32), 1, AA)
    rmax = min(aw, ah) // 2
    cv2.circle(img, (cx, cy), rmax // 2, mezclar(CARD, GRIS, 0.2), 1, AA)
    cv2.circle(img, (cx, cy), rmax, mezclar(CARD, GRIS, 0.2), 1, AA)
    texto(img, "+X", (ax0 + aw - 6, cy - 6), 0.34, GRIS, 1, ancla="der")
    texto(img, "+Y", (cx + 6, ay0 + 13), 0.34, GRIS, 1)
    texto(img, "ORIGEN (0,0)", (ax0 + 6, ay0 + ah - 6), 0.32, GRIS_TENUE, 1, espaciado=1)

    x, y, w, h = R_EVENTO
    titulo_tarjeta(img, x, y, "EVENTO Y REGISTRO")
    cw = (w - 40 - 12) // 2
    for k, etiqueta in enumerate(("IZQUIERDA (-X)", "DERECHA (+X)", "ABAJO (-Y)", "ARRIBA (+Y)")):
        cxk = x + 20 + (k % 2) * (cw + 12)
        cyk = y + 82 + (k // 2) * 64
        tarjeta(img, cxk, cyk, cw, 52, 12, relleno=CARD_OSCURA, borde=mezclar(CARD_BORDE, CARD, 0.4),
                alpha=1.0, brillo=0.0)
        texto(img, etiqueta, (cxk + 12, cyk + 19), 0.32, GRIS, 1, espaciado=1)
    cv2.line(img, (x + 20, y + 208), (x + w - 20, y + 208), mezclar(CARD, GRIS, 0.22), 1, AA)
    texto(img, "PUNTOS DE SEGUIMIENTO", (x + 20, y + 229), 0.36, GRIS, 1, espaciado=1)
    texto(img, "EVENTOS REGISTRADOS", (x + 20, y + 248), 0.36, GRIS, 1, espaciado=1)

    x, y, w, h = R_CAM
    titulo_tarjeta(img, x, y, "CAMARA EN USO")
    chip(img, x + w - 20, y + 14, "ACTIVA", VERDE, ancla="der", punto=False)
    icono_camara(img, x + 22, y + 44, 46, 34, CIAN)
    nombre = recortar(info["nombre"].upper(), 0.62, 262)
    texto(img, nombre, (x + 86, y + 62), 0.62, BLANCO, 1)
    sub = f"INDICE #{info['indice']}   |   BACKEND {info['backend'].upper()}"
    if not info["nombre_detectado"]:
        sub += "   |   NOMBRE N/D"
    texto(img, sub, (x + 86, y + 84), 0.34, GRIS, 1, espaciado=1)
    barra(img, x + 22, y + 98, w - 44, 8, mezclar(CARD, GRIS, 0.20))
    nominal = f"NOMINAL {info['fps_nominal']:.0f} Hz" if info["fps_nominal"] > 0 else "NOMINAL N/D"
    texto(img, nominal, (x + 22, y + 124), 0.34, GRIS, 1, espaciado=1)
    cv2.line(img, (x + 22, y + 136), (x + w - 22, y + 136), mezclar(CARD, GRIS, 0.22), 1, AA)
    col_w = (w - 44) // 2
    for i, (etiqueta, valor) in enumerate(info["props"]):
        px = x + 22 + (i % 2) * col_w
        py = y + 160 + (i // 2) * 34
        texto(img, etiqueta, (px, py), 0.32, GRIS_TENUE, 1, espaciado=1)
        nd = valor == "N/D"
        texto(img, valor, (px, py + 17), 0.52, GRIS_TENUE if nd else BLANCO, 1)
    cv2.line(img, (x + 22 + col_w - 12, y + 148), (x + 22 + col_w - 12, y + h - 18), mezclar(CARD, GRIS, 0.14), 1, AA)

    x, y, w, h = R_INT
    titulo_tarjeta(img, x, y, "INTENSIDAD DE MOVIMIENTO  (px / cuadro)")
    bx0, by0, bw, bh = PLOT_INT
    seg = bh / 4.0
    for i, col in enumerate(COLORES_SEGMENTOS):
        y_top, y_bot = int(by0 + bh - (i + 1) * seg), int(by0 + bh - i * seg)
        cv2.rectangle(img, (bx0, y_top), (bx0 + bw, y_bot), mezclar(CARD, col, 0.13), -1)
        cv2.line(img, (bx0, y_top), (bx0 + bw, y_top), mezclar(CARD, col, 0.38), 1, AA)
    for i, etiqueta in enumerate((f"{UMBRAL_MOVIMIENTO_EJE:g}", f"{_U_FUERTE:.1f}", f"{_U_TERR:.1f}"), start=1):
        texto(img, etiqueta, (bx0 + bw - 6, int(by0 + bh - i * seg) - 5), 0.33, GRIS, 1, ancla="der")

    texto(img, "EN LA CAMARA:  CLIC IZQ = PUNTO SOBRE OBJETO    CLIC DER = QUITAR    |    TECLAS:  C AUTO    P PUNTOS    R RESET    Q SALIR",
          (M, H_UI - 16), 0.36, GRIS_TENUE, 1, espaciado=1)
    return img


def _tarjeta_eje(img, rect, valor, color, nombres, claves):
    x, y, w, h = rect
    if valor > 0.25:
        d, etiqueta = claves[1], nombres[1]
    elif valor < -0.25:
        d, etiqueta = claves[0], nombres[0]
    else:
        d, etiqueta = "cero", "CENTRO"
    tw = texto(img, f"{valor:+.2f}", (x + 24, y + 78), 1.3, color, 2, sombra=True)
    texto(img, "px", (x + 24 + tw + 8, y + 78), 0.5, GRIS, 1)
    flecha_dir(img, x + w - 52, y + 56, 24, d, color)
    texto(img, etiqueta, (x + w - 52, y + 94), 0.34, GRIS, 1, espaciado=1, ancla="centro")


def dibujar_interfaz(
    img, trayectoria, historial, estado, nivel, color, gauge_t, t, pos_x, pos_y, intensidad,
    fps_real, info, modo_manual, cant_puntos, grabando, dur_rec, picos, n_eventos
):
    pulso = 0.5 + 0.5 * math.sin(t * 2 * math.pi * (1.6 if nivel == 3 else 0.8))

    rx, ry, rw, rh = R_RELOJ
    texto(img, time.strftime("%H:%M:%S"), (rx + rw // 2, ry + 29), 0.82, BLANCO, 1, ancla="centro")
    texto(img, time.strftime("%d/%m/%Y"), (rx + rw // 2, ry + 47), 0.36, GRIS, 1, espaciado=1, ancla="centro")
    if grabando:
        mm, ss = int(dur_rec) // 60, int(dur_rec) % 60
        chip(img, rx - 12, M + 15, f"REC  {mm:02d}:{ss:02d}", ROJO, ancla="der", pulso=pulso)
    else:
        chip(img, rx - 12, M + 15, "MONITOREANDO", VERDE, ancla="der", pulso=pulso)

    if nivel == 3:
        bw, bh = 340, 40
        tarjeta(img, 450, M + 8, bw, bh, bh // 2, relleno=mezclar(CARD_OSCURA, ROJO, 0.55 + 0.35 * pulso),
                borde=ROJO, alpha=0.95, brillo=0.0)
        texto(img, "ALERTA: TERREMOTO", (450 + bw // 2, M + 8 + bh // 2 + 7), 0.78, BLANCO, 2,
              ancla="centro", sombra=True)

    x, y, w, h = R_ESTADO
    nombre, _, sub = estado.partition(" - ")
    nombre = nombre.upper()
    if not sub and nivel == 0:
        sub = "SIN MOVIMIENTO DE OBJETOS"
    cxp, cyp = x + 44, y + 64
    cv2.circle(img, (cxp, cyp), 11 + int(7 * pulso), oscurecer(color, 0.25 + 0.5 * (1 - pulso)), 1, AA)
    cv2.circle(img, (cxp, cyp), 9, color, -1, AA)
    texto(img, nombre, (x + 74, y + 74), 1.1, BLANCO, 2, sombra=True)
    if sub:
        texto(img, sub, (x + 75, y + 97), 0.38, mezclar(BLANCO, color, 0.40), 1, espaciado=2)
    texto(img, "INTENSIDAD  (px / cuadro)", (x + w - 28, y + 50), 0.34, GRIS, 1, espaciado=1, ancla="der")
    texto(img, f"{intensidad:.2f}", (x + w - 28, y + 88), 1.4, color, 2, ancla="der", sombra=True)

    for i, col in enumerate(COLORES_SEGMENTOS):
        if gauge_t > i:
            sx = GAUGE_X + i * (SEG_W + HUECO)
            barra(img, sx, GAUGE_Y, max(GAUGE_H, int(SEG_W * min(1.0, gauge_t - i))), GAUGE_H, col)
    i = min(int(gauge_t), 3)
    frac = 1.0 if gauge_t >= 4 else gauge_t - i
    xm = GAUGE_X + i * (SEG_W + HUECO) + int(frac * SEG_W)
    ym = GAUGE_Y + GAUGE_H // 2
    cv2.circle(img, (xm, ym), 9, (20, 14, 10), -1, AA)
    cv2.circle(img, (xm, ym), 6, BLANCO, -1, AA)

    _tarjeta_eje(img, R_EJE_X, pos_x, color, ("IZQ", "DER"), ("izq", "der"))
    _tarjeta_eje(img, R_EJE_Y, pos_y, color, ("ABAJO", "ARRIBA"), ("abj", "arr"))

    ax0, ay0, aw, ah = PLOT_TRAY
    cx, cy = ax0 + aw // 2, ay0 + ah // 2
    pts = list(trayectoria)
    rango = 10.0
    if pts:
        rango = max(10.0, 1.25 * max(max(abs(px), abs(py)) for px, py in pts))
    k = min(aw / 2, ah / 2) / rango

    def a_pantalla(px, py):
        return int(cx + px * k), int(cy - py * k)

    n = len(pts)
    for j in range(1, n):
        cv2.line(img, a_pantalla(*pts[j - 1]), a_pantalla(*pts[j]),
                 mezclar(CARD, color, 0.15 + 0.85 * j / n), 2, AA)
    if pts:
        ux, uy = a_pantalla(*pts[-1])
        cv2.circle(img, (ux, uy), 9, (20, 14, 10), -1, AA)
        cv2.circle(img, (ux, uy), 6, color, -1, AA)
        cv2.circle(img, (ux, uy), 2, BLANCO, -1, AA)
    texto(img, f"+-{rango:.0f} px", (ax0 + aw - 6, ay0 + ah - 6), 0.32, GRIS_TENUE, 1, ancla="der")

    x, y, w, h = R_EVENTO
    if grabando:
        mm, ss = int(dur_rec) // 60, int(dur_rec) % 60
        chip(img, x + 20, y + 40, f"GRABANDO  {mm:02d}:{ss:02d}", ROJO, pulso=pulso)
    else:
        chip(img, x + 20, y + 40, "SIN EVENTO", GRIS, punto=False)
    texto(img, f"PICO {max(picos):.1f} px", (x + w - 20, y + 58), 0.40, BLANCO, 1, espaciado=1, ancla="der")
    cw = (w - 40 - 12) // 2
    for kk, v in enumerate(picos):
        cxk = x + 20 + (kk % 2) * (cw + 12)
        cyk = y + 82 + (kk // 2) * 64
        tw = texto(img, f"{v:.1f}", (cxk + 12, cyk + 43), 0.66, color if v > 0 else GRIS_TENUE, 1)
        texto(img, "px", (cxk + 12 + tw + 6, cyk + 43), 0.36, GRIS, 1)
    modo_txt = "MANUAL" if modo_manual else "AUTO"
    col_pts = ROJO if cant_puntos == 0 else (CIAN if modo_manual else BLANCO)
    texto(img, f"{cant_puntos}   {modo_txt}", (x + w - 20, y + 229), 0.40, col_pts, 1, espaciado=1, ancla="der")
    texto(img, f"{n_eventos}", (x + w - 20, y + 248), 0.46, BLANCO, 1, ancla="der")

    x, y, w, h = R_CAM
    ref = info["fps_nominal"] if info["fps_nominal"] > 0 else 30.0
    if fps_real >= 0.9 * ref:
        col_fps = VERDE
    elif fps_real >= 0.6 * ref:
        col_fps = AMARILLO
    else:
        col_fps = ROJO
    texto(img, f"{fps_real:.1f}", (x + w - 22, y + 72), 1.2, col_fps, 2, ancla="der", sombra=True)
    texto(img, "FPS  /  Hz", (x + w - 22, y + 92), 0.36, GRIS, 1, espaciado=1, ancla="der")
    ratio = max(0.0, min(1.0, fps_real / ref))
    barra(img, x + 22, y + 98, max(8, int((w - 44) * ratio)), 8, col_fps)
    texto(img, f"{ratio * 100:.0f}% DEL NOMINAL", (x + w - 22, y + 124), 0.34, GRIS, 1, espaciado=1, ancla="der")

    bx0, by0, bw, bh = PLOT_INT
    vals = list(historial)
    if len(vals) >= 2:
        paso = bw / max(1, (historial.maxlen or len(vals)) - 1)
        xs = [bx0 + bw - (len(vals) - 1 - j) * paso for j in range(len(vals))]
        ys = [by0 + bh - (pos_gauge(v) / 4.0) * bh for v in vals]
        linea = np.array(list(zip(xs, ys)), np.int32)
        poly = np.vstack([linea, [[int(xs[-1]), by0 + bh], [int(xs[0]), by0 + bh]]]).astype(np.int32)
        roi = img[by0:by0 + bh + 1, bx0:bx0 + bw + 1]
        ov = roi.copy()
        cv2.fillPoly(ov, [poly - np.array([bx0, by0], np.int32)], color)
        cv2.addWeighted(ov, 0.28, roi, 0.72, 0, roi)
        cv2.polylines(img, [linea.reshape(-1, 1, 2)], False, color, 2, AA)
        cv2.circle(img, (int(xs[-1]), int(ys[-1])), 5, color, -1, AA)
        cv2.circle(img, (int(xs[-1]), int(ys[-1])), 5, BLANCO, 1, AA)

    if nivel == 3:
        vineta_alerta(img, ROJO, 0.55 + 0.45 * pulso)
        cv2.rectangle(img, (0, 0), (W_UI - 1, H_UI - 1), mezclar(oscurecer(ROJO, 0.55), ROJO, pulso), 6)


def detectar_personas_cajas(gray):
    """Devuelve cajas (x1, y1, x2, y2) expandidas de personas detectadas en la escena."""
    h, w = gray.shape
    escala = 0.5 if w >= 640 else 1.0
    if escala != 1.0:
        peq = cv2.resize(gray, (int(w * escala), int(h * escala)))
    else:
        peq = gray

    rects, _ = hog_persona.detectMultiScale(
        peq, winStride=(8, 8), padding=(8, 8), scale=1.05
    )
    cajas = []
    for (rx, ry, rw, rh) in rects:
        x1 = max(0, int(rx / escala) - 10)
        y1 = max(0, int(ry / escala) - 10)
        x2 = min(w, int((rx + rw) / escala) + 10)
        y2 = min(h, int((ry + rh) / escala) + 10)
        cajas.append((x1, y1, x2, y2))
    return cajas


def punto_en_persona(x, y, cajas_personas):
    for (x1, y1, x2, y2) in cajas_personas:
        if x1 <= x <= x2 and y1 <= y <= y2:
            return True
    return False


def detectar_puntos_distribuidos(gray, puntos_existentes=None, max_puntos=10, cajas_personas=None):
    H, W = gray.shape
    filas, cols = 2, 5
    # Solo se usa la zona CENTRAL: un punto cerca del borde se sale de la imagen con cualquier movimiento
    zx1, zx2 = int(W * MARGEN_CENTRO_X), int(W * (1.0 - MARGEN_CENTRO_X))
    zy1, zy2 = int(H * MARGEN_CENTRO_Y), int(H * (1.0 - MARGEN_CENTRO_Y))
    celda_h, celda_w = (zy2 - zy1) // filas, (zx2 - zx1) // cols
    cajas_personas = cajas_personas or []

    existentes_2d = (
        puntos_existentes.reshape(-1, 2)
        if puntos_existentes is not None and len(puntos_existentes) > 0
        else np.empty((0, 2), dtype=np.float32)
    )

    nuevos_pts = []
    for r in range(filas):
        for c in range(cols):
            if len(existentes_2d) + len(nuevos_pts) >= max_puntos:
                break

            y1 = zy1 + r * celda_h
            y2 = zy1 + (r + 1) * celda_h
            x1 = zx1 + c * celda_w
            x2 = zx1 + (c + 1) * celda_w

            if len(existentes_2d) > 0:
                en_celda = (
                    (existentes_2d[:, 0] >= x1) & (existentes_2d[:, 0] < x2) &
                    (existentes_2d[:, 1] >= y1) & (existentes_2d[:, 1] < y2)
                )
                if np.any(en_celda):
                    continue

            mascara = np.zeros_like(gray)
            mascara[y1:y2, x1:x2] = 255
            for (px1, py1, px2, py2) in cajas_personas:
                cv2.rectangle(mascara, (px1, py1), (px2, py2), 0, -1)

            pt = cv2.goodFeaturesToTrack(
                gray, mask=mascara, maxCorners=1, qualityLevel=0.01, minDistance=15, blockSize=7
            )
            if pt is not None:
                nuevos_pts.append(pt[0])

    faltantes = max_puntos - (len(existentes_2d) + len(nuevos_pts))
    if faltantes > 0:
        todos_actuales = (
            np.vstack([existentes_2d, np.array(nuevos_pts).reshape(-1, 2)])
            if len(nuevos_pts) > 0
            else existentes_2d
        )
        mascara_global = np.zeros_like(gray)
        mascara_global[zy1:zy2, zx1:zx2] = 255
        for (px1, py1, px2, py2) in cajas_personas:
            cv2.rectangle(mascara_global, (px1, py1), (px2, py2), 0, -1)

        extras = cv2.goodFeaturesToTrack(
            gray, mask=mascara_global, maxCorners=max_puntos * 2, qualityLevel=0.01, minDistance=20, blockSize=7
        )
        if extras is not None:
            for e in extras:
                if len(existentes_2d) + len(nuevos_pts) >= max_puntos:
                    break
                ex, ey = e.ravel()
                if punto_en_persona(ex, ey, cajas_personas):
                    continue
                if len(todos_actuales) == 0 or np.min(np.linalg.norm(todos_actuales - e.ravel(), axis=1)) > 20:
                    nuevos_pts.append(e)
                    todos_actuales = np.vstack([todos_actuales, e.reshape(1, 2)])

    if len(nuevos_pts) > 0:
        arr_nuevos = np.array(nuevos_pts, dtype=np.float32).reshape(-1, 1, 2)
        if puntos_existentes is not None and len(puntos_existentes) > 0:
            return np.vstack((puntos_existentes, arr_nuevos))[:max_puntos]
        return arr_nuevos[:max_puntos]

    return puntos_existentes


def contar_oscilaciones(vectores, umbral):
    """Cuenta cuantas veces el movimiento cambia de sentido (vaiven sismico)."""
    if len(vectores) < 2:
        return 0
    arr = np.array(vectores)
    eje = arr[:, 0] if np.ptp(arr[:, 0]) > np.ptp(arr[:, 1]) else arr[:, 1]
    signos = np.sign(eje[np.abs(eje) >= umbral])
    if len(signos) < 2:
        return 0
    return int(np.sum(np.diff(signos) != 0))


def decidir_sismo(es_coherente, magnitud, pts_en_mov, n_visibles, n_total, oscilaciones, sismo_en_curso):
    """
    Un movimiento es sismico solo si:
      - los puntos que SI ven su objeto se mueven juntos (movimiento rigido),
      - hay suficientes puntos sin tapar para opinar (si una persona tapa la mayoria, no se decide),
      - el movimiento hace vaiven (cambia de sentido), como un sismo y no como un empujon o alguien
        que pasa; una vez confirmado el sismo se mantiene mientras siga moviendose.
    """
    if not es_coherente or n_total <= 0 or magnitud < UMBRAL_MOVIMIENTO_EJE:
        return False
    if n_total >= 2:
        minimo = max(2, int(math.ceil(MIN_FRACCION_VISIBLE * n_total)))
        if n_visibles < minimo:
            return False
    if pts_en_mov < min(MIN_PUNTOS_COLECTIVOS, max(1, n_visibles)):
        return False
    return oscilaciones >= MIN_INVERSIONES_SISMO or sismo_en_curso


def evaluar_nivel(mag, ancho_img=640, fps=30.0):
    """Clasifica el tipo de sismo segun magnitud y velocidad relativa de movimiento de objetos."""
    if mag <= 0.0:
        return "Normal", VERDE, 0

    u_fuerte, u_terr = umbrales_efectivos(ancho_img, fps)

    if mag >= u_terr:
        return "TERREMOTO - ALERTA ROJA", ROJO, 3
    if mag >= u_fuerte:
        return "Sismo Fuerte - ALERTA NARANJA", NARANJA, 2
    return "Sismo Leve - ALERTA AMARILLA", AMARILLO, 1


def nombre_nivel_corto(nivel):
    return {1: "SISMO_LEVE", 2: "SISMO_FUERTE", 3: "TERREMOTO"}.get(nivel, "NORMAL")


def clasificacion_csv(nivel):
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


def _num_csv(valor, decimales=2):
    """Numero listo para el CSV, con el separador decimal que lee tu Excel (ver CSV_DECIMAL)."""
    return f"{valor:.{decimales}f}".replace(".", CSV_DECIMAL)


def _ids_en_csv(ruta):
    """Numeros de evento (#001, #002...) que ya existen en un CSV de registro."""
    ids = []
    if not os.path.exists(ruta):
        return ids
    try:
        with open(ruta, mode="r", encoding="utf-8-sig", errors="replace") as f:
            for fila in csv.reader(f, delimiter=";"):
                if fila:
                    m = re.fullmatch(r"#?(\d+)", fila[0].strip())
                    if m:
                        ids.append(int(m.group(1)))
    except OSError:
        pass
    return ids


def _es_formato_anterior(ruta):
    try:
        with open(ruta, mode="r", encoding="utf-8-sig", errors="replace") as f:
            return f.readline().strip().startswith("REGISTRO DE MONITOREO")
    except OSError:
        return False


def inicializar_carpeta_registro():
    os.makedirs(CARPETA_GRABACIONES, exist_ok=True)


def _preparar_csv_resumen():
    """Solo se usa en el respaldo en CSV (sin Excel). Deja listo registro_sismos.csv con su encabezado."""
    global ARCHIVO_REGISTRO_CSV
    inicializar_carpeta_registro()

    # El CSV de versiones anteriores tenia titulo, celdas rellenas con espacios y unidades dentro del numero
    # ("-10.00 px"): no sirve para analizar. Se conserva INTACTO como copia y se empieza uno limpio.
    if os.path.exists(ARCHIVO_REGISTRO_CSV) and _es_formato_anterior(ARCHIVO_REGISTRO_CSV):
        destino = ARCHIVO_REGISTRO_ANTERIOR
        if os.path.exists(destino):
            destino = destino.replace(".csv", f"_{int(time.time())}.csv")
        try:
            os.replace(ARCHIVO_REGISTRO_CSV, destino)
            print(f"[Registro] El registro anterior se conservo en {destino}; se creo uno nuevo con formato limpio.")
        except OSError:       # abierto en Excel
            ARCHIVO_REGISTRO_CSV = ARCHIVO_REGISTRO_CSV.replace(".csv", "_nuevo.csv")
            print(f"[Registro] No se pudo mover el registro anterior (¿abierto en Excel?). Se usa {ARCHIVO_REGISTRO_CSV}")

    if not os.path.exists(ARCHIVO_REGISTRO_CSV) or os.path.getsize(ARCHIVO_REGISTRO_CSV) == 0:
        with open(ARCHIVO_REGISTRO_CSV, mode="w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f, delimiter=";").writerow(ENCABEZADOS_CSV)


def _ids_en_xlsx(ruta):
    """Numeros de sismo ya registrados en la hoja 'Resumen' del Excel."""
    ids = []
    if not OPENPYXL_OK or not os.path.exists(ruta):
        return ids
    try:
        wb = openpyxl.load_workbook(ruta, read_only=True)
        if "Resumen" in wb.sheetnames:
            for fila in wb["Resumen"].iter_rows(min_col=1, max_col=1, values_only=True):
                m = re.fullmatch(r"#?(\d+)", str(fila[0]).strip()) if fila and fila[0] is not None else None
                if m:
                    ids.append(int(m.group(1)))
        wb.close()
    except Exception:
        pass
    return ids


def obtener_siguiente_num_evento():
    """Siguiente numero de sismo: el mayor ya usado (Excel, CSV o detalles sueltos) mas uno."""
    ids = _ids_en_xlsx(ARCHIVO_REGISTRO_XLSX)
    for ruta in glob.glob(os.path.join(CARPETA_GRABACIONES, "registro_sismos*.csv")):
        ids += _ids_en_csv(ruta)
    for ruta in glob.glob(os.path.join(CARPETA_GRABACIONES, "sismo_*_detalle.*")):
        m = re.search(r"sismo_(\d+)_detalle", os.path.basename(ruta))
        if m:
            ids.append(int(m.group(1)))
    return (max(ids) if ids else 0) + 1


def guardar_evento_csv(num_evento, fecha_ini, hora_ini, hora_fin, duracion, nivel_max, max_izq, max_der, max_abj,
                       max_arr, nombre_archivo, nombre_detalle=""):
    """Respaldo: agrega el sismo a registro_sismos.csv (solo se usa cuando no se pudo guardar en Excel)."""
    _preparar_csv_resumen()
    fecha_linda = time.strftime("%d/%m/%Y", time.strptime(fecha_ini, "%Y-%m-%d"))
    fila = [
        f"#{num_evento:03d}", fecha_linda, hora_ini, hora_fin, _num_csv(duracion), clasificacion_csv(nivel_max),
        _num_csv(max_izq), _num_csv(max_der), _num_csv(max_abj), _num_csv(max_arr), nombre_archivo, nombre_detalle,
    ]
    try:
        with open(ARCHIVO_REGISTRO_CSV, mode="a", newline="", encoding="utf-8-sig") as f:
            csv.writer(f, delimiter=";").writerow(fila)
    except PermissionError:
        # El CSV esta abierto en Excel (Windows lo bloquea): el sismo NO se pierde, queda en un archivo aparte
        nuevo = not os.path.exists(ARCHIVO_REGISTRO_PENDIENTE) or os.path.getsize(ARCHIVO_REGISTRO_PENDIENTE) == 0
        with open(ARCHIVO_REGISTRO_PENDIENTE, mode="a", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            if nuevo:
                w.writerow(ENCABEZADOS_CSV)
            w.writerow(fila)
        print(f"[Registro] {os.path.basename(ARCHIVO_REGISTRO_CSV)} esta abierto: el sismo #{num_evento:03d} "
              f"se guardo en {ARCHIVO_REGISTRO_PENDIENTE}")
    return num_evento


def guardar_sismo_en_csv(num_evento, fecha_ini, hora_ini, hora_fin, duracion, nivel_max, max_izq, max_der, max_abj,
                         max_arr, nombre_archivo, muestras, ancho_img, fps):
    """Respaldo sin Excel: fila en registro_sismos.csv + un CSV con el detalle por segundo (mismo nombre del video)."""
    nombre_detalle = os.path.splitext(nombre_archivo)[0] + ".csv"
    filas = agrupar_por_segundo(muestras, fecha_ini, hora_ini, ancho_img, fps)
    _escribir_csv_evento(os.path.join(CARPETA_GRABACIONES, nombre_detalle), filas)
    guardar_evento_csv(num_evento, fecha_ini, hora_ini, hora_fin, duracion, nivel_max, max_izq, max_der, max_abj,
                       max_arr, nombre_archivo, nombre_detalle)
    return os.path.join(CARPETA_GRABACIONES, nombre_detalle)


# ======================= DETALLE POR SEGUNDO (1 hoja de Excel y 1 CSV por sismo) =======================
ENCABEZADOS_DETALLE = [
    "Segundo",
    "Hora",
    "En el video",              # minuto:segundo del video donde empieza ese segundo
    "Amplitud X (px)",          # cuanto se balanceo de lado a lado en ese segundo (pico a pico)
    "Amplitud Y (px)",          # cuanto se balanceo arriba/abajo en ese segundo
    "Tipo",
]
ANCHOS_DETALLE = [15, 11, 12, 16, 16, 13, 14, 14]   # las ultimas 2 columnas son del bloque de datos de arriba
COLOR_TIPO_XLSX = {"Leve": "FFE699", "Fuerte": "F4B183", "Terremoto": "FF7C80", "Residual": "E2EFDA"}


def clasificacion_segundo(nivel):
    return {1: "Leve", 2: "Fuerte", 3: "Terremoto"}.get(nivel, "Residual")


def _mmss(seg):
    seg = max(0, int(seg))
    return f"{seg // 60}:{seg % 60:02d}"


def agrupar_por_segundo(muestras, fecha_ini, hora_ini, ancho_img, fps):
    """
    Resume el movimiento de cada segundo del sismo. Segundo 1 = primer segundo desde que se detecto.
    Cada muestra: (t_rel, dx, dy, magnitud, intensidad, pos_x, pos_y, t_video).
    X: + derecha / - izquierda.  Y: + arriba / - abajo.
    """
    if not muestras:
        return []
    t0 = datetime.strptime(f"{fecha_ini} {hora_ini}", "%Y-%m-%d %H:%M:%S")
    n_seg = int(muestras[-1][0]) + 1
    filas = []
    # posicion al inicio del primer segundo = posicion tras el primer cuadro menos su propio movimiento
    pos_x_ant = muestras[0][5] - muestras[0][1]
    pos_y_ant = muestras[0][6] - muestras[0][2]
    t_video_ant = muestras[0][7] - 1.0
    for s in range(n_seg):
        m = [x for x in muestras if int(x[0]) == s]
        if m:
            xs = [pos_x_ant] + [x[5] for x in m]      # incluye de donde partio este segundo
            ys = [pos_y_ant] + [x[6] for x in m]
            amp_x = max(xs) - min(xs)
            amp_y = max(ys) - min(ys)
            inten_max = max(x[4] for x in m)      # solo para clasificar el segundo (Leve / Fuerte / Terremoto)
            t_video = m[0][7]
            pos_x_ant, pos_y_ant = m[-1][5], m[-1][6]
            nivel = evaluar_nivel(inten_max, ancho_img, fps)[2]
        else:
            amp_x = amp_y = inten_max = 0.0
            t_video = t_video_ant + 1.0
            nivel = 0
        t_video_ant = t_video
        filas.append([
            s + 1,
            (t0 + timedelta(seconds=s)).strftime("%H:%M:%S"),
            _mmss(t_video),
            round(amp_x, 2),
            round(amp_y, 2),
            clasificacion_segundo(nivel),
        ])
    return filas


def _escribir_csv_evento(ruta, filas):
    """CSV del sismo: una tabla limpia (un encabezado y una fila por segundo), lista para Excel o pandas."""
    with open(ruta, mode="w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(ENCABEZADOS_DETALLE)
        for fila in filas:
            w.writerow([_num_csv(v) if isinstance(v, float) else v for v in fila])


def _px_signo(valor, signo):
    """'+15.50 px' / '-2.00 px'; el cero se muestra sin signo ('0.00 px'), no como '-0.00 px'."""
    return f"{signo}{valor:.2f} px" if round(valor, 2) > 0 else "0.00 px"


def _escribir_hoja_evento(ws, num_evento, fecha_ini, hora_ini, hora_fin, duracion, nivel_max,
                          max_izq, max_der, max_abj, max_arr, nombre_archivo, filas):
    fina = Side(style="thin", color="BFBFBF")
    borde = Border(left=fina, right=fina, top=fina, bottom=fina)
    centro = Alignment(horizontal="center", vertical="center")
    fecha_linda = time.strftime("%d/%m/%Y", time.strptime(fecha_ini, "%Y-%m-%d"))

    ws["A1"] = f"SISMO #{num_evento:03d} - {clasificacion_csv(nivel_max)}"
    ws["A1"].font = Font(bold=True, size=14, color="1F3864")
    info = [
        ("Fecha", fecha_linda), ("Inicio", hora_ini), ("Fin", hora_fin), ("Duración", f"{duracion:.2f} s"),
        ("Max Izq (-X)", _px_signo(max_izq, "-")), ("Max Der (+X)", _px_signo(max_der, "+")),
        ("Max Abj (-Y)", _px_signo(max_abj, "-")), ("Max Arr (+Y)", _px_signo(max_arr, "+")),
    ]
    for i, (k, v) in enumerate(info):
        fila, col = 2 + i // 4, 1 + (i % 4) * 2
        ws.cell(row=fila, column=col, value=k).font = Font(bold=True, color="595959")
        ws.cell(row=fila, column=col + 1, value=v).alignment = Alignment(horizontal="left", indent=1)
    ws["A4"] = "Video"
    ws["A4"].font = Font(bold=True, color="595959")
    ws["B4"] = nombre_archivo
    ws["A5"] = "Cada fila es un segundo del sismo   |   X: + derecha / - izquierda   |   Y: + arriba / - abajo"
    ws["A5"].font = Font(italic=True, color="7F7F7F")

    fila_enc = 7
    for j, h in enumerate(ENCABEZADOS_DETALLE, start=1):
        c = ws.cell(row=fila_enc, column=j, value=h)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1F3864")
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = borde
    ws.row_dimensions[fila_enc].height = 32

    for i, fila in enumerate(filas):
        r = fila_enc + 1 + i
        for j, val in enumerate(fila, start=1):
            c = ws.cell(row=r, column=j, value=val)
            c.alignment = centro
            c.border = borde
            if isinstance(val, float):
                c.number_format = "0.00"
        tipo = ws.cell(row=r, column=len(ENCABEZADOS_DETALLE))
        tipo.fill = PatternFill("solid", fgColor=COLOR_TIPO_XLSX.get(tipo.value, "FFFFFF"))
        tipo.font = Font(bold=True)

    for j, ancho in enumerate(ANCHOS_DETALLE, start=1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(j)].width = ancho
    ws.freeze_panes = ws.cell(row=fila_enc + 1, column=1)


def _preparar_resumen(wb):
    ws = wb.create_sheet("Resumen", 0)
    ws["A1"] = "REGISTRO DE MONITOREO SÍSMICO CARTESIANO"
    ws["A1"].font = Font(bold=True, size=14, color="1F3864")
    encabezados = ENCABEZADOS_CSV[:-1] + ["Hoja del sismo"]
    for j, h in enumerate(encabezados, start=1):
        c = ws.cell(row=3, column=j, value=h)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1F3864")
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for j, ancho in enumerate([10, 12, 10, 10, 13, 14, 13, 13, 13, 13, 48, 24], start=1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(j)].width = ancho
    ws.freeze_panes = "A4"
    return ws


def guardar_detalle_sismo(num_evento, fecha_ini, hora_ini, hora_fin, duracion, nivel_max,
                          max_izq, max_der, max_abj, max_arr, nombre_archivo, muestras, ancho_img, fps):
    """
    Guarda el sismo en registro_sismos.xlsx, en su PROPIA hoja ('Sismo 001 ...') con una fila por segundo.
    La hoja 'Resumen' lista todos los sismos con un enlace a cada hoja. Requiere openpyxl.
    """
    filas = agrupar_por_segundo(muestras, fecha_ini, hora_ini, ancho_img, fps)
    args_hoja = (num_evento, fecha_ini, hora_ini, hora_fin, duracion, nivel_max,
                 max_izq, max_der, max_abj, max_arr, nombre_archivo, filas)

    nombre_hoja = f"Sismo {num_evento:03d} {hora_ini.replace(':', '-')}"
    try:
        wb = None
        if os.path.exists(ARCHIVO_REGISTRO_XLSX):
            try:
                wb = openpyxl.load_workbook(ARCHIVO_REGISTRO_XLSX)
            except PermissionError:
                raise
            except Exception:
                # Archivo danado: se conserva aparte (no se borra) y se empieza uno nuevo
                danado = ARCHIVO_REGISTRO_XLSX.replace(".xlsx", f"_danado_{int(time.time())}.xlsx")
                os.replace(ARCHIVO_REGISTRO_XLSX, danado)
                print(f"[Registro] registro_sismos.xlsx estaba danado: se guardo como {danado}")
                wb = None
        if wb is None:
            wb = openpyxl.Workbook()
            wb.remove(wb.active)
            _preparar_resumen(wb)
        if "Resumen" not in wb.sheetnames:
            _preparar_resumen(wb)
        base, k = nombre_hoja, 2
        while nombre_hoja in wb.sheetnames:
            nombre_hoja, k = f"{base} ({k})", k + 1

        ws = wb.create_sheet(nombre_hoja)
        _escribir_hoja_evento(ws, *args_hoja)

        res = wb["Resumen"]
        fecha_linda = time.strftime("%d/%m/%Y", time.strptime(fecha_ini, "%Y-%m-%d"))
        res.append([
            f"#{num_evento:03d}", fecha_linda, hora_ini, hora_fin, round(duracion, 2), clasificacion_csv(nivel_max),
            round(max_izq, 2), round(max_der, 2), round(max_abj, 2), round(max_arr, 2), nombre_archivo, nombre_hoja,
        ])
        r = res.max_row
        for j, c in enumerate(res[r], start=1):
            c.alignment = Alignment(horizontal="center")
            if j in (5, 7, 8, 9, 10):
                c.number_format = "0.00"
        enlace = res.cell(row=r, column=12)
        enlace.hyperlink = f"#'{nombre_hoja}'!A1"
        enlace.font = Font(color="0563C1", underline="single")
        # Guardado atomico: si algo falla a mitad de camino, el archivo anterior queda intacto
        tmp = ARCHIVO_REGISTRO_XLSX + ".tmp"
        wb.save(tmp)
        os.replace(tmp, ARCHIVO_REGISTRO_XLSX)
        return ARCHIVO_REGISTRO_XLSX
    except PermissionError:
        try:
            os.remove(ARCHIVO_REGISTRO_XLSX + ".tmp")
        except OSError:
            pass
        # El Excel esta abierto (Windows lo bloquea): el sismo NO se pierde, se guarda en su propio archivo
        ruta = os.path.join(CARPETA_GRABACIONES, f"sismo_{num_evento:03d}_detalle.xlsx")
        wb2 = openpyxl.Workbook()
        ws2 = wb2.active
        ws2.title = nombre_hoja
        _escribir_hoja_evento(ws2, *args_hoja)
        wb2.save(ruta)
        print(f"[Registro] registro_sismos.xlsx esta abierto: el sismo #{num_evento:03d} se guardo en {ruta}")
        return ruta


def _a_gris(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _color_distinto(parche, patron, umbral=None):
    """
    True si el color medio del parche es muy distinto al del patron guardado (solo con imagen a color).
    Solo con gris, un borde pared/mesa puede parecerse mucho a la cabeza del objeto; el color no se confunde.
    """
    if parche.ndim != 3 or patron.ndim != 3:
        return False
    d = np.linalg.norm(parche.reshape(-1, 3).mean(axis=0) - patron.reshape(-1, 3).mean(axis=0))
    return bool(d > (UMBRAL_COLOR if umbral is None else umbral))


def extraer_patron(img, x, y, radio=14):
    """Guarda un parche (patron visual, a color) alrededor de (x, y)."""
    h, w = img.shape[:2]
    cx, cy = int(round(x)), int(round(y))
    x1, x2 = max(0, cx - radio), min(w, cx + radio + 1)
    y1, y2 = max(0, cy - radio), min(h, cy + radio + 1)
    if (x2 - x1) < 9 or (y2 - y1) < 9:
        return None
    return img[y1:y2, x1:x2].copy()


def similitud_en_posicion(img, patron, x, y, umbral_color=None):
    """Que tan parecido es el patron guardado al entorno en (x, y) [0.0 a 1.0]. Forma Y color deben coincidir."""
    if patron is None:
        return 0.0
    ph, pw = patron.shape[:2]
    h, w = img.shape[:2]
    cx, cy = int(round(x)), int(round(y))
    x1 = cx - pw // 2
    y1 = cy - ph // 2
    x2 = x1 + pw
    y2 = y1 + ph
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        return 0.0
    parche = img[y1:y2, x1:x2]
    if _color_distinto(parche, patron, umbral_color):
        return 0.0
    res = cv2.matchTemplate(_a_gris(parche), _a_gris(patron), cv2.TM_CCOEFF_NORMED)
    return float(max(0.0, min(1.0, float(np.nan_to_num(res[0, 0])))))


def buscar_patron_cerca(img, patron, x_ref, y_ref, ventana_busqueda=28, umbral_color=None):
    """Busca el patron guardado en un radio alrededor de (x_ref, y_ref)."""
    if patron is None:
        return x_ref, y_ref, 0.0
    ph, pw = patron.shape[:2]
    h, w = img.shape[:2]
    cx, cy = int(round(x_ref)), int(round(y_ref))

    bx1 = max(0, cx - pw // 2 - ventana_busqueda)
    by1 = max(0, cy - ph // 2 - ventana_busqueda)
    bx2 = min(w, cx + pw // 2 + ventana_busqueda + 1)
    by2 = min(h, cy + ph // 2 + ventana_busqueda + 1)

    roi = img[by1:by2, bx1:bx2]
    if roi.shape[0] < ph or roi.shape[1] < pw:
        return x_ref, y_ref, similitud_en_posicion(img, patron, x_ref, y_ref, umbral_color)

    res = cv2.matchTemplate(_a_gris(roi), _a_gris(patron), cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    max_val = float(np.nan_to_num(max_val))
    # Veto de color en la mejor posicion encontrada
    if _color_distinto(roi[max_loc[1]:max_loc[1] + ph, max_loc[0]:max_loc[0] + pw], patron, umbral_color):
        max_val = 0.0
    px = float(bx1 + max_loc[0] + pw // 2)
    py = float(by1 + max_loc[1] + ph // 2)
    return px, py, float(max(0.0, min(1.0, max_val)))


def seguir_puntos_con_patrones(
    prev_gray, curr_gray, p0, coords_ancla, patrones, patrones_base, estados_oclusion,
    lk_params, error_max, w_img, h_img, umbral_mov_eje, cajas_personas=None, curr_bgr=None
):
    """
    Sigue los puntos y decide cuales estan REALMENTE viendo su objeto.

    estados_oclusion[i] == 0 -> el punto ve su objeto y participa en la deteccion.
    estados_oclusion[i] >  0 -> el punto esta TAPADO (persona, mano, objeto...): se queda
                                congelado donde estaba y no vota. Para volver a participar
                                debe ver su patron ORIGINAL CUADROS_RECUPERACION cuadros seguidos.
    """
    cajas_personas = cajas_personas or []
    img_t = curr_bgr if curr_bgr is not None else curr_gray   # imagen para comparar patrones (color)
    pts_prev = p0.reshape(-1, 2)
    n = len(pts_prev)

    while len(coords_ancla) < n:
        idx = len(coords_ancla)
        pat_ini = extraer_patron(img_t, pts_prev[idx, 0], pts_prev[idx, 1])
        coords_ancla.append(np.round(pts_prev[idx]).astype(np.float32))
        patrones.append(pat_ini.copy() if pat_ini is not None else None)
        patrones_base.append(pat_ini.copy() if pat_ini is not None else None)
        estados_oclusion.append(0)

    # Flujo optico hacia adelante
    p1, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, p0, None, **lk_params)
    if p1 is None or st is None:
        p1 = p0.copy()
        st = np.zeros((n, 1), dtype=np.uint8)
        err = np.full((n, 1), error_max * 2.0, dtype=np.float32)

    ok_lk = st.ravel() == 1
    if err is not None:
        ok_lk = ok_lk & (err.ravel() < error_max)

    # Flujo optico de vuelta: si algo que se mueve (una persona) arrastra el punto,
    # el camino de ida y vuelta no coincide y el punto se considera tapado.
    try:
        p0_vuelta, st_v, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, p1, None, **lk_params)
        fb = np.linalg.norm(p0_vuelta.reshape(-1, 2) - pts_prev, axis=1)
        ok_fb = (st_v.ravel() == 1) & (fb < ERROR_FB_MAX)
    except Exception:
        ok_fb = np.ones(n, dtype=bool)

    pts_lk = p1.reshape(-1, 2)
    pts_finales = np.zeros_like(pts_prev)
    desplazamientos_activos = []
    puntos_en_mov = 0

    UMBRAL_SIMILITUD_PATRON = 0.52

    for i in range(n):
        ancla = coords_ancla[i]
        patron = patrones[i]
        patron_ref = patrones_base[i] if i < len(patrones_base) and patrones_base[i] is not None else patron

        # ---- Punto TAPADO: se queda quieto en su ancla hasta ver de nuevo su objeto ----
        if estados_oclusion[i] > 0:
            px, py, sim = buscar_patron_cerca(img_t, patron_ref, ancla[0], ancla[1], ventana_busqueda=30,
                                         umbral_color=UMBRAL_COLOR_RECUPERACION)
            if sim >= UMBRAL_RECUPERACION and not punto_en_persona(px, py, cajas_personas):
                estados_oclusion[i] -= 1
                if estados_oclusion[i] <= 0:
                    # Reenganche silencioso: no vota en este cuadro (no sabemos cuanto se movio tapado)
                    estados_oclusion[i] = 0
                    nuevo = np.array([px, py], dtype=np.float32)
                    coords_ancla[i] = nuevo.copy()
                    pts_finales[i] = nuevo
                    continue
            else:
                estados_oclusion[i] = CUADROS_RECUPERACION
            pts_finales[i] = ancla.copy()
            continue

        obstruido = (
            punto_en_persona(ancla[0], ancla[1], cajas_personas)
            or punto_en_persona(pts_lk[i, 0], pts_lk[i, 1], cajas_personas)
        )
        en_borde = (10 <= pts_lk[i, 0] < w_img - 10) and (10 <= pts_lk[i, 1] < h_img - 10)

        if obstruido or not ok_lk[i] or not ok_fb[i] or not en_borde:
            estados_oclusion[i] = CUADROS_RECUPERACION
            pts_finales[i] = ancla.copy()
            continue

        px_b, py_b, sim_act = buscar_patron_cerca(img_t, patron, pts_lk[i, 0], pts_lk[i, 1], ventana_busqueda=18)
        _, _, sim_ref = buscar_patron_cerca(img_t, patron_ref, pts_lk[i, 0], pts_lk[i, 1], ventana_busqueda=18)
        sim_b = max(sim_act, sim_ref)

        if punto_en_persona(px_b, py_b, cajas_personas) or sim_b < UMBRAL_SIMILITUD_PATRON:
            estados_oclusion[i] = CUADROS_RECUPERACION
            pts_finales[i] = ancla.copy()
            continue

        cand = np.array([px_b, py_b], dtype=np.float32)
        disp = cand - ancla
        mag_disp = float(np.linalg.norm(disp))

        if mag_disp < umbral_mov_eje:
            pts_finales[i] = ancla.copy()
            desplazamientos_activos.append(np.array([0.0, 0.0], dtype=np.float32))
        else:
            pts_finales[i] = cand
            coords_ancla[i] = cand.copy()
            # Solo se actualiza el patron si todavia se parece al ORIGINAL (asi nunca "aprende" a una persona)
            if sim_ref >= UMBRAL_ACTUALIZAR_PATRON:
                nuevo_pat = extraer_patron(img_t, cand[0], cand[1])
                if nuevo_pat is not None:
                    patrones[i] = nuevo_pat
            desplazamientos_activos.append(disp)

    vector_mov = np.array([0.0, 0.0], dtype=np.float32)
    movimiento_bruto = 0.0
    es_coherente = False
    n_visibles = len(desplazamientos_activos)

    if n_visibles >= 1:
        arr_disp = np.array(desplazamientos_activos, dtype=np.float32)
        mediana_vec = np.median(arr_disp, axis=0)
        mag_mediana = float(np.linalg.norm(mediana_vec))

        if mag_mediana >= umbral_mov_eje:
            if n_visibles >= 2:
                diferencias = np.linalg.norm(arr_disp - mediana_vec, axis=1)
                tolerancia = max(MAX_DISPERSION_VECTOR, mag_mediana * 0.50)
                puntos_coherentes = diferencias <= tolerancia
                puntos_en_mov = int(np.sum(puntos_coherentes))
                ratio_consenso = puntos_en_mov / float(len(arr_disp))
                if ratio_consenso >= PORCENTAJE_CONSENSO and puntos_en_mov >= 1:
                    es_coherente = True
                    vector_mov = mediana_vec
                    movimiento_bruto = mag_mediana
            else:
                es_coherente = True
                vector_mov = mediana_vec
                movimiento_bruto = mag_mediana
                puntos_en_mov = 1

    raw_dx = float(vector_mov[0]) if es_coherente else 0.0
    raw_dy = -float(vector_mov[1]) if es_coherente else 0.0

    return (
        pts_finales.reshape(-1, 1, 2).astype(np.float32),
        coords_ancla,
        patrones,
        patrones_base,
        estados_oclusion,
        movimiento_bruto,
        raw_dx,
        raw_dy,
        puntos_en_mov,
        es_coherente,
        n_visibles,
    )


inicializar_carpeta_registro()

CAMARA_INDICE = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 0
cap = cv2.VideoCapture(CAMARA_INDICE)

ret, prev_frame = cap.read()
if not ret:
    cap.release()
    exit()

prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
H_img, W_img = prev_gray.shape

fps_cam = cap.get(cv2.CAP_PROP_FPS)
fps_reportado = fps_cam if (fps_cam and 1 < fps_cam <= 120) else 0.0
if not fps_cam or fps_cam <= 1 or fps_cam > 120:
    fps_cam = 30.0

try:
    BACKEND_CAMARA = cap.getBackendName()
except Exception:
    BACKEND_CAMARA = "?"

INFO_CAMARA = obtener_info_camara(cap, CAMARA_INDICE, BACKEND_CAMARA, W_img, H_img, fps_reportado)
imprimir_info_camara(INFO_CAMARA)

MAX_PUNTOS_AUTO = 10
MAX_PUNTOS_MANUAL = 10
lk_params = dict(
    winSize=(35, 35),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.02),
)

p0 = None
coords_ancla = []
patrones_puntos = []
patrones_base_puntos = []
estados_oclusion = []
modo_manual = True


def registrar_patrones_puntos(gray, puntos):
    global coords_ancla, patrones_puntos, patrones_base_puntos, estados_oclusion
    if puntos is None or len(puntos) == 0:
        coords_ancla = []
        patrones_puntos = []
        patrones_base_puntos = []
        estados_oclusion = []
        return
    pts_2d = puntos.reshape(-1, 2)
    coords_ancla = [np.round(pt).astype(np.float32) for pt in pts_2d]
    extraidos = [extraer_patron(gray, pt[0], pt[1]) for pt in pts_2d]
    patrones_puntos = [p.copy() if p is not None else None for p in extraidos]
    patrones_base_puntos = [p.copy() if p is not None else None for p in extraidos]
    estados_oclusion = [0 for _ in pts_2d]


CUADROS_MIN_SISMO = 2
ERROR_MAX_FLUJO = 25.0

rachas_movimiento = 0
TIEMPO_RETENCION = 1.5
nivel_retenido = 0
estado_retenido = "Normal"
color_retenido = VERDE
ultimo_pico_t = 0.0
intensidad_retenida = 0.0

historial_vectores = deque(maxlen=max(10, int(fps_cam * 1.2)))
ventana_mov = deque(maxlen=max(6, int(fps_cam * VENTANA_ENVOLVENTE_S)))
buffer_previo = deque(maxlen=int(fps_cam * 2))
grabando = False
writer_video = None
ruta_temp_video = ""
fecha_inicio_ev = ""
hora_inicio_ev = ""
t_inicio_ev = 0.0
t_ultimo_mov_ev = 0.0
nivel_max_ev = 0
frames_video_ev = 0   # cuadros ya escritos en el video del sismo (para ubicar cada segundo en el video)
muestras_ev = []   # (t_rel, dx, dy, magnitud, intensidad, pos_x, pos_y) por cuadro mientras el sismo esta activo

max_izq_ev = 0.0
max_der_ev = 0.0
max_abj_ev = 0.0
max_arr_ev = 0.0

MARGEN_POST_SISMO = 2.0
gauge_t = 0.0
intensidad_suave = 0.0
mostrar_puntos = True
NOMBRE_VENTANA_CAMARA = "Camara - Seguimiento"
NOMBRE_VENTANA_INTERFAZ = "Interfaz - Monitor Sismico"
ANCHO_INTERFAZ, ALTO_INTERFAZ = W_UI, H_UI
actualizar_umbrales_gauge(W_img, fps_cam)
BASE_INTERFAZ = construir_base(INFO_CAMARA)
umbral_lbl_dibujado = (round(_U_FUERTE * 2) / 2, round(_U_TERR * 2) / 2)
t_ultima_base = 0.0
contador_eventos = obtener_siguiente_num_evento() - 1
if not OPENPYXL_OK:
    print("[Registro] Aviso: falta 'openpyxl' para guardar cada sismo en una hoja de Excel. "
          "Instalalo con:  pip install openpyxl   (mientras tanto, cada sismo se guarda en CSV)")

trayectoria = deque(maxlen=150)
historial_intensidad = deque(maxlen=200)
fps_medido = 0.0
t_frame_prev = time.time()
contador_cuadros = 0
cajas_personas_actuales = []
curr_bgr = prev_frame.copy()


def finalizar_grabacion():
    global grabando, writer_video, contador_eventos, pos_total_x, pos_total_y
    if not grabando or writer_video is None:
        return

    writer_video.release()
    writer_video = None
    grabando = False

    hora_fin_ev = time.strftime("%H:%M:%S")
    duracion = max(0.1, time.time() - t_inicio_ev)
    etiqueta_niv = nombre_nivel_corto(nivel_max_ev)
    pico_total_ref = max(max_der_ev, max_izq_ev, max_arr_ev, max_abj_ev)

    nombre_final = (
        f"sismo_{fecha_inicio_ev}_{hora_inicio_ev.replace(':', '-')}_"
        f"{etiqueta_niv}_max{pico_total_ref:.1f}px.mp4"
    )
    ruta_final = os.path.join(CARPETA_GRABACIONES, nombre_final)

    if os.path.exists(ruta_temp_video):
        os.replace(ruta_temp_video, ruta_final)

    num_ev = max(obtener_siguiente_num_evento(), contador_eventos + 1)
    fps_reg = fps_medido if fps_medido > 5.0 else fps_cam
    args_reg = (num_ev, fecha_inicio_ev, hora_inicio_ev, hora_fin_ev, duracion, nivel_max_ev,
                max_izq_ev, max_der_ev, max_abj_ev, max_arr_ev, nombre_final, list(muestras_ev), W_img, fps_reg)

    guardado = None
    if OPENPYXL_OK:
        try:
            guardado = guardar_detalle_sismo(*args_reg)
        except Exception as e:      # el monitoreo nunca debe caerse por un problema al guardar el registro
            print(f"[Registro] No se pudo guardar el sismo #{num_ev:03d} en Excel: {e}")
    if guardado is None:
        # Sin Excel (openpyxl no instalado o fallo): se guarda en CSV para no perder el sismo
        try:
            guardar_sismo_en_csv(*args_reg)
        except Exception as e:
            print(f"[Registro] No se pudo guardar el sismo #{num_ev:03d}: {e}")
    muestras_ev.clear()
    contador_eventos += 1

    # Reiniciar automaticamente X y Y al terminar de grabar
    pos_total_x = 0.0
    pos_total_y = 0.0
    trayectoria.clear()
    historial_vectores.clear()


def agregar_punto(gray, x, y):
    """Agrega un punto nuevo. Los demas conservan su ancla y su patron original."""
    global p0
    x, y = float(round(x)), float(round(y))
    nuevo = np.array([[[x, y]]], dtype=np.float32)
    pat = extraer_patron(gray, x, y)
    p0 = nuevo if (p0 is None or len(p0) == 0) else np.vstack((p0, nuevo))
    coords_ancla.append(np.array([x, y], dtype=np.float32))
    patrones_puntos.append(pat.copy() if pat is not None else None)
    patrones_base_puntos.append(pat.copy() if pat is not None else None)
    estados_oclusion.append(0)


def quitar_punto(idx):
    """Quita un punto y SU ancla/patron/estado (las listas siempre quedan alineadas con p0)."""
    global p0
    if p0 is None or not (0 <= idx < len(p0)):
        return
    p0 = np.delete(p0, idx, axis=0)
    for lista in (coords_ancla, patrones_puntos, patrones_base_puntos, estados_oclusion):
        if idx < len(lista):
            del lista[idx]
    if len(p0) == 0:
        p0 = None
        coords_ancla.clear()
        patrones_puntos.clear()
        patrones_base_puntos.clear()
        estados_oclusion.clear()


def manejar_clic(event, x, y, flags, param):
    global p0, modo_manual, mostrar_puntos

    if event == cv2.EVENT_LBUTTONDOWN:
        if punto_en_persona(x, y, cajas_personas_actuales):
            return
        mostrar_puntos = True

        if not modo_manual:
            modo_manual = True
            p0 = None
            registrar_patrones_puntos(curr_bgr, None)

        if p0 is not None and len(p0) >= MAX_PUNTOS_MANUAL:
            quitar_punto(0)
        agregar_punto(curr_bgr, x, y)

    elif event == cv2.EVENT_RBUTTONDOWN:
        if p0 is not None and len(p0) > 0:
            pts_2d = p0.reshape(-1, 2)
            distancias = np.linalg.norm(pts_2d - np.array([x, y]), axis=1)
            idx_cercano = int(np.argmin(distancias))
            if distancias[idx_cercano] <= 25.0:
                quitar_punto(idx_cercano)


cv2.namedWindow(NOMBRE_VENTANA_CAMARA)
cv2.namedWindow(NOMBRE_VENTANA_INTERFAZ)
cv2.setMouseCallback(NOMBRE_VENTANA_CAMARA, manejar_clic)
cv2.moveWindow(NOMBRE_VENTANA_CAMARA, 30, 40)
cv2.moveWindow(NOMBRE_VENTANA_INTERFAZ, W_img + 60, 40)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    ahora = time.time()
    dt_frame = ahora - t_frame_prev
    t_frame_prev = ahora
    if dt_frame > 0:
        fps_inst = 1.0 / dt_frame
        fps_medido = fps_inst if fps_medido == 0.0 else fps_medido * 0.92 + fps_inst * 0.08
    curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    curr_bgr = frame.copy()   # copia LIMPIA (sin puntos dibujados) para memorizar/comparar patrones a color

    contador_cuadros += 1
    if contador_cuadros % 3 == 1:
        cajas_personas_actuales = detectar_personas_cajas(curr_gray)

    dx_frame, dy_frame = 0.0, 0.0
    movimiento_bruto = 0.0
    puntos_en_mov = 0
    es_coherente = False
    n_visibles = 0

    if p0 is not None and len(p0) > 0:
        (
            p0, coords_ancla, patrones_puntos, patrones_base_puntos, estados_oclusion,
            movimiento_bruto, raw_dx, raw_dy, puntos_en_mov, es_coherente, n_visibles
        ) = seguir_puntos_con_patrones(
            prev_gray, curr_gray, p0, coords_ancla, patrones_puntos, patrones_base_puntos, estados_oclusion,
            lk_params, ERROR_MAX_FLUJO, W_img, H_img, UMBRAL_MOVIMIENTO_EJE, cajas_personas_actuales,
            curr_bgr=curr_bgr
        )
        if abs(raw_dx) >= UMBRAL_MOVIMIENTO_EJE:
            dx_frame = raw_dx
        if abs(raw_dy) >= UMBRAL_MOVIMIENTO_EJE:
            dy_frame = raw_dy

    historial_vectores.append((dx_frame, dy_frame))

    if not modo_manual and movimiento_bruto < 15.0 and (p0 is None or len(p0) < MAX_PUNTOS_AUTO):
        prev_len = len(p0) if p0 is not None else 0
        p0 = detectar_puntos_distribuidos(curr_gray, p0, max_puntos=MAX_PUNTOS_AUTO, cajas_personas=cajas_personas_actuales)
        if p0 is not None and len(p0) > prev_len:
            for idx_new in range(prev_len, len(p0)):
                pt_n = p0[idx_new].reshape(2)
                pat_n = extraer_patron(curr_bgr, pt_n[0], pt_n[1])
                coords_ancla.append(np.round(pt_n).astype(np.float32))
                patrones_puntos.append(pat_n.copy() if pat_n is not None else None)
                patrones_base_puntos.append(pat_n.copy() if pat_n is not None else None)
                estados_oclusion.append(0)

    if mostrar_puntos and p0 is not None and len(p0) > 0:
        for idx_pt, pt in enumerate(p0):
            nx, ny = map(int, pt.ravel())
            tapado = idx_pt < len(estados_oclusion) and estados_oclusion[idx_pt] > 0
            if tapado:
                # Punto tapado: congelado donde estaba, no participa en la deteccion
                cv2.circle(frame, (nx, ny), 9, AMARILLO, 1, AA)
                cv2.line(frame, (nx - 5, ny - 5), (nx + 5, ny + 5), AMARILLO, 1, AA)
                cv2.line(frame, (nx - 5, ny + 5), (nx + 5, ny - 5), AMARILLO, 1, AA)
            elif modo_manual:
                cv2.circle(frame, (nx, ny), 6, CIAN, 1, cv2.LINE_8)
                cv2.circle(frame, (nx, ny), 2, BLANCO, -1, cv2.LINE_8)
            else:
                cv2.circle(frame, (nx, ny), 3, (230, 230, 230), -1, cv2.LINE_8)

    cant_actual = len(p0) if p0 is not None else 0
    magnitud_mov = movimiento_bruto
    oscilaciones = contar_oscilaciones(historial_vectores, UMBRAL_MOVIMIENTO_EJE)

    movimiento_sismico_valido = decidir_sismo(
        es_coherente, magnitud_mov, puntos_en_mov, n_visibles, cant_actual, oscilaciones, nivel_retenido > 0
    )

    if movimiento_sismico_valido:
        rachas_movimiento += 1
    else:
        rachas_movimiento = 0

    intensidad_actual = magnitud_mov if rachas_movimiento >= CUADROS_MIN_SISMO else 0.0

    # Envolvente: intensidad SOSTENIDA de los ultimos ~0.5 s (un sismo hace vaiven: el valor de un cuadro
    # pasa por cero en cada cambio de sentido y un solo cuadro atipico no debe fijar el nivel)
    ventana_mov.append(intensidad_actual)
    intensidad_env = envolvente_intensidad(ventana_mov)
    actualizar_umbrales_gauge(W_img, fps_medido if fps_medido > 5.0 else fps_cam)
    # Si cambian los umbrales reales (segun los fps), se redibujan los numeros bajo la barra y del grafico
    umbral_lbl = (round(_U_FUERTE * 2) / 2, round(_U_TERR * 2) / 2)
    if umbral_lbl != umbral_lbl_dibujado and (ahora - t_ultima_base) > 1.0:
        BASE_INTERFAZ = construir_base(INFO_CAMARA)
        umbral_lbl_dibujado = umbral_lbl
        t_ultima_base = ahora

    if cant_actual == 0 and modo_manual:
        ventana_mov.clear()
        intensidad_env = 0.0
        nivel_retenido = 0
        estado_retenido = "Sin Puntos - EN ESPERA"
        color_retenido = GRIS
        intensidad_retenida = 0.0
        rachas_movimiento = 0
    else:
        if movimiento_sismico_valido:
            pos_total_x += dx_frame
            pos_total_y += dy_frame

        fps_ref = fps_medido if fps_medido > 5.0 else fps_cam
        estado_actual, color_actual, nivel_actual = evaluar_nivel(intensidad_env, W_img, fps_ref)

        if nivel_actual >= nivel_retenido and nivel_actual > 0:
            nivel_retenido = nivel_actual
            estado_retenido = estado_actual
            color_retenido = color_actual
            intensidad_retenida = max(intensidad_retenida, intensidad_env)
            ultimo_pico_t = ahora
        elif nivel_retenido > 0:
            if intensidad_env >= intensidad_retenida * 0.6:
                intensidad_retenida = intensidad_env
            if (ahora - ultimo_pico_t) > TIEMPO_RETENCION:
                nivel_retenido = nivel_actual
                estado_retenido = estado_actual
                color_retenido = color_actual
                intensidad_retenida = intensidad_env
                if nivel_actual > 0:
                    ultimo_pico_t = ahora
        elif nivel_retenido == 0:
            estado_retenido = estado_actual
            color_retenido = color_actual
            intensidad_retenida = intensidad_env

    # La barra sube rapido y baja suave (constantes de tiempo en segundos, independientes de los fps)
    dt_barra = min(0.25, max(1e-3, dt_frame))
    if intensidad_env > intensidad_suave:
        tau_barra = TAU_SUBIDA_BARRA
    else:   # baja suave mientras el nivel sigue retenido; rapido cuando ya volvio a Normal
        tau_barra = TAU_BAJADA_BARRA if nivel_retenido > 0 else TAU_BAJADA_NORMAL
    intensidad_suave += (intensidad_env - intensidad_suave) * (1.0 - math.exp(-dt_barra / tau_barra))
    if intensidad_env <= 0.0 and intensidad_suave < 0.03:
        intensidad_suave = 0.0
    intensidad_barra = intensidad_suave
    gauge_t = pos_gauge(intensidad_barra)

    trayectoria.append((pos_total_x, pos_total_y))
    historial_intensidad.append(intensidad_barra)

    panel_interfaz = BASE_INTERFAZ.copy()
    dibujar_interfaz(
        panel_interfaz, trayectoria, historial_intensidad, estado_retenido, nivel_retenido, color_retenido,
        gauge_t, ahora, pos_total_x, pos_total_y, intensidad_barra, fps_medido, INFO_CAMARA,
        modo_manual, cant_actual, grabando, (ahora - t_inicio_ev) if grabando else 0.0,
        (max_izq_ev, max_der_ev, max_abj_ev, max_arr_ev), contador_eventos
    )

    if nivel_retenido > 0:
        t_ultimo_mov_ev = ahora
        if not grabando:
            grabando = True
            fecha_inicio_ev = time.strftime("%Y-%m-%d")
            hora_inicio_ev = time.strftime("%H:%M:%S")
            t_inicio_ev = ahora
            nivel_max_ev = nivel_retenido
            muestras_ev.clear()

            max_izq_ev = abs(min(0.0, pos_total_x))
            max_der_ev = max(0.0, pos_total_x)
            max_abj_ev = abs(min(0.0, pos_total_y))
            max_arr_ev = max(0.0, pos_total_y)

            ruta_temp_video = os.path.join(CARPETA_GRABACIONES, f"grabando_{int(ahora)}.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer_video = cv2.VideoWriter(ruta_temp_video, fourcc, fps_cam, (W_img, H_img))

            frames_video_ev = len(buffer_previo)
            for f_prev in buffer_previo:
                writer_video.write(f_prev)
            buffer_previo.clear()
        else:
            if nivel_retenido > nivel_max_ev:
                nivel_max_ev = nivel_retenido

            if pos_total_x < 0 and abs(pos_total_x) > max_izq_ev:
                max_izq_ev = abs(pos_total_x)
            if pos_total_x > 0 and pos_total_x > max_der_ev:
                max_der_ev = pos_total_x
            if pos_total_y < 0 and abs(pos_total_y) > max_abj_ev:
                max_abj_ev = abs(pos_total_y)
            if pos_total_y > 0 and pos_total_y > max_arr_ev:
                max_arr_ev = pos_total_y

        # Muestra para el detalle por segundo (solo mientras el sismo esta activo)
        muestras_ev.append((
            ahora - t_inicio_ev,
            dx_frame if movimiento_sismico_valido else 0.0,
            dy_frame if movimiento_sismico_valido else 0.0,
            magnitud_mov if movimiento_sismico_valido else 0.0,
            intensidad_env, pos_total_x, pos_total_y,
            frames_video_ev / float(fps_cam),
        ))

        if writer_video is not None:
            writer_video.write(frame)
            frames_video_ev += 1
    else:
        if grabando:
            if writer_video is not None:
                writer_video.write(frame)
            if (ahora - t_ultimo_mov_ev) >= MARGEN_POST_SISMO:
                finalizar_grabacion()
        else:
            buffer_previo.append(frame.copy())

    if nivel_retenido > 0:
        cv2.rectangle(frame, (0, 0), (W_img - 1, H_img - 1), color_retenido, 6)

    cv2.imshow(NOMBRE_VENTANA_CAMARA, frame)
    cv2.imshow(NOMBRE_VENTANA_INTERFAZ, panel_interfaz)

    prev_gray = curr_gray.copy()

    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord("q"):
        break
    if tecla == ord("p"):
        mostrar_puntos = not mostrar_puntos
    if tecla == ord("c"):
        modo_manual = False
        p0 = detectar_puntos_distribuidos(curr_gray, max_puntos=MAX_PUNTOS_AUTO, cajas_personas=cajas_personas_actuales)
        registrar_patrones_puntos(curr_bgr, p0)
    if tecla == ord("r"):
        pos_total_x = 0.0
        pos_total_y = 0.0
        trayectoria.clear()
        historial_vectores.clear()

if grabando:
    finalizar_grabacion()

cap.release()
cv2.destroyAllWindows()
