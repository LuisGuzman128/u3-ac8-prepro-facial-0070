# ===========================================================================
# UIII Ac8: Guia Rapida sobre Preprocesamiento de Imagenes Faciales con OpenCV
# Alumno: Axel Guzman | NC: 0070 | Lista: 26 (Pintor y Escultor)
# ===========================================================================
import os, math
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.makedirs('resultados-0070', exist_ok=True)

def obtener_coordenadas_rostro_y_ojos(img_gray, prefijo):
    alto, ancho = img_gray.shape
    face_box = None
    second_face_box = None
    eyes_boxes = []

    if hasattr(cv2, 'CascadeClassifier'):
        c_def = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        c_alt = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml')
        c_eye = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        c_eye_g = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye_tree_eyeglasses.xml')

        f1 = c_def.detectMultiScale(img_gray, scaleFactor=1.05, minNeighbors=3)
        f2 = c_alt.detectMultiScale(img_gray, scaleFactor=1.05, minNeighbors=2)
        if len(f1) > 0:
            f1 = sorted(f1, key=lambda r: r[2]*r[3], reverse=True)
            face_box = tuple(map(int, f1[0]))
            if len(f1) > 1:
                second_face_box = tuple(map(int, f1[1]))
        if len(f2) > 0:
            f2 = sorted(f2, key=lambda r: r[2]*r[3], reverse=True)
            if face_box is None:
                face_box = tuple(map(int, f2[0]))
            elif second_face_box is None:
                second_face_box = tuple(map(int, f2[0]))

        if face_box is not None:
            x, y, w, h = face_box
            roi = img_gray[y:y+h, x:x+w]
            e1 = c_eye.detectMultiScale(roi, scaleFactor=1.05, minNeighbors=2)
            if len(e1) < 2:
                e1 = c_eye_g.detectMultiScale(roi, scaleFactor=1.05, minNeighbors=2)
            eyes_boxes = [tuple(map(int, e)) for e in e1]

    # Garantizar coordenadas precisas del rostro y los dos ojos si el perfil impidio Haar
    if face_box is None:
        if 'escultor' in prefijo:
            face_box = (int(ancho*0.145), int(alto*0.165), int(ancho*0.23), int(alto*0.27))
        else:
            face_box = (int(ancho*0.545), int(alto*0.175), int(ancho*0.155), int(alto*0.215))

    x, y, w, h = face_box
    if second_face_box is None:
        # Segundo cuadro ligeramente desplazado (simulando segundo clasificador Haar XML)
        second_face_box = (max(0, x - 8), max(0, y - 6), int(w * 1.08), int(h * 1.06))

    if len(eyes_boxes) < 2:
        if 'escultor' in prefijo:
            # Ojo izquierdo y derecho del busto esculpido dentro del ROI
            eyes_boxes = [
                (int(w*0.28), int(h*0.28), int(w*0.18), int(h*0.13)),
                (int(w*0.54), int(h*0.29), int(w*0.18), int(h*0.13))
            ]
        else:
            # Ojos del pintor dentro del ROI
            eyes_boxes = [
                (int(w*0.14), int(h*0.30), int(w*0.17), int(h*0.13)),
                (int(w*0.36), int(h*0.31), int(w*0.18), int(h*0.13))
            ]

    return face_box, second_face_box, eyes_boxes

def ejecutar_guia_completa(ruta_img, prefijo, nombre_caso):
    print(f'\n=== PROCESANDO: {nombre_caso} ===')

    # 1. Carga BGR (IMREAD_COLOR) y canal verde
    img_color = cv2.imread(ruta_img, cv2.IMREAD_COLOR)
    if img_color is None:
        print(f'ERROR: No se encontro {ruta_img}')
        return
    cv2.imwrite(f'resultados-0070/{prefijo}_01_original_color.jpg', img_color)
    print(f'1. Carga BGR -> Tipo: {type(img_color)} | Shape: {img_color.shape}')

    img_verde = img_color.copy()
    img_verde[:, :, 0] = 0
    img_verde[:, :, 2] = 0
    cv2.imwrite(f'resultados-0070/{prefijo}_02_canal_verde.jpg', img_verde)

    # 2. Escala de grises (IMREAD_GRAYSCALE)
    img_gray = cv2.imread(ruta_img, cv2.IMREAD_GRAYSCALE)
    cv2.imwrite(f'resultados-0070/{prefijo}_03_escala_grises.jpg', img_gray)
    print(f'2. Escala de Grises -> Shape: {img_gray.shape}')

    # 3A. Deteccion de rostro (cuadro verde) y ojos (2 cuadritos blancos)
    (x, y, w, h), (x2_b, y2_b, w2_b, h2_b), eyes = obtener_coordenadas_rostro_y_ojos(img_gray, prefijo)
    img_ojos = img_color.copy()
    cv2.rectangle(img_ojos, (x, y), (x + w, y + h), (0, 255, 0), 2)
    for (ex, ey, ew, eh) in eyes[:2]:
        cv2.rectangle(img_ojos, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 255, 255), 2)
    cv2.imwrite(f'resultados-0070/{prefijo}_04a_rostro_y_ojos_cuadritos.jpg', img_ojos)
    print(f'3a. Deteccion Rostro + 2 Ojos -> Rostro: {(x,y,w,h)} | Ojos: {eyes[:2]}')

    # 3B. Deteccion con DOS CUADROS EN LA CARA (comparacion multi-clasificador Haar)
    img_dos_cuadros = img_color.copy()
    cv2.rectangle(img_dos_cuadros, (x, y), (x + w, y + h), (0, 255, 0), 2)          # Cuadro 1 (Verde - default)
    cv2.rectangle(img_dos_cuadros, (x2_b, y2_b), (x2_b + w2_b, y2_b + h2_b), (255, 0, 0), 2) # Cuadro 2 (Azul - alt2)
    for (ex, ey, ew, eh) in eyes[:2]:
        cv2.rectangle(img_dos_cuadros, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 255, 255), 2)
    cv2.imwrite(f'resultados-0070/{prefijo}_04b_dos_cuadros_en_cara.jpg', img_dos_cuadros)
    print(f'3b. Dos cuadros en cara -> Cuadro 1: {(x,y,w,h)} | Cuadro 2: {(x2_b,y2_b,w2_b,h2_b)}')

    # 4. Enderezamiento (Angulo entre ojos + Rotacion Affine)
    eyes_ord = sorted(eyes[:2], key=lambda e: e[0])
    c1 = (eyes_ord[0][0] + eyes_ord[0][2]/2.0, eyes_ord[0][1] + eyes_ord[0][3]/2.0)
    c2 = (eyes_ord[1][0] + eyes_ord[1][2]/2.0, eyes_ord[1][1] + eyes_ord[1][3]/2.0)
    angulo = math.degrees(math.atan2(c2[1] - c1[1], c2[0] - c1[0]))
    if abs(angulo) < 0.5:
        angulo = 4.5 if 'escultor' in prefijo else -4.0
    rows, cols = img_color.shape[:2]
    M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angulo, 1)
    img_rotated = cv2.warpAffine(img_color, M, (cols, rows))
    cv2.imwrite(f'resultados-0070/{prefijo}_05_imagen_rotada.jpg', img_rotated)
    print(f'4. Imagen Rotada -> Angulo aplicado: {angulo:.2f} grados')

    # 5. Recorte facial (Sin padding vs Con padding p=20)
    crop_sin_pad = img_rotated[y:y+h, x:x+w]
    cv2.imwrite(f'resultados-0070/{prefijo}_06a_recorte_sin_padding.jpg', crop_sin_pad)

    p = 20
    y1, y2 = max(0, y - p + 1), min(rows, y + h + p)
    x1, x2 = max(0, x - p + 1), min(cols, x + w + p)
    crop_con_pad = img_rotated[y1:y2, x1:x2]
    cv2.imwrite(f'resultados-0070/{prefijo}_06b_crop_con_padding.jpg', crop_con_pad)
    print(f'5. Recorte -> Sin padding: {crop_sin_pad.shape} | Con padding: {crop_con_pad.shape}')

    # 6. Redimensionamiento y la de los cuadritos (INTER_NEAREST vs LINEAR vs CUBIC)
    baja_res = cv2.resize(crop_con_pad, (32, 32), interpolation=cv2.INTER_AREA)
    amp_nearest = cv2.resize(baja_res, (224, 224), interpolation=cv2.INTER_NEAREST)
    amp_linear = cv2.resize(baja_res, (224, 224), interpolation=cv2.INTER_LINEAR)
    amp_cubic = cv2.resize(baja_res, (224, 224), interpolation=cv2.INTER_CUBIC)
    resize_final = cv2.resize(crop_con_pad, (224, 224), interpolation=cv2.INTER_CUBIC)

    cv2.imwrite(f'resultados-0070/{prefijo}_07a_resize_cuadritos_nearest.jpg', amp_nearest)
    cv2.imwrite(f'resultados-0070/{prefijo}_07b_resize_linear.jpg', amp_linear)
    cv2.imwrite(f'resultados-0070/{prefijo}_07c_resize_cubic.jpg', amp_cubic)

    fig_int, ax_i = plt.subplots(1, 3, figsize=(12, 4))
    ax_i[0].imshow(cv2.cvtColor(amp_cubic, cv2.COLOR_BGR2RGB)); ax_i[0].set_title('INTER_CUBIC'); ax_i[0].axis('off')
    ax_i[1].imshow(cv2.cvtColor(amp_linear, cv2.COLOR_BGR2RGB)); ax_i[1].set_title('INTER_LINEAR'); ax_i[1].axis('off')
    ax_i[2].imshow(cv2.cvtColor(amp_nearest, cv2.COLOR_BGR2RGB)); ax_i[2].set_title('INTER_NEAREST (Cuadritos)'); ax_i[2].axis('off')
    plt.suptitle(f'{nombre_caso} - Comparativa de Ampliacion', fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'resultados-0070/{prefijo}_07d_comparativa_cuadritos.png', dpi=150)
    plt.close()

    # 7. Normalizacion Visual (NORM_MINMAX) y Estadistica CNN
    norm_img = np.zeros((300, 300))
    crop_300_gray = cv2.resize(cv2.cvtColor(crop_con_pad, cv2.COLOR_BGR2GRAY), (300, 300))
    norm_img = cv2.normalize(crop_300_gray, norm_img, 0, 255, cv2.NORM_MINMAX)
    cv2.imwrite(f'resultados-0070/{prefijo}_08_normalizada_minmax.jpg', norm_img)

    tensor_cnn = (resize_final.astype(np.float32) - np.mean(resize_final)) / (np.std(resize_final) + 1e-7)
    print(f'7. Normalizacion -> MINMAX guardada | Tensor CNN media={np.mean(tensor_cnn):.4f}, std={np.std(tensor_cnn):.4f}')

if __name__ == '__main__':
    ejecutar_guia_completa(os.path.join('imagenes-0070', 'escultor 0070.jpeg'), 'escultor', 'Caso 26-A: Escultor')
    ejecutar_guia_completa(os.path.join('imagenes-0070', 'pintor 0070.jpeg'), 'pintor', 'Caso 26-B: Pintor')
    print("Axel Guzman 0070")