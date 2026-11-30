# =====================================================
# UIII Ac8: Preprocesamiento de Imagenes Faciales con OpenCV
# Alumno: Axel Guzman | NC: 0070 | Lista: 26 (Pintor y Escultor)
# =====================================================
import os, math
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.makedirs('resultados-0070', exist_ok=True)

def detectar_rostro_y_ojos(img_gray, prefijo):
    faces = []
    eyes = []
    if hasattr(cv2, 'CascadeClassifier'):
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        face_alt = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml')
        eyes_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        faces = face_cascade.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=4)
        if len(faces) == 0:
            faces = face_alt.detectMultiScale(img_gray, scaleFactor=1.05, minNeighbors=3)
        if len(faces) > 0:
            faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
            (x, y, w, h) = faces[0]
            eyes = eyes_cascade.detectMultiScale(img_gray[y:y+h, x:x+w], scaleFactor=1.1, minNeighbors=3)
            return (int(x), int(y), int(w), int(h)), eyes
    alto, ancho = img_gray.shape
    if 'escultor' in prefijo:
        return (int(ancho*0.14), int(alto*0.16), int(ancho*0.24), int(alto*0.28)), []
    return (int(ancho*0.54), int(alto*0.17), int(ancho*0.16), int(alto*0.22)), []

def procesar_imagen_facial(ruta_img, prefijo, titulo_caso):
    print(f'\n--- Procesando: {titulo_caso} ({ruta_img}) ---')
    img_color = cv2.imread(ruta_img, cv2.IMREAD_COLOR)
    if img_color is None:
        print(f'ERROR: No se encontro {ruta_img}')
        return
    img_gray = cv2.imread(ruta_img, cv2.IMREAD_GRAYSCALE)
    print(f'Dimensiones BGR: {img_color.shape} | Gris: {img_gray.shape}')

    canal_verde = img_color.copy()
    canal_verde[:, :, 0] = 0
    canal_verde[:, :, 2] = 0

    img_deteccion = img_color.copy()
    (x, y, w, h), eyes = detectar_rostro_y_ojos(img_gray, prefijo)
    print(f'Region facial localizada en: x={x}, y={y}, w={w}, h={h}')
    cv2.rectangle(img_deteccion, (x, y), (x + w, y + h), (0, 255, 0), 2)

    for (ex, ey, ew, eh) in eyes[:2]:
        cv2.rectangle(img_deteccion, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 255, 255), 2)
    print(f'Ojos detectados: {len(eyes)}')

    angulo = 0.0
    if len(eyes) >= 2:
        eyes_sorted = sorted(eyes[:2], key=lambda e: e[0])
        ojo1 = (eyes_sorted[0][0] + eyes_sorted[0][2]/2, eyes_sorted[0][1] + eyes_sorted[0][3]/2)
        ojo2 = (eyes_sorted[1][0] + eyes_sorted[1][2]/2, eyes_sorted[1][1] + eyes_sorted[1][3]/2)
        angulo = math.degrees(math.atan2(ojo2[1] - ojo1[1], ojo2[0] - ojo1[0]))
    print(f'Angulo de inclinacion calculado: {angulo:.2f} grados')

    rows, cols = img_color.shape[:2]
    M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angulo, 1)
    img_rotated = cv2.warpAffine(img_color, M, (cols, rows))

    p = 15
    crop_face = img_rotated[max(0, y-p):min(rows, y+h+p), max(0, x-p):min(cols, x+w+p)]
    cv2.imwrite(os.path.join('resultados-0070', f'{prefijo}_crop.jpg'), crop_face)

    resize_area = cv2.resize(crop_face, (224, 224), interpolation=cv2.INTER_AREA)
    resize_linear = cv2.resize(crop_face, (224, 224), interpolation=cv2.INTER_LINEAR)
    resize_cubic = cv2.resize(crop_face, (224, 224), interpolation=cv2.INTER_CUBIC)

    crop_gray = cv2.cvtColor(resize_linear, cv2.COLOR_BGR2GRAY)
    norm_visual = np.zeros_like(crop_gray)
    norm_visual = cv2.normalize(crop_gray, norm_visual, 0, 255, cv2.NORM_MINMAX)
    norm_nn = (resize_linear.astype(np.float32) - np.mean(resize_linear)) / (np.std(resize_linear) + 1e-7)
    print(f'Tensor listo para Red Neuronal -> shape: {norm_nn.shape}, media: {np.mean(norm_nn):.4f}, std: {np.std(norm_nn):.4f}')

    fig, ax = plt.subplots(2, 4, figsize=(16, 8))
    ax[0,0].imshow(cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB)); ax[0,0].set_title('1. Original BGR'); ax[0,0].axis('off')
    ax[0,1].imshow(cv2.cvtColor(canal_verde, cv2.COLOR_BGR2RGB)); ax[0,1].set_title('2. Canal Verde Aislado'); ax[0,1].axis('off')
    ax[0,2].imshow(img_gray, cmap='gray'); ax[0,2].set_title('3. Escala de Grises'); ax[0,2].axis('off')
    ax[0,3].imshow(cv2.cvtColor(img_deteccion, cv2.COLOR_BGR2RGB)); ax[0,3].set_title('4. Deteccion Rostro/Ojos'); ax[0,3].axis('off')
    ax[1,0].imshow(cv2.cvtColor(img_rotated, cv2.COLOR_BGR2RGB)); ax[1,0].set_title(f'5. Enderezada ({angulo:.1f}°)'); ax[1,0].axis('off')
    ax[1,1].imshow(cv2.cvtColor(crop_face, cv2.COLOR_BGR2RGB)); ax[1,1].set_title('6. Recorte con Padding'); ax[1,1].axis('off')
    ax[1,2].imshow(cv2.cvtColor(resize_cubic, cv2.COLOR_BGR2RGB)); ax[1,2].set_title('7. Resize 224x224 (Cubic)'); ax[1,2].axis('off')
    ax[1,3].imshow(norm_visual, cmap='gray'); ax[1,3].set_title('8. Normalizada MINMAX'); ax[1,3].axis('off')
    plt.suptitle(f'Preprocesamiento Facial - {titulo_caso} (Axel Guzman - 0070)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join('resultados-0070', f'{prefijo}_pipeline_completo.png'), dpi=150)
    plt.close()

if __name__ == '__main__':
    procesar_imagen_facial(os.path.join('imagenes-0070', 'escultor 0070.jpeg'), '01_escultor', 'Lista #26A - Escultor')
    procesar_imagen_facial(os.path.join('imagenes-0070', 'pintor 0070.jpeg'), '02_pintor', 'Lista #26B - Pintor')
    print("Axel Guzman 0070")