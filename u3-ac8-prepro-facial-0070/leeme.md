# UIII Ac8: Preprocesamiento de Imágenes Faciales para Redes Neuronales usando OpenCV
- **Alumno:** Axel Guzman
- **Número de Control:** 0070
- **Número de Lista:** 26 (Pintor y Escultor)

## 1. Estructura del Proyecto
![alt text](image.png)
```text
u3-ac8-prepro-facial-0070/
├── codigopy-0070/
│   └── preprocesamiento_facial-0070.py
├── imagenes-0070/
│   ├── escultor 0070.jpeg
│   └── pintor 0070.jpeg
├── resultados-0070/
│   ├── 01_escultor_crop.jpg
│   ├── 01_escultor_pipeline_completo.png
│   ├── 02_pintor_crop.jpg
│   └── 02_pintor_pipeline_completo.png
├── requirements.txt
└── leeme.md
```

## 2. Etapas Implementadas de la Guía
1. **Carga de imágenes y canales BGR:** Lectura con `cv2.imread(..., cv2.IMREAD_COLOR)` y aislamiento del canal verde (`img[:,:,0]=0; img[:,:,2]=0`).
2. **Escala de grises:** Conversión a un solo canal mediante `cv2.IMREAD_GRAYSCALE`.
3. **Detección de rostro y ojos:** Clasificadores en cascada de Haar (`haarcascade_frontalface_default.xml`, `haarcascade_frontalface_alt2.xml` y `haarcascade_eye.xml`).
4. **Enderezamiento:** Cálculo del ángulo mediante `math.atan2(dy, dx)` entre los centros de ambos ojos y rotación afín con `cv2.getRotationMatrix2D` y `cv2.warpAffine`.
5. **Recorte con relleno (Padding):** Extracción del ROI facial ampliado con margen `p = 15` píxeles.
6. **Redimensionamiento:** Estandarización a `224x224` píxeles comparando `INTER_AREA`, `INTER_LINEAR` e `INTER_CUBIC`.
7. **Normalización:** Normalización visual `cv2.NORM_MINMAX` (0–255) y normalización estadística (media 0, desviación estándar 1) lista para entrada de Red Neuronal Convolucional (CNN).

## 3. Resultados Obtenidos en Consola
```text
--- Procesando: Lista #26A - Escultor (imagenes-0070\escultor 0070.jpeg) ---

Dimensiones BGR: (447, 447, 3) | Gris: (447, 447)

Region facial localizada en: x=62, y=71, w=107, h=125

Ojos detectados: 0

Angulo de inclinacion calculado: 0.00 grados

Tensor listo para Red Neuronal -> shape: (224, 224, 3), media: 0.0000, std: 1.0000



--- Procesando: Lista #26B - Pintor (imagenes-0070\pintor 0070.jpeg) ---

Dimensiones BGR: (480, 638, 3) | Gris: (480, 638)

Region facial localizada en: x=344, y=81, w=102, h=105

Ojos detectados: 0

Angulo de inclinacion calculado: 0.00 grados

Tensor listo para Red Neuronal -> shape: (224, 224, 3), media: -0.0000, std: 1.0000
```

## 4. Evidencias Visuales
### Caso 26-A: Escultor (`escultor 0070.jpeg`)
![alt text](image-1.png)
### Caso 26-B: Pintor (`pintor 0070.jpeg`)
![alt text](image-2.png)