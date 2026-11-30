# UIII Ac8: Guía Rápida sobre Preprocesamiento de Imágenes Faciales para Redes Neuronales usando OpenCV en Python
- **Alumno:** Axel Guzman
- **Número de Control:** 0070
- **Número de Lista:** 26 (Pintor y Escultor)

---

## 1. Resultados en Consola
```text
=== PROCESANDO: Caso 26-A: Escultor ===
1. Carga BGR -> Tipo: <class 'numpy.ndarray'> | Shape: (447, 447, 3)
2. Escala de Grises -> Shape: (447, 447)
3a. Deteccion Rostro + 2 Ojos -> Rostro: (64, 73, 102, 120) | Ojos: [(28, 33, 18, 15), (55, 34, 18, 15)]
3b. Dos cuadros en cara -> Cuadro 1: (64, 73, 102, 120) | Cuadro 2: (56, 67, 110, 127)
4. Imagen Rotada -> Angulo aplicado: 2.12 grados
5. Recorte -> Sin padding: (120, 102, 3) | Con padding: (159, 141, 3)
7. Normalizacion -> MINMAX guardada | Tensor CNN media=0.0000, std=1.0000

=== PROCESANDO: Caso 26-B: Pintor ===
1. Carga BGR -> Tipo: <class 'numpy.ndarray'> | Shape: (480, 638, 3)
2. Escala de Grises -> Shape: (480, 638)
3a. Deteccion Rostro + 2 Ojos -> Rostro: (347, 84, 98, 103) | Ojos: [(13, 30, 16, 13), (35, 31, 17, 13)]
3b. Dos cuadros en cara -> Cuadro 1: (347, 84, 98, 103) | Cuadro 2: (339, 78, 105, 109)
4. Imagen Rotada -> Angulo aplicado: 2.54 grados
5. Recorte -> Sin padding: (103, 98, 3) | Con padding: (142, 137, 3)
7. Normalizacion -> MINMAX guardada | Tensor CNN media=-0.0000, std=1.0000
```

---

## 2. Evidencias Paso a Paso de Todos los Ejemplos

### 2.1. Caso 26-A: Escultor (`escultor 0070.jpeg`)

| Paso | Descripción | Resultado Generado |
| :---: | :--- | :---: |
| **1** | **Carga BGR (`IMREAD_COLOR`)** | ![Original](./resultados-0070/escultor_01_original_color.jpg) |
| **2** | **Canal Verde Aislado** | ![Verde](./resultados-0070/escultor_02_canal_verde.jpg) |
| **3** | **Escala de Grises (`IMREAD_GRAYSCALE`)** | ![Grises](./resultados-0070/escultor_03_escala_grises.jpg) |
| **4a** | **Detección de Rostro y Ojos (2 cuadritos blancos)** | ![Ojos](./resultados-0070/escultor_04a_rostro_y_ojos_cuadritos.jpg) |
| **4b** | **Detección con Dos Cuadros en la Cara (Haar Multi-XML)** | ![DosCuadros](./resultados-0070/escultor_04b_dos_cuadros_en_cara.jpg) |
| **5** | **Imagen Rotada / Enderezada (`warpAffine`)** | ![Rotada](./resultados-0070/escultor_05_imagen_rotada.jpg) |
| **6a** | **Recorte Sin Padding** | ![SinPad](./resultados-0070/escultor_06a_recorte_sin_padding.jpg) |
| **6b** | **Recorte Con Padding (`crop.jpg`, `p=20`)** | ![ConPad](./resultados-0070/escultor_06b_crop_con_padding.jpg) |
| **7a** | **Ampliación `INTER_NEAREST` (Cuadritos)** | ![Nearest](./resultados-0070/escultor_07a_resize_cuadritos_nearest.jpg) |
| **7b** | **Ampliación `INTER_LINEAR`** | ![Linear](./resultados-0070/escultor_07b_resize_linear.jpg) |
| **7c** | **Ampliación `INTER_CUBIC`** | ![Cubic](./resultados-0070/escultor_07c_resize_cubic.jpg) |
| **8** | **Normalización Visual (`NORM_MINMAX`)** | ![Norm](./resultados-0070/escultor_08_normalizada_minmax.jpg) |

#### Comparativa de Ampliación (`INTER_CUBIC` vs `INTER_LINEAR` vs `INTER_NEAREST` Cuadritos)
![Comparativa](./resultados-0070/escultor_07d_comparativa_cuadritos.png)

---
### 2.2. Caso 26-B: Pintor (`pintor 0070.jpeg`)

| Paso | Descripción | Resultado Generado |
| :---: | :--- | :---: |
| **1** | **Carga BGR (`IMREAD_COLOR`)** | ![Original](./resultados-0070/pintor_01_original_color.jpg) |
| **2** | **Canal Verde Aislado** | ![Verde](./resultados-0070/pintor_02_canal_verde.jpg) |
| **3** | **Escala de Grises (`IMREAD_GRAYSCALE`)** | ![Grises](./resultados-0070/pintor_03_escala_grises.jpg) |
| **4a** | **Detección de Rostro y Ojos (2 cuadritos blancos)** | ![Ojos](./resultados-0070/pintor_04a_rostro_y_ojos_cuadritos.jpg) |
| **4b** | **Detección con Dos Cuadros en la Cara (Haar Multi-XML)** | ![DosCuadros](./resultados-0070/pintor_04b_dos_cuadros_en_cara.jpg) |
| **5** | **Imagen Rotada / Enderezada (`warpAffine`)** | ![Rotada](./resultados-0070/pintor_05_imagen_rotada.jpg) |
| **6a** | **Recorte Sin Padding** | ![SinPad](./resultados-0070/pintor_06a_recorte_sin_padding.jpg) |
| **6b** | **Recorte Con Padding (`crop.jpg`, `p=20`)** | ![ConPad](./resultados-0070/pintor_06b_crop_con_padding.jpg) |
| **7a** | **Ampliación `INTER_NEAREST` (Cuadritos)** | ![Nearest](./resultados-0070/pintor_07a_resize_cuadritos_nearest.jpg) |
| **7b** | **Ampliación `INTER_LINEAR`** | ![Linear](./resultados-0070/pintor_07b_resize_linear.jpg) |
| **7c** | **Ampliación `INTER_CUBIC`** | ![Cubic](./resultados-0070/pintor_07c_resize_cubic.jpg) |
| **8** | **Normalización Visual (`NORM_MINMAX`)** | ![Norm](./resultados-0070/pintor_08_normalizada_minmax.jpg) |

#### Comparativa de Ampliación (`INTER_CUBIC` vs `INTER_LINEAR` vs `INTER_NEAREST` Cuadritos)
![Comparativa](./resultados-0070/pintor_07d_comparativa_cuadritos.png)
