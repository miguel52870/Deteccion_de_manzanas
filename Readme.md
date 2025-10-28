# Detección de Manzanas con YOLO

Proyecto para detectar manzanas en imágenes usando YOLO (Ultralytics). Incluye:
- Script para anotado automático (preparar dataset).
- Script de entrenamiento.
- Script de inferencia / pruebas.

## Estructura del repositorio
- [data.yaml](data.yaml) — configuración del dataset  
- [requirements.txt](requirements.txt) — dependencias del proyecto  
- [yolov8n.pt](yolov8n.pt) — peso base (se crea al ejecutar "auto_annotate.py")  
- [dataset/](dataset/) — imágenes y etiquetas en formato YOLO (se crea al ejecutar "auto_annotate.py")
- [prueba/](prueba/) — imágenes de prueba  
- [runs/](runs/) — resultados y checkpoints generados por los scripts (se crea al ejecutar "train.py")
- [scripts/auto_annotate.py](scripts/auto_annotate.py) — script de etiquetado automatico
- [scripts/train.py](scripts/train.py) — script de entrenamiento  
- [scripts/test.py](scripts/test.py) — script de inferencia 

## Requisitos
- Python 3.8+  
- Recomendado: crear y activar un entorno virtual:
  - Windows (PowerShell):
    - python -m venv .venv
    - .\.venv\Scripts\Activate.ps1
  - Windows (cmd):
    - python -m venv .venv
    - .\.venv\Scripts\activate.bat
- Instalar dependencias:
  - pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu121

Nota: Instalar una versión de PyTorch compatible con tu GPU (ver https://pytorch.org).

---

## data.yaml (ejemplo)
Contenido mínimo esperado:
```yaml
train: dataset/images/train
val:   dataset/images/val

nc: 1
names: ['manzana']
```

---

## Uso de los scripts (resumen con ejemplos)

1) scripts/auto_annotate.py — Anotado automático
- Propósito: detectar objetos con un modelo base y generar etiquetas en formato YOLO, además organiza dataset/images y dataset/labels.
- Ejemplo de uso:
  - python scripts/auto_annotate.py --input raw_images --output dataset --weights yolov8n.pt --conf 0.5 --val-split 0.2
- Parámetros típicos:
  - --input: carpeta con imágenes sin etiquetar
  - --output: carpeta base del dataset (images/, labels/)
  - --weights: peso base (si no existe, el script puede descargar uno)
  - --conf: umbral de confianza para generar anotaciones
  - --val-split: fracción para validación (ej. 0.2)
- Recomendación: revisar y corregir manualmente archivos .txt en dataset/labels/* antes de entrenar.

2) scripts/train.py — Entrenamiento
- Propósito: entrenar un modelo YOLO con el dataset generado.
- Ejemplo de uso:
  - python scripts/train.py --data: data.yaml --imgsz: 640 --epochs: 10  --device: 0 --name: manzana_detector_
- Salida: checkpoints y pesos en runs/detect/<name>/weights/best.pt

3) scripts/test.py — Inferencia / Pruebas
- Propósito: correr inferencia con un modelo entrenado sobre imágenes o directorios.
- Ejemplo de uso:
  - python scripts/test.py --model runs/detect/manzana_detector/weights/best.pt --source prueba/manzana_5.jpg --conf 0.8 --save
- Salida: imágenes con detecciones guardadas en runs/ (nombre de carpeta según parámetro del script).

---

## Formato esperado (YOLO)
- Para cada imagen: un archivo .txt con mismas dimensiones de nombre.
- Cada línea en .txt:
  - <class> <x_center> <y_center> <width> <height> (valores normalizados 0..1)

---

## Buenas prácticas / recomendaciones
- Verifica la calidad de las anotaciones automáticas y corrige falsos positivos/negativos manualmente.
- Empieza con pocas épocas y un tamaño de imagen pequeño para validar el flujo rápido.
- Aumenta batch/epochs/imágenes sólo después de verificar que las anotaciones son correctas.
- Si tienes GPU, asegúrate de instalar la versión de PyTorch con soporte CUDA y especificar --device en train.py.

---

## Resolución de problemas comunes
- ERROR: No se encuentra el modelo/archivo .pt
  - Verifica la ruta; si usas runs/detect/<name>/weights/best.pt confirma que la última ejecución generó best.pt.
- Entrenamiento muy lento o CUDA no disponible
  - Verifica instalación de PyTorch y drivers NVIDIA; para CPU usa --device cpu.
- Resultados vacíos en inferencia
  - Baja el umbral de confianza (--conf) o revisa que el modelo cargado sea el correcto.

---

## notas
- Ajusta parámetros (conf, img, epochs, batch) según tu hardware y calidad del dataset.
- Mantén respaldos de las anotaciones originales antes de editar masivamente.
- Para mejoras: considerar aumentos, balanceo de dataset y anotaciones manuales.

# Fin del README
