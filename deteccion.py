import os
import sys

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
# 1. CARGAR Y CONVERTIR LA IMAGEN
# ─────────────────────────────────────────────
# Puedes pasar el nombre de cualquier imagen dentro de la carpeta del proyecto:
# python deteccion.py mi_imagen.jpg
imagen_nombre = sys.argv[1] if len(sys.argv) > 1 else None
imagen_nombre = "prueba.jpg"  # Cambia esto por el nombre de tu imagen si quieres

if imagen_nombre and os.path.exists(imagen_nombre):
    img = Image.open(imagen_nombre).convert("L")
else:
    # Generamos una imagen de prueba si no pasas ninguna imagen
    # (un cuadrado blanco sobre fondo negro = bordes claros)
    img_array = np.zeros((200, 200), dtype=np.uint8)
    img_array[50:150, 50:150] = 255  # cuadrado blanco
    img = Image.fromarray(img_array)

# ─────────────────────────────────────────────
# 2. DEFINIR LOS KERNELS SOBEL (son matrices!)
# ─────────────────────────────────────────────
# Detecta bordes verticales (cambios en eje X)
sobel_x = np.array([
    [-1, 0, +1],
    [-2, 0, +2],
    [-1, 0, +1]
])

# Detecta bordes horizontales (cambios en eje Y)
sobel_y = np.array([
    [-1, -2, -1],
    [ 0,  0,  0],
    [+1, +2, +1]
])

# ─────────────────────────────────────────────
# 3. APLICAR LA CONVOLUCIÓN A MANO (con numpy)
# ─────────────────────────────────────────────
def convolucion(imagen_array, kernel):
    """
    Desliza el kernel por cada posición de la imagen
    y hace producto punto en cada paso.
    """
    alto, ancho = imagen_array.shape
    k = kernel.shape[0] // 2  # radio del kernel (1 para 3x3)
    resultado = np.zeros_like(imagen_array, dtype=np.float64)

    for i in range(k, alto - k):
        for j in range(k, ancho - k):
            # Extraer el fragmento de imagen del tamaño del kernel
            fragmento = imagen_array[i-k:i+k+1, j-k:j+k+1]
            # Producto elemento a elemento + suma = producto punto
            resultado[i, j] = np.sum(fragmento * kernel)

    return resultado

# Convertir imagen a array de numpy
img_np = np.array(img, dtype=np.float64)

# Aplicar ambos kernels
bordes_x = convolucion(img_np, sobel_x)
bordes_y = convolucion(img_np, sobel_y)

# Combinar ambas direcciones (magnitud del gradiente)
bordes_totales = np.sqrt(bordes_x**2 + bordes_y**2)

# Normalizar a rango 0-255 para visualizar
maximo = bordes_totales.max()
if maximo > 0:
    bordes_totales = (bordes_totales / maximo * 255).astype(np.uint8)
else:
    bordes_totales = bordes_totales.astype(np.uint8)

# ─────────────────────────────────────────────
# 4. MOSTRAR LOS RESULTADOS
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
fig.suptitle("Detección de Bordes con Convolución (Filtro Sobel)", fontsize=14)

axes[0].imshow(img_np, cmap="gray")
axes[0].set_title("Imagen original\n(matriz de píxeles)")
axes[0].axis("off")

axes[1].imshow(np.abs(bordes_x), cmap="gray")
axes[1].set_title("Sobel X\n(bordes verticales)")
axes[1].axis("off")

axes[2].imshow(bordes_totales, cmap="gray")
axes[2].set_title("Resultado final\n(todos los bordes)")
axes[2].axis("off")

plt.tight_layout()
plt.savefig("resultado_bordes.png", dpi=150)
plt.show()

print("✅ Imagen guardada como resultado_bordes.png")

# ─────────────────────────────────────────────
# BONUS: Ver los números reales de la imagen
# ─────────────────────────────────────────────
print("\nFragmento de la imagen original (zona del borde):")
print(img_np[45:55, 45:55].astype(int))

print("\nMisma zona después del filtro Sobel X:")
print(bordes_x[45:55, 45:55].astype(int))