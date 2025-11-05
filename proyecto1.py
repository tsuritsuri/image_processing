from PIL import Image
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, median_filter
from scipy.signal import wiener
from skimage import restoration
import os
import warnings

warnings.filterwarnings('ignore')

def calcular_nmse(img_original, img_contaminada):
    mse = np.mean((img_original - img_contaminada) ** 2)
    mse_ref = np.var(img_original)
    nmse = mse / (mse_ref + 1e-10)
    return nmse, mse


def calcular_snr_db(img_original, img_contaminada):
    ruido = img_original - img_contaminada
    potencia_señal = np.mean(img_original ** 2)
    potencia_ruido = np.mean(ruido ** 2)
    snr_db = 10 * np.log10((potencia_señal + 1e-10) / (potencia_ruido + 1e-10))
    return snr_db


def redimensionar_imagen(img_original, nuevo_ancho=256):
    altura_original = img_original.size[1]
    ancho_original = img_original.size[0]
    razón_aspecto = altura_original / ancho_original
    
    nuevo_alto = int(nuevo_ancho * razón_aspecto)
    
    img_resized = img_original.resize((nuevo_ancho, nuevo_alto), Image.LANCZOS)
    return np.array(img_resized).astype(np.float32) / 255.0, (nuevo_ancho, nuevo_alto)


def agregar_ruido_gaussiano(img, sigma=0.1):
    ruido = np.random.normal(0, sigma, img.shape)
    img_ruidosa = img + ruido
    return np.clip(img_ruidosa, 0, 1)


def agregar_ruido_salt_pepper(img, densidad=0.05):
    img_sp = img.copy()
    num_pixeles = img.size
    num_sp = int(densidad * num_pixeles)
    
    # Generar índices aleatorios
    indices = np.random.choice(num_pixeles, num_sp, replace=False)
    
    # Generar valores (sal=1.0 o pimienta=0.0) de una vez
    valores = np.random.choice([0.0, 1.0], size=num_sp)
    
    # Asignar todos de golpe (vectorizado)
    img_sp.flat[indices] = valores
    
    return img_sp

def agregar_ruido_uniforme(img, amplitud=0.08):
    ruido = np.random.uniform(-amplitud, amplitud, img.shape)
    img_uniforme = img + ruido
    return np.clip(img_uniforme, 0, 1)

# Validar existencia del archivo
archivo_imagen = 'CT_AbdomenLiver.bmp'

if not os.path.exists(archivo_imagen):
    archivos = [f for f in os.listdir('.') if f.endswith(('.bmp', '.jpg', '.png'))]
    for f in archivos:
        print(f"      - {f}")
    exit(1)

try:
    img_original_pil = Image.open(archivo_imagen).convert('L')
    img_redimensionada, nuevas_dimensiones = redimensionar_imagen(img_original_pil, nuevo_ancho=256)
    
    # Guardar imagen redimensionada
    Image.fromarray((img_redimensionada * 255).astype(np.uint8)).save('imagen_redimensionada.png')
    
except Exception as e:
    exit(1)

# Ruido Gaussiano
sigma_gaussian = 0.1
img_gaussiana = agregar_ruido_gaussiano(img_redimensionada, sigma=sigma_gaussian)
nmse_gauss, mse_gauss = calcular_nmse(img_redimensionada, img_gaussiana)
snr_db_gauss = calcular_snr_db(img_redimensionada, img_gaussiana)

print(f"  Parámetros: σ = {sigma_gaussian}")
print(f"  NMSE: {nmse_gauss:.6f} | SNRdB: {snr_db_gauss:.4f} dB | MSE: {mse_gauss:.6f}")

# Ruido Sal-Pimienta
densidad_sp = 0.05
img_salt_pepper = agregar_ruido_salt_pepper(img_redimensionada, densidad=densidad_sp)
nmse_sp, mse_sp = calcular_nmse(img_redimensionada, img_salt_pepper)
snr_db_sp = calcular_snr_db(img_redimensionada, img_salt_pepper)

print(f"  Parámetros: densidad = {densidad_sp*100}%")
print(f"  NMSE: {nmse_sp:.6f} | SNRdB: {snr_db_sp:.4f} dB | MSE: {mse_sp:.6f}")

# Ruido Uniforme
amplitud_uniforme = 0.08
img_uniforme = agregar_ruido_uniforme(img_redimensionada, amplitud=amplitud_uniforme)
nmse_unif, mse_unif = calcular_nmse(img_redimensionada, img_uniforme)
snr_db_unif = calcular_snr_db(img_redimensionada, img_uniforme)

print(f"  Parámetros: amplitud = [-{amplitud_uniforme}, {amplitud_uniforme}]")
print(f"  NMSE: {nmse_unif:.6f} | SNRdB: {snr_db_unif:.4f} dB | MSE: {mse_unif:.6f}")

# Seleccionar ruido gaussiano como principal
img_con_ruido = img_gaussiana
nmse_sin_filtrar = nmse_gauss
snr_db_sin_filtrar = snr_db_gauss

print(f"  NMSE sin filtrar: {nmse_sin_filtrar:.6f}")
print(f"  SNRdB sin filtrar: {snr_db_sin_filtrar:.4f} dB")

# Guardar imágenes con ruido
Image.fromarray((img_gaussiana * 255).astype(np.uint8)).save('imagen_gaussiana.png')
Image.fromarray((img_salt_pepper * 255).astype(np.uint8)).save('imagen_salt_pepper.png')
Image.fromarray((img_uniforme * 255).astype(np.uint8)).save('imagen_uniforme.png')

resultados_filtros = {}

# Filtro 1: Gaussiano
img_gauss_filter = gaussian_filter(img_con_ruido, sigma=1.0)
nmse_gf, mse_gf = calcular_nmse(img_redimensionada, img_gauss_filter)
snr_db_gf = calcular_snr_db(img_redimensionada, img_gauss_filter)
mejora_gf = ((nmse_sin_filtrar - nmse_gf) / nmse_sin_filtrar) * 100
resultados_filtros['Gaussiano'] = {
    'imagen': img_gauss_filter,
    'nmse': nmse_gf,
    'snr_db': snr_db_gf,
    'mse': mse_gf,
    'mejora': mejora_gf
}
print(f"   ✓ NMSE: {nmse_gf:.6f} | SNRdB: {snr_db_gf:.4f} dB | Mejora: {mejora_gf:.2f}%")

# Filtro 2: Mediana
img_median = median_filter(img_con_ruido, size=3)
nmse_med, mse_med = calcular_nmse(img_redimensionada, img_median)
snr_db_med = calcular_snr_db(img_redimensionada, img_median)
mejora_med = ((nmse_sin_filtrar - nmse_med) / nmse_sin_filtrar) * 100
resultados_filtros['Mediana'] = {
    'imagen': img_median,
    'nmse': nmse_med,
    'snr_db': snr_db_med,
    'mse': mse_med,
    'mejora': mejora_med
}
print(f"   ✓ NMSE: {nmse_med:.6f} | SNRdB: {snr_db_med:.4f} dB | Mejora: {mejora_med:.2f}%")

# Filtro 3: Wiener
img_wiener = wiener(img_con_ruido, mysize=(5, 5))
nmse_wien, mse_wien = calcular_nmse(img_redimensionada, img_wiener)
snr_db_wien = calcular_snr_db(img_redimensionada, img_wiener)
mejora_wien = ((nmse_sin_filtrar - nmse_wien) / nmse_sin_filtrar) * 100
resultados_filtros['Wiener'] = {
    'imagen': img_wiener,
    'nmse': nmse_wien,
    'snr_db': snr_db_wien,
    'mse': mse_wien,
    'mejora': mejora_wien
}
print(f"   ✓ NMSE: {nmse_wien:.6f} | SNRdB: {snr_db_wien:.4f} dB | Mejora: {mejora_wien:.2f}%")

# Filtro 4: Non-Local Means (NLM)
img_nlm = restoration.denoise_nl_means(
    img_con_ruido,
    h=0.1,
    fast_mode=True,
    patch_size=5,
    patch_distance=7
)
nmse_nlm, mse_nlm = calcular_nmse(img_redimensionada, img_nlm)
snr_db_nlm = calcular_snr_db(img_redimensionada, img_nlm)
mejora_nlm = ((nmse_sin_filtrar - nmse_nlm) / nmse_sin_filtrar) * 100
resultados_filtros['NLM'] = {
    'imagen': img_nlm,
    'nmse': nmse_nlm,
    'snr_db': snr_db_nlm,
    'mse': mse_nlm,
    'mejora': mejora_nlm
}
print(f"   ✓ NMSE: {nmse_nlm:.6f} | SNRdB: {snr_db_nlm:.4f} dB | Mejora: {mejora_nlm:.2f}%")

# Guardar todas las imágenes filtradas
Image.fromarray((img_gauss_filter * 255).astype(np.uint8)).save('imagen_filtro_gaussiano.png')
Image.fromarray((img_median * 255).astype(np.uint8)).save('imagen_filtro_mediana.png')
Image.fromarray((img_wiener * 255).astype(np.uint8)).save('imagen_filtro_wiener.png')
Image.fromarray((img_nlm * 255).astype(np.uint8)).save('imagen_filtro_nlm.png')

# Identificar mejor filtro
mejor_filtro_nombre = min(resultados_filtros.items(), key=lambda x: x[1]['nmse'])[0]
mejor_filtro = resultados_filtros[mejor_filtro_nombre]

# Guardar imagen denoizada óptima
Image.fromarray((mejor_filtro['imagen'] * 255).astype(np.uint8)).save('imagen_denoizada_optima.png')


datos_tabla = {
    'Filtro': ['Sin Filtrar', 'Gaussiano', 'Mediana', 'Wiener', 'NLM'],
    'NMSE': [nmse_sin_filtrar, 
             resultados_filtros['Gaussiano']['nmse'],
             resultados_filtros['Mediana']['nmse'], 
             resultados_filtros['Wiener']['nmse'],
             resultados_filtros['NLM']['nmse']],
    'SNRdB': [snr_db_sin_filtrar, 
              resultados_filtros['Gaussiano']['snr_db'],
              resultados_filtros['Mediana']['snr_db'], 
              resultados_filtros['Wiener']['snr_db'],
              resultados_filtros['NLM']['snr_db']],
    'Mejora NMSE (%)': [0.0, 
                        resultados_filtros['Gaussiano']['mejora'],
                        resultados_filtros['Mediana']['mejora'], 
                        resultados_filtros['Wiener']['mejora'],
                        resultados_filtros['NLM']['mejora']]
}

df_resultados = pd.DataFrame(datos_tabla)
print("\n" + df_resultados.to_string(index=False))

# Guardar resultados en CSV
df_resultados.to_csv('resultados_denoising.csv', index=False)