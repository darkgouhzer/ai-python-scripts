import ffmpeg
import numpy as np
import subprocess
import os
import sys
import json
from scipy.io import wavfile
from scipy.signal import resample

# ─── CONFIGURACIÓN ───────────────────────────────────────────────
VIDEO_ENTRADA        = "stream.mkv"     # Tu archivo de video
VIDEO_SALIDA         = "resumen.mp4"    # Nombre del video resultado
UMBRAL_SILENCIO      = 0.01            # Sensibilidad: más bajo = detecta silencios más suaves (0.005–0.05)
DURACION_MIN_SILENCIO = 1.5            # Segundos mínimos de silencio para eliminar
PADDING_SEGUNDOS     = 1.4             # Segundos extra que se dejan antes/después de cada fragmento activo
# ─────────────────────────────────────────────────────────────────

def extraer_audio_numpy(video_path):
    audio_path = "audio_analisis.wav"
    print("Extrayendo audio para análisis...")
    (
        ffmpeg
        .input(video_path)
        .output(audio_path, ac=1, ar=22050, format="wav", map="0:a:1")
        .overwrite_output()
        .run(quiet=False)
    )
    sample_rate, data = wavfile.read(audio_path)
    if data.dtype != np.float32:
        data = data.astype(np.float32) / np.iinfo(data.dtype).max
    os.remove(audio_path)
    return sample_rate, data

def detectar_fragmentos_activos(sample_rate, audio_data, umbral, dur_min_silencio, padding):
    frame_size = int(sample_rate * 0.05)  # Frames de 50ms
    energia = [
        np.sqrt(np.mean(audio_data[i:i+frame_size]**2))
        for i in range(0, len(audio_data) - frame_size, frame_size)
    ]

    activo = [e > umbral for e in energia]
    duracion_frame = 0.05
    frames_min_silencio = int(dur_min_silencio / duracion_frame)
    frames_padding = int(padding / duracion_frame)

    # Suavizar: eliminar silencios cortos (ruido de fondo breve)
    for i in range(1, len(activo) - 1):
        if not activo[i] and activo[i-1] and activo[i+1]:
            activo[i] = True

    fragmentos = []
    en_fragmento = False
    inicio = 0

    for i, esta_activo in enumerate(activo):
        if esta_activo and not en_fragmento:
            inicio = max(0, i - frames_padding)
            en_fragmento = True
        elif not esta_activo and en_fragmento:
            silencio_siguiente = sum(1 for j in range(i, min(i + frames_min_silencio, len(activo))) if not activo[j])
            if silencio_siguiente >= frames_min_silencio:
                fin = min(len(activo) - 1, i + frames_padding)
                fragmentos.append((inicio * duracion_frame, fin * duracion_frame))
                en_fragmento = False

    if en_fragmento:
        fragmentos.append((inicio * duracion_frame, len(activo) * duracion_frame))

    # Fusionar fragmentos muy cercanos (menos de 1 segundo de separación)
    fusionados = []
    for frag in fragmentos:
        if fusionados and frag[0] - fusionados[-1][1] < 1.0:
            fusionados[-1] = (fusionados[-1][0], frag[1])
        else:
            fusionados.append(list(frag))

    return fusionados

def unir_fragmentos_ffmpeg(video_path, fragmentos, salida_path):
    lista_path = "fragmentos_temp.txt"
    clips_temp = []

    print(f"\nRecortando {len(fragmentos)} fragmentos activos...")
    for i, (inicio, fin) in enumerate(fragmentos):
        clip_path = f"frag_temp_{i:04d}.mp4"
        (
            ffmpeg
            .input(video_path, ss=inicio, to=fin)
            .output(clip_path, c="copy")
            .overwrite_output()
            .run(quiet=True)
        )
        clips_temp.append(clip_path)
        porcentaje = (i + 1) / len(fragmentos) * 100
        print(f"  [{porcentaje:5.1f}%] Fragmento {i+1}/{len(fragmentos)}  ({inicio:.1f}s → {fin:.1f}s)")

    # Crear archivo de lista para concatenar
    with open(lista_path, "w") as f:
        for clip in clips_temp:
            f.write(f"file '{clip}'\n")

    print(f"\nUniendo fragmentos en '{salida_path}'...")
    subprocess.run([
        "ffmpeg", "-f", "concat", "-safe", "0",
        "-i", lista_path, "-c", "copy", salida_path, "-y"
    ], check=True)

    # Limpiar temporales
    for clip in clips_temp:
        if os.path.exists(clip):
            os.remove(clip)
    os.remove(lista_path)

def obtener_duracion(video_path):
    probe = ffmpeg.probe(video_path)
    return float(probe["format"]["duration"])

def main():
    if not os.path.exists(VIDEO_ENTRADA):
        print(f"Error: no se encontró '{VIDEO_ENTRADA}'")
        sys.exit(1)

    duracion_original = obtener_duracion(VIDEO_ENTRADA)
    sample_rate, audio = extraer_audio_numpy(VIDEO_ENTRADA)

    print("Analizando audio para detectar silencios...")
    fragmentos = detectar_fragmentos_activos(
        sample_rate, audio,
        UMBRAL_SILENCIO,
        DURACION_MIN_SILENCIO,
        PADDING_SEGUNDOS
    )

    if not fragmentos:
        print("No se detectaron fragmentos activos. Prueba bajando el UMBRAL_SILENCIO.")
        return

    duracion_resumen = sum(f[1] - f[0] for f in fragmentos)
    reduccion = (1 - duracion_resumen / duracion_original) * 100

    print(f"\nVideo original:  {duracion_original/60:.1f} min")
    print(f"Resumen estimado: {duracion_resumen/60:.1f} min")
    print(f"Reducción:        {reduccion:.1f}% del video eliminado\n")

    unir_fragmentos_ffmpeg(VIDEO_ENTRADA, fragmentos, VIDEO_SALIDA)

    print(f"\n✅ Listo. Resumen guardado como '{VIDEO_SALIDA}'")

if __name__ == "__main__":
    main()
