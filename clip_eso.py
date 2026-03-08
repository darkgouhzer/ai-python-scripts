import whisper
import ffmpeg
import os
import sys

# ─── CONFIGURACIÓN ───────────────────────────────────────────────
VIDEO_ENTRADA    = "stream.mkv"       # Nombre de tu archivo de video
PALABRA_CLAVE    = "clip eso"         # Frase que dices en voz durante el stream
SEGUNDOS_ANTES   = 20                 # Segundos a capturar ANTES de que digas la frase
SEGUNDOS_DESPUES = 10                 # Segundos a capturar DESPUÉS de la frase
CARPETA_SALIDA   = "clips_voz"        # Carpeta donde se guardan los clips
MODELO_WHISPER   = "medium"          # Opciones: tiny, base, small, medium, large
# ─────────────────────────────────────────────────────────────────

def obtener_duracion(video_path):
    probe = ffmpeg.probe(video_path)
    return float(probe["format"]["duration"])

def extraer_audio(video_path, audio_path):
    print("Extrayendo audio del video...")
    (
        ffmpeg
        .input(video_path)
        .output(audio_path, ac=1, ar=16000, format="wav")
        .overwrite_output()
        .run(quiet=True)
    )

def recortar_clip(video_path, inicio, fin, salida_path):
    inicio = max(0, inicio)
    (
        ffmpeg
        .input(video_path, ss=inicio, to=fin)
        .output(salida_path, c="copy")
        .overwrite_output()
        .run(quiet=True)
    )

def main():
    if not os.path.exists(VIDEO_ENTRADA):
        print(f"Error: no se encontró el archivo '{VIDEO_ENTRADA}'")
        sys.exit(1)

    os.makedirs(CARPETA_SALIDA, exist_ok=True)
    audio_temp = "audio_temp.wav"

    extraer_audio(VIDEO_ENTRADA, audio_temp)

    print(f"Transcribiendo con Whisper (modelo: {MODELO_WHISPER})...")
    print("Esto puede tardar varios minutos dependiendo del tamaño del video...\n")
    modelo = whisper.load_model(MODELO_WHISPER)
    resultado = modelo.transcribe(audio_temp, language="es", verbose=False)

    momentos = []
    for segmento in resultado["segments"]:
        texto = segmento["text"].lower().strip()
        if PALABRA_CLAVE in texto:
            momentos.append(segmento["start"])
            print(f"  Detectado '{PALABRA_CLAVE}' en {segmento['start']:.1f}s → '{segmento['text'].strip()}'")

    if not momentos:
        print(f"\nNo se detectó la frase '{PALABRA_CLAVE}' en el video.")
        os.remove(audio_temp)
        return

    duracion_total = obtener_duracion(VIDEO_ENTRADA)
    print(f"\nTotal de momentos detectados: {len(momentos)}")
    print("Recortando clips...\n")

    for i, tiempo in enumerate(momentos):
        inicio  = tiempo - SEGUNDOS_ANTES
        fin     = min(tiempo + SEGUNDOS_DESPUES, duracion_total)
        salida  = os.path.join(CARPETA_SALIDA, f"clip_{i+1:02d}_t{int(tiempo)}s.mp4")
        recortar_clip(VIDEO_ENTRADA, inicio, fin, salida)
        print(f"  Clip {i+1:02d} guardado: {salida}  ({inicio:.1f}s → {fin:.1f}s)")

    os.remove(audio_temp)
    print(f"\nListo. {len(momentos)} clip(s) guardados en '{CARPETA_SALIDA}/'")

if __name__ == "__main__":
    main()
