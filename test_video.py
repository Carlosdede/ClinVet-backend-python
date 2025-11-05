import cv2
import requests
from collections import deque
from datetime import datetime, timezone
from core.inferencia import analyze_frames
from core.config import CLIP_LEN


NODE_URL = "https://clinvet-backend.onrender.com/alerts"

BAIAS = {
    "Baia 1": 1,
    "Baia 2": 2,
    "Baia 3": 3
}

NOME_BAIA = "Baia 1" 
ID_BAIA = BAIAS[NOME_BAIA]

def enviar_alerta(tipo, confianca):
    data = {
        "tipo": tipo,
        "confianca": float(f"{confianca:.2f}"),
        "id_baia": ID_BAIA,  
        "data_hora": datetime.now(timezone.utc).isoformat()
    }

    try:
        r = requests.post(NODE_URL, json=data, timeout=5)
        if r.status_code in (200, 201):
            print(f"[{NOME_BAIA}] Alerta enviado com sucesso ({confianca*100:.1f}%).")
        else:
            print(f"[{NOME_BAIA}] Erro ao enviar alerta: {r.status_code} - {r.text}")
    except Exception as e:
        print(f"[{NOME_BAIA}] Falha na conexão com o backend: {e}")

def testar_video(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Erro ao abrir o vídeo: {video_path}")
        return

    print(f"Analisando vídeo: {video_path}")
    buffer = deque(maxlen=CLIP_LEN)
    frame_count = 0
    alerta_enviado = False

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            buffer.append(frame)

            # Roda inferência a cada CLIP_LEN frames
            if len(buffer) == CLIP_LEN:
                status, conf, _ = analyze_frames(list(buffer))
                print(f"[Frame {frame_count}] → {status} ({conf*100:.1f}%)")

                if status == "convulsao" and not alerta_enviado:
                    print(f"[⚠️ ALERTA] Convulsão detectada ({conf*100:.1f}%)")
                    enviar_alerta(status, conf)
                    alerta_enviado = True

    except KeyboardInterrupt:
        print("Análise interrompida manualmente (Ctrl+C).")

    finally:
        cap.release()
        print("✅ Análise finalizada.")

if __name__ == "__main__":
    #video_path = "videos/normal-01.mp4"
    video_path = "videos/convulsao-01.mp4"
    testar_video(video_path)
