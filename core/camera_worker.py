import cv2
import time
from collections import deque
from .alert_sender import send_alert
from .config import *
from .inferencia import analyze_frames
from datetime import datetime, timezone

class CameraWorker:
    def __init__(self, baia, source):
        self.baia = baia
        self.source = source
        self.buffer = deque(maxlen=int(WINDOW_SECONDS * 30))
        self.cap = cv2.VideoCapture(source) 
        self.last_infer = 0

        # Controle de cooldown (5 minutos)
        self.ultimo_alerta = 0
        self.COOLDOWN_MINUTOS = 5  

    def run(self):
        if not self.cap.isOpened():
            print(f"[{self.baia}] Falha ao abrir câmera: {self.source}")
            return

        print(f"[{self.baia}] Capturando vídeo da câmera IP... (Ctrl+C para encerrar)")

        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print(f"[{self.baia}] Frame inválido recebido, tentando novamente...")
                    time.sleep(0.5)
                    continue

                self.buffer.append(frame)
                now = time.time()

                # Chama a inferência periodicamente
                if now - self.last_infer > INFERENCE_INTERVAL and len(self.buffer) >= CLIP_LEN:
                    self.infer()
                    self.last_infer = now

        except KeyboardInterrupt:
            print(f"[{self.baia}]  Monitoramento interrompido manualmente (Ctrl+C).")

        finally:
            self.cap.release()
            cv2.destroyAllWindows()
            print(f"[{self.baia}] Monitoramento finalizado com segurança.")

    def infer(self):
        status, conf, annotated = analyze_frames(list(self.buffer))

        if status == "convulsao":
            agora = time.time()
            tempo_desde_ultimo = agora - self.ultimo_alerta

            if tempo_desde_ultimo >= self.COOLDOWN_MINUTOS * 60:
                print(f"[{self.baia}] ⚠️ Convulsão detectada ({conf*100:.1f}%)")

              
                send_alert(self.baia, conf)

                self.ultimo_alerta = agora
            else:
                faltam = (self.COOLDOWN_MINUTOS * 60 - tempo_desde_ultimo) / 60
                print(f"[{self.baia}] Convulsão detectada, mas em cooldown ({faltam:.1f} min restantes)")

        elif status == "normal":
            print(f"[{self.baia}] Normal ({conf*100:.1f}%)")

        elif status == "sem_cachorro":
            print(f"[{self.baia}] Nenhum cachorro detectado")
