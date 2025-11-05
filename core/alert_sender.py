import requests
import time
from .config import BACKEND_NODE_URL

def send_alert(id_baia, conf):
    payload = {
        "id_baia": id_baia,
        "tipo": "convulsao",
        "confianca": round(conf, 3),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")
    }

    try:
        response = requests.post(BACKEND_NODE_URL, json=payload, timeout=10)

        if response.ok:
            print(f"[Baia {id_baia}] ✅ Alerta enviado com sucesso ({conf*100:.1f}%)")
        else:
            print(f"[Baia {id_baia}] ⚠️ Falha ao enviar alerta - HTTP {response.status_code}")
            print("Resposta:", response.text)

    except requests.exceptions.ConnectionError:
        print(f"[Baia {id_baia}] ❌ Erro: não foi possível conectar ao backend ({BACKEND_NODE_URL})")

    except requests.exceptions.Timeout:
        print(f"[Baia {id_baia}] ⏱ Timeout ao tentar enviar alerta.")

    except Exception as e:
        print(f"[Baia {id_baia}] ⚙️ Erro inesperado ao enviar alerta: {e}")
