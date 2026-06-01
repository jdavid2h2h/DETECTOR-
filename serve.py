from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib import request, error
import json
import os


PORT = int(os.environ.get("PORT", "8000"))
HF_MODEL = "Hello-SimpleAI/chatgpt-detector-roberta"
HF_URL = f"https://api-inference.huggingface.co/models/{HF_MODEL}"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"


def json_response(handler, status, payload):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def read_json(handler):
    length = int(handler.headers.get("Content-Length", "0"))
    if length > 2_000_000:
        raise ValueError("El texto es demasiado grande para procesarlo en una sola petición.")
    raw = handler.rfile.read(length).decode("utf-8")
    return json.loads(raw or "{}")


def post_json(url, payload, headers):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = request.Request(url, data=data, headers=headers, method="POST")
    try:
        with request.urlopen(req, timeout=60) as res:
            body = res.read().decode("utf-8")
            return res.status, json.loads(body or "null")
    except error.HTTPError as exc:
        body = exc.read().decode("utf-8")
        try:
            parsed = json.loads(body or "{}")
        except json.JSONDecodeError:
            parsed = {"error": body or str(exc)}
        return exc.code, parsed


def build_humanize_prompt(style, text):
    prompts = {
        "natural": "Reescribe el texto para que suene natural y humano. Usa un tono conversacional, varía la longitud de las oraciones y evita frases demasiado perfectas o repetitivas. Mantén el significado original. Responde solo con el texto reescrito.",
        "academico": "Reescribe el texto en un estilo académico, claro y humano. Mantén precisión y formalidad, pero evita estructuras robóticas o repetitivas. Responde solo con el texto reescrito.",
        "simple": "Reescribe el texto de forma simple y directa. Usa frases cortas, vocabulario cotidiano y párrafos claros. Responde solo con el texto reescrito.",
        "creativo": "Reescribe el texto con más personalidad y ritmo. Usa imágenes concretas y variación de frases, manteniendo el mensaje central. Responde solo con el texto reescrito.",
    }
    return f"{prompts.get(style, prompts['natural'])}\n\nTexto a reescribir:\n\n{text}"


class Handler(SimpleHTTPRequestHandler):
    def do_POST(self):
        if self.path == "/api/detect":
            self.detect()
            return
        if self.path == "/api/humanize":
            self.humanize()
            return
        json_response(self, 404, {"error": "Ruta no encontrada."})

    def detect(self):
        try:
            payload = read_json(self)
            text = (payload.get("text") or "").strip()
            token = payload.get("token") or os.environ.get("HF_TOKEN", "")

            if not token.startswith("hf_"):
                json_response(self, 400, {"error": "Guarda un token válido de Hugging Face o define HF_TOKEN en el servidor."})
                return
            if len(text) < 100:
                json_response(self, 400, {"error": "El texto es muy corto. Necesitas al menos 100 caracteres."})
                return

            fragment = text[:1200]
            status, data = post_json(
                HF_URL,
                {"inputs": fragment},
                {
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
            )

            if status < 200 or status >= 300:
                message = data.get("error") if isinstance(data, dict) else None
                json_response(self, status, {"error": message or f"Error de Hugging Face ({status})."})
                return

            json_response(self, 200, {"data": data, "fragment": fragment})
        except Exception as exc:
            json_response(self, 500, {"error": str(exc)})

    def humanize(self):
        try:
            api_key = os.environ.get("ANTHROPIC_API_KEY", "")
            payload = read_json(self)
            text = (payload.get("text") or "").strip()
            style = payload.get("style") or "natural"

            if not api_key:
                json_response(self, 501, {
                    "error": "Para humanizar necesitas configurar ANTHROPIC_API_KEY en el servidor. La detección sí puede funcionar solo con el token de Hugging Face."
                })
                return
            if len(text) < 50:
                json_response(self, 400, {"error": "El texto es muy corto. Necesitas al menos 50 caracteres."})
                return

            status, data = post_json(
                ANTHROPIC_URL,
                {
                    "model": os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
                    "max_tokens": 1400,
                    "messages": [{"role": "user", "content": build_humanize_prompt(style, text)}],
                },
                {
                    "Content-Type": "application/json",
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                },
            )

            if status < 200 or status >= 300:
                message = None
                if isinstance(data, dict) and isinstance(data.get("error"), dict):
                    message = data["error"].get("message")
                json_response(self, status, {"error": message or f"Error de Anthropic ({status})."})
                return

            blocks = data.get("content") if isinstance(data, dict) else []
            output = "".join(block.get("text", "") for block in blocks if isinstance(block, dict)).strip()
            if not output:
                json_response(self, 502, {"error": "Anthropic no devolvió texto."})
                return

            json_response(self, 200, {"text": output})
        except Exception as exc:
            json_response(self, 500, {"error": str(exc)})


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"Detector IA listo en http://localhost:{PORT}")
    server.serve_forever()
