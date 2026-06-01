# Detector IA

App web para detectar texto generado por IA y, opcionalmente, humanizarlo.

## Ejecutar con Python

```bash
python serve.py
```

Abre:

```text
http://localhost:8000
```

Si el puerto 8000 ya esta ocupado, usa otro:

```bash
$env:PORT="8001"
python serve.py
```

No abras el HTML desde WhatsApp ni como `content://...`, porque el navegador móvil puede bloquear las peticiones externas y mostrar `Failed to fetch`.

Si tienes Node instalado, también puedes usar:

```bash
npm start
```

## Tokens

Para detección puedes pegar tu token de Hugging Face en la interfaz o iniciar el servidor con:

```bash
$env:HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxx"
npm start
```

Para humanización con Claude necesitas:

```bash
$env:ANTHROPIC_API_KEY="sk-ant-xxxxxxxxxxxxx"
npm start
```

La API de Anthropic se llama desde el servidor, no desde el navegador.
