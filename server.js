const http = require('http');
const fs = require('fs');
const path = require('path');

const PORT = Number(process.env.PORT || 8000);
const PUBLIC_DIR = __dirname;
const HF_MODEL = 'Hello-SimpleAI/chatgpt-detector-roberta';
const HF_URL = `https://api-inference.huggingface.co/models/${HF_MODEL}`;
const ANTHROPIC_URL = 'https://api.anthropic.com/v1/messages';

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.ico': 'image/x-icon'
};

function sendJson(res, status, payload) {
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8' });
  res.end(JSON.stringify(payload));
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    let body = '';
    req.on('data', chunk => {
      body += chunk;
      if (body.length > 2_000_000) {
        reject(new Error('El texto es demasiado grande para procesarlo en una sola petición.'));
        req.destroy();
      }
    });
    req.on('end', () => {
      try {
        resolve(body ? JSON.parse(body) : {});
      } catch {
        reject(new Error('La petición no tiene un JSON válido.'));
      }
    });
    req.on('error', reject);
  });
}

function serveStatic(req, res) {
  const url = new URL(req.url, `http://${req.headers.host}`);
  const requestedPath = decodeURIComponent(url.pathname === '/' ? '/index.html' : url.pathname);
  const filePath = path.normalize(path.join(PUBLIC_DIR, requestedPath));

  if (!filePath.startsWith(PUBLIC_DIR)) {
    res.writeHead(403);
    res.end('Forbidden');
    return;
  }

  fs.readFile(filePath, (err, data) => {
    if (err) {
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end('No encontrado');
      return;
    }

    const ext = path.extname(filePath).toLowerCase();
    res.writeHead(200, { 'Content-Type': MIME_TYPES[ext] || 'application/octet-stream' });
    res.end(data);
  });
}

async function detect(req, res) {
  try {
    const { text, token } = await readBody(req);
    const hfToken = token || process.env.HF_TOKEN;

    if (!hfToken || !hfToken.startsWith('hf_')) {
      sendJson(res, 400, { error: 'Guarda un token válido de Hugging Face o define HF_TOKEN en el servidor.' });
      return;
    }

    if (!text || text.trim().length < 100) {
      sendJson(res, 400, { error: 'El texto es muy corto. Necesitas al menos 100 caracteres.' });
      return;
    }

    const fragment = text.trim().slice(0, 1200);
    const hfRes = await fetch(HF_URL, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${hfToken}`,
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({ inputs: fragment })
    });

    const raw = await hfRes.text();
    let data;
    try {
      data = raw ? JSON.parse(raw) : null;
    } catch {
      data = raw;
    }

    if (!hfRes.ok) {
      const message = data && data.error ? data.error : `Error de Hugging Face (${hfRes.status}).`;
      sendJson(res, hfRes.status, { error: message });
      return;
    }

    sendJson(res, 200, { data, fragment });
  } catch (err) {
    sendJson(res, 500, { error: err.message || 'No se pudo conectar con el servidor.' });
  }
}

function buildHumanizePrompt(style, text) {
  const prompts = {
    natural: 'Reescribe el texto para que suene natural y humano. Usa un tono conversacional, varía la longitud de las oraciones y evita frases demasiado perfectas o repetitivas. Mantén el significado original. Responde solo con el texto reescrito.',
    academico: 'Reescribe el texto en un estilo académico, claro y humano. Mantén precisión y formalidad, pero evita estructuras robóticas o repetitivas. Responde solo con el texto reescrito.',
    simple: 'Reescribe el texto de forma simple y directa. Usa frases cortas, vocabulario cotidiano y párrafos claros. Responde solo con el texto reescrito.',
    creativo: 'Reescribe el texto con más personalidad y ritmo. Usa imágenes concretas y variación de frases, manteniendo el mensaje central. Responde solo con el texto reescrito.'
  };

  return `${prompts[style] || prompts.natural}\n\nTexto a reescribir:\n\n${text}`;
}

async function humanize(req, res) {
  try {
    const apiKey = process.env.ANTHROPIC_API_KEY;
    const { text, style = 'natural' } = await readBody(req);

    if (!apiKey) {
      sendJson(res, 501, {
        error: 'Para humanizar necesitas configurar ANTHROPIC_API_KEY en el servidor. La detección sí puede funcionar solo con el token de Hugging Face.'
      });
      return;
    }

    if (!text || text.trim().length < 50) {
      sendJson(res, 400, { error: 'El texto es muy corto. Necesitas al menos 50 caracteres.' });
      return;
    }

    const anthropicRes = await fetch(ANTHROPIC_URL, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'x-api-key': apiKey,
        'anthropic-version': '2023-06-01'
      },
      body: JSON.stringify({
        model: process.env.ANTHROPIC_MODEL || 'claude-sonnet-4-20250514',
        max_tokens: 1400,
        messages: [{ role: 'user', content: buildHumanizePrompt(style, text.trim()) }]
      })
    });

    const data = await anthropicRes.json().catch(() => null);
    if (!anthropicRes.ok) {
      const message = data && data.error && data.error.message
        ? data.error.message
        : `Error de Anthropic (${anthropicRes.status}).`;
      sendJson(res, anthropicRes.status, { error: message });
      return;
    }

    const output = Array.isArray(data.content)
      ? data.content.map(block => block.text || '').join('').trim()
      : '';

    if (!output) {
      sendJson(res, 502, { error: 'Anthropic no devolvió texto.' });
      return;
    }

    sendJson(res, 200, { text: output });
  } catch (err) {
    sendJson(res, 500, { error: err.message || 'No se pudo humanizar el texto.' });
  }
}

const server = http.createServer((req, res) => {
  if (req.method === 'POST' && req.url === '/api/detect') {
    detect(req, res);
    return;
  }

  if (req.method === 'POST' && req.url === '/api/humanize') {
    humanize(req, res);
    return;
  }

  if (req.method === 'GET' || req.method === 'HEAD') {
    serveStatic(req, res);
    return;
  }

  sendJson(res, 405, { error: 'Método no permitido.' });
});

server.listen(PORT, () => {
  console.log(`Detector IA listo en http://localhost:${PORT}`);
});
