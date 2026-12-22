from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from prometheus_client import generate_latest
import psutil
from app.config import settings
from app.routers import detection
from app.monitoring import REQUEST_COUNT, CPU_USAGE, RAM_USAGE

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Minimal, ultra-fast API for detecting signatures in images and PDFs using YOLOX-S and ONNX Runtime.",
)

# Enable CORS (Cross-Origin Resource Sharing)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include the detection endpoints
app.include_router(detection.router, tags=["Detection"])


@app.on_event("startup")
async def startup_event():
    """
    Runs model warmup on startup to pre-compile the ONNX graph
    """
    from app.services.detector import detector_service

    detector_service.warmup()


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def home():
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Signature Detector</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; max-width: 900px; margin: 32px auto; padding: 0 16px; background: #0f172a; color: #e2e8f0; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 20px; margin-bottom: 18px; }
    h1 { margin: 0 0 6px; font-size: 22px; color: #38bdf8; }
    p.sub { margin: 0 0 16px; color: #94a3b8; font-size: 14px; }
    input[type=file] { display: block; margin-bottom: 12px; color: #cbd5e1; }
    button { background: #2563eb; color: #fff; border: none; padding: 10px 18px; border-radius: 6px; font-weight: 600; cursor: pointer; }
    button:disabled { opacity: 0.6; cursor: not-allowed; }
    .badge { display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 13px; font-weight: 600; }
    .yes { background: #065f46; color: #6ee7b7; }
    .no { background: #7f1d1d; color: #fca5a5; }
    img.result-img { max-width: 100%; border-radius: 8px; border: 1px solid #475569; margin-top: 12px; }
    pre { background: #0f172a; padding: 10px; border-radius: 6px; overflow-x: auto; font-size: 12px; color: #cbd5e1; }
    a { color: #38bdf8; }
  </style>
</head>
<body>
  <div class="card">
    <h1>Handwritten Signature Detector</h1>
    <p class="sub">Upload an Image (PNG/JPG) or PDF. Only images/pages with detected signatures will be shown with bounding boxes. (<a href="/docs">Swagger Docs</a>)</p>
    <input id="fileInput" type="file" accept="image/*,.pdf,application/pdf" />
    <button id="runBtn" onclick="runDetect()">Detect Signatures</button>
    <span id="status" style="margin-left: 12px; font-size: 14px; color: #94a3b8;"></span>
  </div>
  <div id="output"></div>
  <script>
    async function runDetect() {
      const input = document.getElementById('fileInput');
      const btn = document.getElementById('runBtn');
      const status = document.getElementById('status');
      const out = document.getElementById('output');
      if (!input.files.length) { alert('Please select an image or PDF file.'); return; }
      const file = input.files[0];
      const isPdf = file.name.toLowerCase().endsWith('.pdf') || file.type === 'application/pdf';
      const fd = new FormData();
      fd.append('file', file);
      btn.disabled = true;
      status.textContent = 'Processing...';
      out.innerHTML = '';
      try {
        const url = isPdf ? '/detect/pdf?include_base64=true' : '/detect?include_base64=true';
        const res = await fetch(url, { method: 'POST', body: fd });
        const data = await res.json();
        if (!res.ok) {
          out.innerHTML = `<div class="card"><span class="badge no">Error</span><pre>${JSON.stringify(data, null, 2)}</pre></div>`;
          return;
        }
        if (isPdf) {
          const cleanJson = {
            ...data,
            pages: data.pages.map(({ annotated_image_base64, ...rest }) => rest),
          };
          if (!data.has_signature) {
            out.innerHTML = `<div class="card"><span class="badge no">No Signature Detected</span><p>Scanned ${data.total_pages} page(s). No signatures found, so no page images are shown.</p><pre>${JSON.stringify(cleanJson, null, 2)}</pre></div>`;
            return;
          }
          let html = `<div class="card"><span class="badge yes">Signatures Found: ${data.total_signatures}</span><p>Total Pages: ${data.total_pages} | Pages with Signatures: <b>${data.pages_with_signatures.join(', ')}</b> (${data.inference_time_ms} ms)</p><pre>${JSON.stringify(cleanJson, null, 2)}</pre></div>`;
          for (const p of data.pages) {
            if (!p.has_signature) continue;
            html += `<div class="card"><b>Page ${p.page}</b> — ${p.count} signature(s) | Confidence: ${p.confidence}<pre>Boxes: ${JSON.stringify(p.boxes)}\nPDF Boxes: ${JSON.stringify(p.pdf_boxes)}</pre><img class="result-img" src="data:image/png;base64,${p.annotated_image_base64}" /></div>`;
          }
          out.innerHTML = html;
        } else {
          const { annotated_image_base64, ...cleanJson } = data;
          if (!data.has_signature) {
            out.innerHTML = `<div class="card"><span class="badge no">No Signature Detected</span><p>No signature found in this image, so no picture is shown.</p><pre>${JSON.stringify(cleanJson, null, 2)}</pre></div>`;
            return;
          }
          out.innerHTML = `<div class="card"><span class="badge yes">Signature Detected (${data.count})</span><p>Max Confidence: ${data.confidence} | Time: ${data.inference_time_ms} ms</p><pre>${JSON.stringify(cleanJson, null, 2)}</pre><img class="result-img" src="data:image/png;base64,${annotated_image_base64}" /></div>`;
        }
      } catch (err) {
        out.innerHTML = `<div class="card"><span class="badge no">Request Failed</span><pre>${err}</pre></div>`;
      } finally {
        btn.disabled = false;
        status.textContent = '';
      }
    }
  </script>
</body>
</html>"""


@app.get("/health", tags=["Health"])
async def health_check():
    """
    API Health status check
    """
    REQUEST_COUNT.labels(endpoint="/health", status="200").inc()
    return {"status": "healthy", "service": settings.PROJECT_NAME}


@app.get("/metrics")
def metrics():
    # Record current server hardware utilization
    CPU_USAGE.set(psutil.cpu_percent())
    RAM_USAGE.set(psutil.virtual_memory().percent)
    return Response(generate_latest(), media_type="text/plain")
