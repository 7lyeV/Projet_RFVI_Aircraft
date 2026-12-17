"""Small local browser interface for aircraft detection and classification."""
from __future__ import annotations

import base64
import binascii
import json
import mimetypes
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse
import uuid

from src.inference import run


HOST = "127.0.0.1"
PORT = 8765
MAX_IMAGE_BYTES = 18 * 1024 * 1024
ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "results" / "web_predictions"

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Aircraft Detection &amp; Classification</title>
<style>
:root{color-scheme:dark;--bg:#0b1020;--panel:#131b2e;--line:#293650;--text:#edf3ff;--muted:#9aa9c3;--blue:#71a7ff;--green:#58d6a0}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at top,#192744,var(--bg) 60%);color:var(--text);font:16px/1.5 system-ui,Segoe UI,sans-serif;min-height:100vh}
main{max-width:1100px;margin:0 auto;padding:48px 22px 72px}h1{font-size:clamp(28px,5vw,42px);line-height:1.1;margin:0 0 12px;letter-spacing:-.03em}.lead{color:var(--muted);margin:0 0 28px}
.card{background:linear-gradient(145deg,#172238,#111a2b);border:1px solid var(--line);border-radius:18px;padding:24px;box-shadow:0 16px 55px #0005}.drop{display:flex;min-height:190px;border:2px dashed #526b91;border-radius:14px;align-items:center;justify-content:center;text-align:center;padding:24px;cursor:pointer;transition:.16s;background:#0e1728}.drop:hover,.drop.over{border-color:var(--blue);background:#14223a}.drop strong{font-size:19px}.drop p{margin:6px 0;color:var(--muted)}input[type=file]{display:none}
.controls{display:flex;align-items:center;gap:14px;margin-top:16px;flex-wrap:wrap}.name{color:var(--muted);overflow-wrap:anywhere;flex:1}.btn{border:0;border-radius:10px;background:var(--blue);color:#071326;font-weight:750;padding:12px 20px;cursor:pointer}.btn:disabled{opacity:.45;cursor:not-allowed}.status{color:var(--muted);min-height:24px;margin:14px 0 0}.error{color:#ff9c9c}.results{display:none;margin-top:24px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:18px}.visual{background:#0b1220;border:1px solid var(--line);border-radius:13px;padding:12px}.visual h2,.summary h2{font-size:17px;margin:0 0 10px}.visual img{width:100%;max-height:540px;object-fit:contain;border-radius:8px;display:block}.summary{margin-top:18px}.table-wrap{overflow:auto}table{width:100%;border-collapse:collapse;margin-top:10px}th,td{text-align:left;border-bottom:1px solid var(--line);padding:11px 9px;white-space:nowrap}th{color:var(--muted);font-size:13px}.none{color:var(--muted);padding:14px 0}.download{display:inline-block;margin-top:12px;color:#a9c9ff}.tag{display:inline-block;padding:3px 9px;border-radius:99px;background:#17352f;color:var(--green);font-size:13px}
@media(max-width:600px){main{padding:28px 14px}.card{padding:16px}.controls{align-items:stretch}.btn{width:100%}}
</style></head><body><main>
<h1>Aircraft detection &amp; classification</h1><p class="lead">Drop an image below. The local model detects aircraft, classifies each crop, and returns an annotated image.</p>
<section class="card"><label class="drop" id="drop"><span><strong>Drop a photo here</strong><p>or click to choose an image · JPG, PNG, WEBP · up to 18 MB</p></span><input id="file" type="file" accept="image/jpeg,image/png,image/webp,image/bmp"></label>
<div class="controls"><span class="name" id="filename">No image selected</span><button class="btn" id="submit" disabled>Run detection</button></div><p class="status" id="status" role="status"></p></section>
<section class="results" id="results"><div class="grid"><div class="visual"><h2>Original photo</h2><img id="original" alt="Uploaded photo"></div><div class="visual"><h2>Detection result</h2><img id="annotated" alt="Photo annotated with detections"><a class="download" id="download" download="aircraft_detection.jpg">Download annotated image</a></div></div>
<div class="summary"><h2>Predictions <span class="tag" id="count"></span></h2><div id="prediction-content"></div></div></section>
</main><script>
const fileInput=document.getElementById('file'),drop=document.getElementById('drop'),submit=document.getElementById('submit'),status=document.getElementById('status');let selected=null;
function choose(f){if(!f)return;if(!f.type.startsWith('image/')){status.textContent='Please select an image file.';status.className='status error';return}if(f.size>18*1024*1024){status.textContent='The image is larger than 18 MB.';status.className='status error';return}selected=f;document.getElementById('filename').textContent=f.name;document.getElementById('original').src=URL.createObjectURL(f);submit.disabled=false;status.textContent='Ready. Click “Run detection”.';status.className='status'}
fileInput.addEventListener('change',()=>choose(fileInput.files[0]));for(const ev of ['dragenter','dragover'])drop.addEventListener(ev,e=>{e.preventDefault();drop.classList.add('over')});for(const ev of ['dragleave','drop'])drop.addEventListener(ev,e=>{e.preventDefault();drop.classList.remove('over')});drop.addEventListener('drop',e=>choose(e.dataTransfer.files[0]));
submit.addEventListener('click',async()=>{if(!selected)return;submit.disabled=true;status.textContent='Running the detector and classifier… this can take a little while the first time.';status.className='status';document.getElementById('results').style.display='none';try{const data=await new Promise((resolve,reject)=>{const r=new FileReader();r.onload=()=>resolve(r.result.split(',')[1]);r.onerror=reject;r.readAsDataURL(selected)});const response=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:selected.name,data})});const result=await response.json();if(!response.ok)throw new Error(result.error||'Inference failed.');document.getElementById('annotated').src='data:image/jpeg;base64,'+result.image;document.getElementById('download').href='data:image/jpeg;base64,'+result.image;document.getElementById('count').textContent=result.predictions.length+' aircraft';const box=document.getElementById('prediction-content');if(!result.predictions.length){box.innerHTML='<p class="none">No aircraft detected at the current confidence threshold.</p>'}else{const rows=result.predictions.map((p,i)=>`<tr><td>${i+1}</td><td>${escapeHtml(p.class)}</td><td>${(p.classification_confidence*100).toFixed(1)}%</td><td>${(p.detection_confidence*100).toFixed(1)}%</td><td>${p.bbox_xyxy.map(Math.round).join(', ')}</td></tr>`).join('');box.innerHTML=`<div class="table-wrap"><table><thead><tr><th>#</th><th>Class</th><th>Classification</th><th>Detection</th><th>Box (x1, y1, x2, y2)</th></tr></thead><tbody>${rows}</tbody></table></div>`}document.getElementById('results').style.display='block';status.textContent='Finished. Annotated output saved in results/web_predictions/.'}catch(e){status.textContent=e.message;status.className='status error'}finally{submit.disabled=false}});
function escapeHtml(value){return String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if urlparse(self.path).path != "/":
            self._send(404, b"Not found", "text/plain; charset=utf-8")
            return
        self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")

    def do_POST(self) -> None:  # noqa: N802
        if urlparse(self.path).path != "/api/predict":
            self._send(404, b'{"error":"Not found"}', "application/json")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_IMAGE_BYTES * 2:
                raise ValueError("Invalid request size. Images must be 18 MB or smaller.")
            request = json.loads(self.rfile.read(length))
            encoded = request.get("data", "")
            image_bytes = base64.b64decode(encoded, validate=True)
            if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
                raise ValueError("Image is empty or larger than 18 MB.")

            original_name = Path(str(request.get("name", "photo.jpg"))).name
            suffix = Path(original_name).suffix.lower()
            if suffix not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                suffix = ".jpg"
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            output_path = OUTPUT_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}.jpg"
            with TemporaryDirectory(prefix="aircraft_upload_") as temp_dir:
                image_path = Path(temp_dir) / f"upload{suffix}"
                image_path.write_bytes(image_bytes)
                predictions, annotated = run(image_path, output_path)

            # Encode the saved JPEG so the browser displays exactly the persisted output.
            image_data = base64.b64encode(output_path.read_bytes()).decode("ascii")
            result = {"predictions": predictions, "image": image_data,
                      "output": str(output_path.relative_to(ROOT))}
            self._send(200, json.dumps(result).encode("utf-8"), "application/json; charset=utf-8")
        except (ValueError, binascii.Error, json.JSONDecodeError) as exc:
            self._send(400, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json; charset=utf-8")
        except Exception as exc:
            self._send(500, json.dumps({"error": f"Inference failed: {exc}"}).encode("utf-8"), "application/json; charset=utf-8")

    def log_message(self, fmt: str, *args) -> None:
        print(f"[{self.log_date_time_string()}] {fmt % args}")


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Aircraft interface is ready: http://{HOST}:{PORT}")
    print("Keep this window open while using the interface. Press Ctrl+C to stop.")
    webbrowser.open(f"http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nInterface stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
