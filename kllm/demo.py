"""Tiny standard-library HTTP chat demo. Run only on your own machine."""
import argparse, json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from .checkpoint import load_checkpoint
from .inference import generate

def serve(model_path, host="127.0.0.1", port=8000):
    model, tokenizer, _=load_checkpoint(model_path)
    page=(Path(__file__).parent.parent/"web"/"index.html").read_text(encoding="utf-8")
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body=page.encode()
            self.send_response(200); self.send_header("Content-Type","text/html; charset=utf-8")
            self.send_header("Content-Length",str(len(body))); self.end_headers(); self.wfile.write(body)
        def do_POST(self):
            if self.path!="/generate":
                self.send_error(404); return
            size=int(self.headers.get("Content-Length","0"))
            if size > 8192:
                self.send_error(413); return
            try:
                data=json.loads(self.rfile.read(size))
                answer=generate(model,tokenizer,str(data.get("prompt",""))[:2000],max_new_tokens=80)
                body=json.dumps({"answer":answer}).encode()
                self.send_response(200); self.send_header("Content-Type","application/json")
                self.send_header("Content-Length",str(len(body))); self.end_headers(); self.wfile.write(body)
            except (ValueError, TypeError, json.JSONDecodeError):
                self.send_error(400)
        def log_message(self,*args): pass
    print(f"Open http://{host}:{port}")
    HTTPServer((host,port),Handler).serve_forever()

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--model",required=True); p.add_argument("--host",default="127.0.0.1")
    p.add_argument("--port",type=int,default=8000); a=p.parse_args(); serve(a.model,a.host,a.port)
