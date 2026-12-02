"""Servidor web de reportes Evidently con selección de proyecto y periodo."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, generate_latest

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "evidently"

app = FastAPI(title="Evidently AI Reports", version="1.0.0")

REPORT_VIEWS = Counter(
    "evidently_report_views_total", "Número total de reportes de drift servidos"
)

PAGE = """<!doctype html>
<html lang="es"><meta charset="utf-8">
<title>Report: Data drifts</title>
<style>
body{font-family:Arial,sans-serif;margin:0;background:#f5f6f8}
header{background:#1f2937;color:#fff;padding:1rem 1.5rem;display:flex;gap:1rem;align-items:center}
header h1{font-size:1.2rem;margin:0;margin-right:auto}
select{padding:.4rem;font-size:1rem}
main{padding:1rem;height:calc(100vh - 70px)}
iframe{width:100%;height:100%;border:1px solid #d1d5db;background:#fff}
</style>
<header><h1>Report: Data drifts</h1>
<label>Proyecto <select id="project" onchange="render()"></select></label>
<label>Periodo <select id="period" onchange="render()"></select></label>
</header>
<main><iframe id="frame" title="Evidently report"></iframe></main>
<script>
let data={reports:[]};
async function load(){const r=await fetch('/api/reports');data=await r.json();
 const p=document.getElementById('project');
 [...new Set(data.reports.map(x=>x.project))].forEach(v=>p.add(new Option(v,v))); render();}
function render(){const project=document.getElementById('project').value;
 const period=document.getElementById('period');
 period.innerHTML='';
 data.reports.filter(x=>x.project===project).forEach(x=>period.add(new Option(x.period,x.file)));
 document.getElementById('frame').src='/reports/'+period.value;}
load();
</script></html>"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return PAGE


@app.get("/api/reports")
def list_reports() -> dict:
    manifest = REPORTS / "manifest.json"
    if not manifest.exists():
        raise HTTPException(status_code=404, detail="Ejecuta monitoring/generate_evidently_reports.py")
    return json.loads(manifest.read_text(encoding="utf-8"))


@app.get("/reports/{name}")
def get_report(name: str) -> FileResponse:
    path = (REPORTS / name).resolve()
    if path.parent != REPORTS.resolve() or path.suffix != ".html" or not path.exists():
        raise HTTPException(status_code=404, detail="Reporte no encontrado")
    REPORT_VIEWS.inc()
    return FileResponse(path)


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
