"""
FastAPI backend for the LLM PTQ Pipeline Frontend.

Exposes REST endpoints for:
  - System / hardware / backend dependency status
  - Results, Markdown reports, CSV/JSON downloads, and Matplotlib plots
  - YAML config CRUD (llm_ptq/configs/)
  - Background job execution (pipeline, sweep, CPU demo, offline demo, plots, pytest)
  - Calibration data preview & custom text tokenization
  - Saved checkpoint inspection & deletion
  - Side-by-side baseline vs quantized model text-generation playground

Run:
    python -m llm_ptq.web.server
    # or:
    python launch_ui.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = PROJECT_ROOT / "reports"
CONFIGS_DIR = PROJECT_ROOT / "llm_ptq" / "configs"
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="LLM PTQ Pipeline Studio", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Background Job Manager
# ---------------------------------------------------------------------------

@dataclass
class JobInfo:
    id: str
    kind: str
    command: List[str]
    status: str = "running"  # running | completed | failed | cancelled
    started_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    return_code: Optional[int] = None
    logs: List[str] = field(default_factory=list)
    process: Optional[subprocess.Popen] = None
    cleanup_paths: List[Path] = field(default_factory=list)


_JOBS: Dict[str, JobInfo] = {}
_JOBS_LOCK = threading.Lock()


def _stream_job(job: JobInfo) -> None:
    try:
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["MPLCONFIGDIR"] = str(PROJECT_ROOT / ".mplconfig")
        proc = subprocess.Popen(
            job.command,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        job.process = proc
        assert proc.stdout is not None
        for line in proc.stdout:
            with _JOBS_LOCK:
                job.logs.append(line.rstrip("\r\n"))
                if len(job.logs) > 2000:
                    job.logs = job.logs[-2000:]
        rc = proc.wait()
        with _JOBS_LOCK:
            job.return_code = rc
            job.finished_at = time.time()
            if job.status != "cancelled":
                job.status = "completed" if rc == 0 else "failed"
    except Exception as exc:
        with _JOBS_LOCK:
            job.logs.append(f"[ERROR] {exc}")
            job.status = "failed"
            job.finished_at = time.time()
    finally:
        for p in job.cleanup_paths:
            p.unlink(missing_ok=True)


def _launch_job(kind: str, command: List[str], cleanup_paths: Optional[List[Path]] = None) -> JobInfo:
    job_id = str(uuid.uuid4())[:8]
    job = JobInfo(id=job_id, kind=kind, command=command, cleanup_paths=cleanup_paths or [])
    with _JOBS_LOCK:
        _JOBS[job_id] = job
    t = threading.Thread(target=_stream_job, args=(job,), daemon=True)
    t.start()
    return job


# ---------------------------------------------------------------------------
# Request Models
# ---------------------------------------------------------------------------

class ConfigSaveRequest(BaseModel):
    name: str
    content: str


class RunPipelineRequest(BaseModel):
    mode: str = "cpu_demo"  # cpu_demo | offline_demo | full_pipeline
    config_name: Optional[str] = None
    yaml_content: Optional[str] = None
    model_id: str = "gpt2"
    max_tokens: int = 1024
    speed_tokens: int = 25
    speed_runs: int = 2
    local_only: bool = True
    output_dir: str = "results"


class RunSweepRequest(BaseModel):
    config_name: Optional[str] = None
    yaml_content: Optional[str] = None


class CalibPreviewRequest(BaseModel):
    text: str
    n_samples: int = 8
    seq_len: int = 64
    strategy: str = "length_diverse"  # random | length_diverse
    seed: int = 42
    model_id: str = "gpt2"


class PlaygroundRequest(BaseModel):
    prompt: str
    checkpoint_name: str
    baseline_model: str = "gpt2"
    max_new_tokens: int = 40
    temperature: float = 0.0
    do_sample: bool = False


# ---------------------------------------------------------------------------
# System & Environment API
# ---------------------------------------------------------------------------

def _has_pkg(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


@app.get("/api/system")
def get_system_info():
    import torch
    import transformers

    cuda_avail = torch.cuda.is_available()
    gpus = []
    if cuda_avail:
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            gpus.append({
                "index": i,
                "name": props.name,
                "vram_gb": round(props.total_memory / 1e9, 2),
            })

    backends = {
        "rtn": True,
        "bitsandbytes": _has_pkg("bitsandbytes"),
        "gptq": _has_pkg("optimum") or _has_pkg("auto_gptq"),
        "awq": _has_pkg("awq"),
        "lm_eval": _has_pkg("lm_eval"),
        "matplotlib": _has_pkg("matplotlib"),
        "pandas": _has_pkg("pandas"),
    }

    # Cached HF models
    hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
    cached_models = []
    if hf_cache.exists():
        for d in hf_cache.iterdir():
            if d.is_dir() and d.name.startswith("models--"):
                cached_models.append(d.name.replace("models--", "").replace("--", "/"))

    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": cuda_avail,
        "gpus": gpus,
        "backends": backends,
        "cached_models": sorted(cached_models),
        "project_root": str(PROJECT_ROOT),
    }


# ---------------------------------------------------------------------------
# Results, Reports & Plots API
# ---------------------------------------------------------------------------

@app.get("/api/results")
def get_results(source: str = "results.json"):
    """Load results JSON from results/ (e.g., results.json or sweep_results.json)."""
    target = (RESULTS_DIR / Path(source).name)
    if not target.exists():
        return {"runs": [], "available_files": _list_result_files(), "report_md": ""}

    with open(target, encoding="utf-8") as f:
        runs = json.load(f)

    report_name = "sweep_accuracy_drop_report.md" if "sweep" in target.name else "accuracy_drop_report.md"
    report_path = RESULTS_DIR / report_name
    report_md = report_path.read_text(encoding="utf-8") if report_path.exists() else ""

    return {
        "runs": runs,
        "source": target.name,
        "available_files": _list_result_files(),
        "report_md": report_md,
    }


def _list_result_files() -> List[str]:
    if not RESULTS_DIR.exists():
        return []
    return sorted(p.name for p in RESULTS_DIR.glob("*.json"))


@app.get("/api/download/{filename}")
def download_result_file(filename: str):
    safe_name = Path(filename).name
    target = RESULTS_DIR / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {safe_name}")
    return FileResponse(target, filename=safe_name)


@app.get("/api/plots")
def list_plots():
    if not REPORTS_DIR.exists():
        return {"plots": []}
    plots = [
        {"name": p.name, "url": f"/api/plots/{p.name}", "size_kb": round(p.stat().st_size / 1024, 1)}
        for p in sorted(REPORTS_DIR.glob("*.png"))
    ]
    return {"plots": plots}


@app.get("/api/plots/{plot_name}")
def get_plot(plot_name: str):
    safe_name = Path(plot_name).name
    target = REPORTS_DIR / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Plot not found")
    return FileResponse(target, media_type="image/png")


@app.post("/api/plots/generate")
def generate_plots(csv_file: str = "results.csv"):
    safe_csv = RESULTS_DIR / Path(csv_file).name
    if not safe_csv.exists():
        raise HTTPException(status_code=404, detail=f"CSV not found: {safe_csv.name}")
    job = _launch_job(
        "plot_results",
        [sys.executable, "llm_ptq/scripts/plot_results.py", "--results", str(safe_csv), "--output", str(REPORTS_DIR)],
    )
    return {"job_id": job.id, "status": job.status}


# ---------------------------------------------------------------------------
# YAML Configs API
# ---------------------------------------------------------------------------

@app.get("/api/configs")
def list_configs():
    if not CONFIGS_DIR.exists():
        return {"configs": []}
    items = []
    for p in sorted(CONFIGS_DIR.glob("*.yaml")):
        items.append({
            "name": p.name,
            "is_sweep": p.name.startswith("sweep_"),
            "content": p.read_text(encoding="utf-8"),
        })
    return {"configs": items}


@app.post("/api/configs")
def save_config(req: ConfigSaveRequest):
    safe_name = Path(req.name).name
    if not safe_name.endswith(".yaml"):
        safe_name += ".yaml"
    try:
        yaml.safe_load(req.content)
    except yaml.YAMLError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid YAML: {exc}")
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    (CONFIGS_DIR / safe_name).write_text(req.content, encoding="utf-8")
    return {"saved": safe_name}


# ---------------------------------------------------------------------------
# Execution & Jobs API
# ---------------------------------------------------------------------------

@app.post("/api/run/pipeline")
def run_pipeline_endpoint(req: RunPipelineRequest):
    if req.mode == "offline_demo":
        cmd = [
            sys.executable, "run_demo_offline.py",
            "--output-dir", req.output_dir,
        ]
        job = _launch_job("offline_demo", cmd)
        return {"job_id": job.id}

    if req.mode == "cpu_demo":
        cmd = [
            sys.executable, "run_demo.py",
            "--model", req.model_id,
            "--max-tokens", str(req.max_tokens),
            "--speed-tokens", str(req.speed_tokens),
            "--speed-runs", str(req.speed_runs),
            "--output-dir", req.output_dir,
        ]
        if req.local_only:
            cmd.append("--local")
        job = _launch_job("cpu_demo", cmd)
        return {"job_id": job.id}

    if req.mode == "full_pipeline":
        cleanup: List[Path] = []
        if req.yaml_content:
            yaml.safe_load(req.yaml_content)
            tmp_cfg = RESULTS_DIR / f"_ui_run_{uuid.uuid4().hex[:6]}.yaml"
            tmp_cfg.parent.mkdir(parents=True, exist_ok=True)
            tmp_cfg.write_text(req.yaml_content, encoding="utf-8")
            cfg_path = str(tmp_cfg)
            cleanup.append(tmp_cfg)
        elif req.config_name:
            cfg_path = str(CONFIGS_DIR / Path(req.config_name).name)
        else:
            raise HTTPException(status_code=400, detail="Provide config_name or yaml_content")

        cmd = [sys.executable, "-m", "llm_ptq.pipeline", "--config", cfg_path]
        job = _launch_job("full_pipeline", cmd, cleanup_paths=cleanup)
        return {"job_id": job.id}

    raise HTTPException(status_code=400, detail=f"Unknown mode: {req.mode}")


@app.post("/api/run/sweep")
def run_sweep_endpoint(req: RunSweepRequest):
    cleanup: List[Path] = []
    if req.yaml_content:
        yaml.safe_load(req.yaml_content)
        tmp_cfg = RESULTS_DIR / f"_ui_sweep_{uuid.uuid4().hex[:6]}.yaml"
        tmp_cfg.parent.mkdir(parents=True, exist_ok=True)
        tmp_cfg.write_text(req.yaml_content, encoding="utf-8")
        cfg_path = str(tmp_cfg)
        cleanup.append(tmp_cfg)
    elif req.config_name:
        cfg_path = str(CONFIGS_DIR / Path(req.config_name).name)
    else:
        raise HTTPException(status_code=400, detail="Provide config_name or yaml_content")

    cmd = [sys.executable, "-m", "llm_ptq.sweep", "--config", cfg_path]
    job = _launch_job("sweep", cmd, cleanup_paths=cleanup)
    return {"job_id": job.id}


@app.post("/api/tests/run")
def run_tests_endpoint():
    cmd = [sys.executable, "-m", "pytest", "-p", "no:xonsh", "llm_ptq/tests/", "-v", "--tb=short"]
    job = _launch_job("pytest", cmd)
    return {"job_id": job.id}


@app.get("/api/jobs")
def list_jobs():
    with _JOBS_LOCK:
        items = [
            {
                "id": j.id,
                "kind": j.kind,
                "status": j.status,
                "started_at": j.started_at,
                "finished_at": j.finished_at,
                "return_code": j.return_code,
                "command": " ".join(j.command),
                "log_lines": len(j.logs),
            }
            for j in sorted(_JOBS.values(), key=lambda x: x.started_at, reverse=True)
        ]
    return {"jobs": items}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, offset: int = 0):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return {
            "id": job.id,
            "kind": job.kind,
            "status": job.status,
            "started_at": job.started_at,
            "finished_at": job.finished_at,
            "return_code": job.return_code,
            "logs": job.logs[offset:],
            "total_lines": len(job.logs),
        }


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if job.process and job.status == "running":
            job.status = "cancelled"
            job.process.terminate()
            job.logs.append("[CANCELLED by user]")
            job.finished_at = time.time()
    return {"status": "cancelled"}


# ---------------------------------------------------------------------------
# Calibration Studio API
# ---------------------------------------------------------------------------

@app.post("/api/calibration/preview")
def preview_calibration(req: CalibPreviewRequest):
    from transformers import AutoTokenizer
    from llm_ptq.calib.dataset import CalibConfig, CalibrationDataset, _tokenize_and_chunk
    from llm_ptq.calib.selector import CalibrationSelector, SelectionStrategy

    try:
        tok = AutoTokenizer.from_pretrained(req.model_id, local_files_only=True)
    except Exception:
        tok = AutoTokenizer.from_pretrained(req.model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    raw_texts = [t.strip() for t in req.text.split("\n\n") if t.strip()]
    if not raw_texts:
        raw_texts = [req.text.strip()]

    calib_cfg = CalibConfig(
        source="custom",
        n_samples=max(req.n_samples * 2, 16),
        seq_len=req.seq_len,
        seed=req.seed,
    )
    chunks = _tokenize_and_chunk(tok, raw_texts, calib_cfg)
    pool = CalibrationDataset(chunks)
    strategy = SelectionStrategy(req.strategy)
    selector = CalibrationSelector(strategy=strategy, seed=req.seed)
    selected = selector.select(pool, n=min(req.n_samples, len(pool)))

    previews = []
    for idx, tensor in enumerate(selected.samples[:10]):
        decoded = tok.decode(tensor, skip_special_tokens=True)
        previews.append({
            "index": idx,
            "n_tokens": int(tensor.numel()),
            "text_preview": decoded[:220] + ("…" if len(decoded) > 220 else ""),
        })

    return {
        "pool_size": len(pool),
        "selected_count": len(selected),
        "seq_len": req.seq_len,
        "strategy": req.strategy,
        "previews": previews,
    }


# ---------------------------------------------------------------------------
# Checkpoints & Side-by-Side Playground API
# ---------------------------------------------------------------------------

@app.get("/api/checkpoints")
def list_checkpoints():
    ckpt_root = RESULTS_DIR / "checkpoints"
    if not ckpt_root.exists():
        return {"checkpoints": []}
    items = []
    for d in sorted(ckpt_root.iterdir()):
        if d.is_dir():
            files = list(d.rglob("*"))
            total_bytes = sum(f.stat().st_size for f in files if f.is_file())
            items.append({
                "name": d.name,
                "path": str(d),
                "size_mb": round(total_bytes / (1024 ** 2), 2),
                "files": [f.name for f in files if f.is_file()],
            })
    return {"checkpoints": items}


@app.delete("/api/checkpoints/{name}")
def delete_checkpoint(name: str):
    target = RESULTS_DIR / "checkpoints" / Path(name).name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Checkpoint not found")
    shutil.rmtree(target)
    return {"deleted": name}


_PLAYGROUND_CACHE: Dict[str, Any] = {}


def _get_playground_model(key: str, model_path: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if key in _PLAYGROUND_CACHE:
        return _PLAYGROUND_CACHE[key]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype, local_files_only=True).to(device)
    model.eval()
    # Keep cache bounded to 3 models so VRAM/RAM stays low
    if len(_PLAYGROUND_CACHE) >= 3:
        oldest = next(iter(_PLAYGROUND_CACHE))
        del _PLAYGROUND_CACHE[oldest]
    _PLAYGROUND_CACHE[key] = (model, tok)
    return model, tok


def _run_gen(model, tok, prompt: str, max_new_tokens: int, do_sample: bool, temperature: float) -> dict:
    import torch

    device = next(model.parameters()).device
    inputs = tok(prompt, return_tensors="pt").to(device)
    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tok.eos_token_id,
    }
    if do_sample and temperature > 0:
        gen_kwargs["temperature"] = temperature

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    new_tokens = int(out.shape[1] - inputs["input_ids"].shape[1])
    text = tok.decode(out[0], skip_special_tokens=True)
    return {
        "output_text": text,
        "new_tokens": new_tokens,
        "latency_ms": round(elapsed * 1000, 1),
        "tokens_per_second": round(new_tokens / elapsed, 2) if elapsed > 0 else 0.0,
    }


@app.post("/api/playground/generate")
def playground_generate(req: PlaygroundRequest):
    ckpt_dir = RESULTS_DIR / "checkpoints" / Path(req.checkpoint_name).name
    if not ckpt_dir.exists():
        raise HTTPException(status_code=404, detail=f"Checkpoint not found: {req.checkpoint_name}")

    try:
        base_model, base_tok = _get_playground_model(f"base:{req.baseline_model}", req.baseline_model)
        quant_model, quant_tok = _get_playground_model(f"ckpt:{ckpt_dir.name}", str(ckpt_dir))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load models: {exc}")

    base_res = _run_gen(base_model, base_tok, req.prompt, req.max_new_tokens, req.do_sample, req.temperature)
    quant_res = _run_gen(quant_model, quant_tok, req.prompt, req.max_new_tokens, req.do_sample, req.temperature)

    return {
        "baseline": {"model": req.baseline_model, **base_res},
        "quantized": {"model": req.checkpoint_name, **quant_res},
    }


# ---------------------------------------------------------------------------
# Static Frontend Serving
# ---------------------------------------------------------------------------

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return PlainTextResponse("Frontend static/index.html not found.", status_code=404)
    return FileResponse(index_file)


def main():
    import uvicorn

    port = int(os.environ.get("PTQ_PORT", "8000"))
    uvicorn.run("llm_ptq.web.server:app", host="127.0.0.1", port=port, reload=False)


if __name__ == "__main__":
    main()
