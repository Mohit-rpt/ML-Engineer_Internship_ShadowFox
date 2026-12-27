"""FLAN-T5 research dashboard. Run: python app.py"""
from collections import OrderedDict
from pathlib import Path
from threading import RLock, Thread
from uuid import uuid4
import json
import os
import re
import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import uvicorn

ROOT = Path(__file__).resolve().parent
MODEL_ID = "google/flan-t5-small"
MAX_INPUT = 512
STRATEGIES = {
    "Greedy": {"do_sample": False, "num_beams": 1},
    "Beam Search": {"do_sample": False, "num_beams": 4, "early_stopping": True},
    "Nucleus Sampling": {"do_sample": True, "num_beams": 1, "temperature": .8, "top_p": .9, "top_k": 0},
}
CASES = json.loads((ROOT/"benchmark_cases.json").read_text(encoding="utf-8"))
app = FastAPI(title="FLAN-T5 Research Studio", version="1.0.0")

class GenerationRequest(BaseModel):
    prompt: str = Field(min_length=1,max_length=6000)
    strategy: str = "Greedy"
    max_new_tokens: int = Field(default=64,ge=8,le=128)
    seed: int = Field(default=42,ge=0,le=2**32-1)

class BenchmarkRequest(BaseModel):
    scope: str = "quick"
    max_new_tokens: int = Field(default=64,ge=8,le=128)
    seed: int = Field(default=42,ge=0,le=2**32-1)

class ModelManager:
    def __init__(self):
        self.lock=RLock()
        self.model=None
        self.tokenizer=None
        self.torch=None
        self.device=None
        self.metadata=None

    def status(self):
        return {"loaded":self.model is not None,"model_id":MODEL_ID,
                "metadata":self.metadata,"strategies":list(STRATEGIES)}

    def load(self):
        with self.lock:
            if self.model is not None:
                return self.metadata
            try:
                import torch
                import transformers
                from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
            except ImportError as exc:
                raise RuntimeError("Install the Task 3 requirements before loading FLAN-T5.") from exc
            mode=os.environ.get("DEVICE","cpu").lower()
            if mode not in {"cpu","cuda","auto"}:
                raise RuntimeError("DEVICE must be cpu, cuda or auto.")
            if mode=="cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA was requested but is unavailable. Use DEVICE=cpu.")
            device=torch.device("cuda" if mode=="cuda" or (mode=="auto" and torch.cuda.is_available()) else "cpu")
            if device.type=="cpu":
                torch.set_num_threads(min(4,torch.get_num_threads()))
            start=time.perf_counter()
            try:
                tokenizer=AutoTokenizer.from_pretrained(MODEL_ID,trust_remote_code=False)
                model=AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID,trust_remote_code=False).to(device)
                model.eval()
            except Exception as exc:
                raise RuntimeError(f"FLAN-T5 could not be loaded ({type(exc).__name__}). Check internet access, available disk space and installed dependencies.") from exc
            if device.type=="cuda":
                torch.cuda.synchronize()
            cfg=model.config
            params=sum(p.numel() for p in model.parameters())
            size=sum(p.numel()*p.element_size() for p in model.parameters())/1024**2
            self.metadata={"model_id":MODEL_ID,"architecture":type(model).__name__,"device":str(device),
                           "dtype":str(next(model.parameters()).dtype),"parameters":params,
                           "parameter_storage_mib":round(size,2),"vocabulary_size":cfg.vocab_size,
                           "hidden_size":cfg.d_model,"feed_forward_size":cfg.d_ff,
                           "encoder_layers":cfg.num_layers,"decoder_layers":cfg.num_decoder_layers or cfg.num_layers,
                           "attention_heads":cfg.num_heads,"encoder_decoder":bool(cfg.is_encoder_decoder),
                           "max_input_tokens":MAX_INPUT,"max_output_tokens":128,
                           "load_seconds":round(time.perf_counter()-start,3),
                           "torch_version":str(torch.__version__),"transformers_version":str(transformers.__version__)}
            self.torch,self.device,self.tokenizer,self.model=torch,device,tokenizer,model
            return self.metadata

    def generate(self,prompt,strategy,max_new_tokens,seed):
        if not prompt.strip():
            raise ValueError("Enter an instruction, not just whitespace.")
        if strategy not in STRATEGIES:
            raise ValueError("Choose a supported decoding strategy.")
        with self.lock:
            self.load()
            torch=self.torch
            torch.manual_seed(seed)
            if self.device.type=="cuda":
                torch.cuda.manual_seed_all(seed)
                torch.cuda.synchronize()
            start=time.perf_counter()
            inputs=self.tokenizer(prompt,return_tensors="pt",truncation=True,max_length=MAX_INPUT).to(self.device)
            with torch.inference_mode():
                out=self.model.generate(**inputs,max_new_tokens=max_new_tokens,**STRATEGIES[strategy])
            output=self.tokenizer.decode(out[0],skip_special_tokens=True).strip()
            if self.device.type=="cuda":
                torch.cuda.synchronize()
            seconds=time.perf_counter()-start
            special=set(self.tokenizer.all_special_ids)
            count=sum(int(t) not in special for t in out[0].detach().cpu().tolist())
            return {"strategy":strategy,"output":output,"latency_seconds":seconds,
                    "input_tokens":int(inputs["attention_mask"].sum().item()),"output_tokens":count,
                    "tokens_per_second":count/max(seconds,1e-9),"seed":seed}

engine=ModelManager()
jobs=OrderedDict()
jobs_lock=RLock()

def tokens(text):
    return re.findall(r"\w+",str(text).casefold(),flags=re.UNICODE)

def lcs(a,b):
    previous=[0]*(len(b)+1)
    for x in a:
        current=[0]
        for j,y in enumerate(b,1):
            current.append(previous[j-1]+1 if x==y else max(previous[j],current[-1]))
        previous=current
    return previous[-1]

def evaluate(task,output,refs):
    pred=tokens(output)
    if task in {"Question Answering","Sentiment","Arithmetic"}:
        return "Exact match",float(any(pred==tokens(ref) for ref in refs))
    scores=[]
    for ref in refs:
        reference=tokens(ref)
        scores.append(2*lcs(pred,reference)/(len(pred)+len(reference)) if pred and reference else 0.0)
    return "ROUGE-L F1",max(scores,default=0.0)

def summarize(rows):
    groups={}
    for r in rows:
        groups.setdefault((r["task"],r["strategy"],r["metric"]),[]).append(r)
    task_scores=[{"task":t,"strategy":s,"metric":m,"mean_score":sum(x["quality_score"] for x in items)/len(items),
                  "cases":len(items)} for (t,s,m),items in groups.items()]
    speed=[]
    for s in STRATEGIES:
        items=[r for r in rows if r["strategy"]==s]
        if items:
            speed.append({"strategy":s,"mean_latency_s":sum(r["latency_seconds"] for r in items)/len(items),
                          "mean_tokens_per_s":sum(r["tokens_per_second"] for r in items)/len(items)})
    return {"task_scores":task_scores,"speed":speed}

def run_benchmark(job_id,cases,max_new_tokens,seed):
    try:
        engine.load()
        # Warm up all strategies outside recorded measurements.
        for s in STRATEGIES:
            engine.generate("Answer in one word: What color is grass?",s,12,seed)
        rows=[]
        for i,case in enumerate(cases):
            strategies=list(STRATEGIES)
            strategies=strategies[i%len(strategies):]+strategies[:i%len(strategies)]
            for strategy in strategies:
                result=engine.generate(case["prompt"],strategy,max_new_tokens,(seed+i)%(2**32))
                metric,score=evaluate(case["task"],result["output"],case["references"])
                rows.append({"id":case["id"],"task":case["task"],"prompt":case["prompt"],
                             "references":case["references"],"metric":metric,"quality_score":score,**result})
                with jobs_lock:
                    jobs[job_id]["completed"]=len(rows)
        with jobs_lock:
            jobs[job_id].update({"status":"complete","rows":rows,**summarize(rows)})
    except Exception as exc:
        with jobs_lock:
            jobs[job_id].update({"status":"error","error":str(exc) if isinstance(exc,(ValueError,RuntimeError)) else "Benchmark failed. Check the server logs."})

@app.get("/")
def home():
    return FileResponse(ROOT/"index.html")

@app.get("/api/model")
def model_status():
    return engine.status()

@app.post("/api/model/load")
def model_load():
    try:
        engine.load()
        return engine.status()
    except RuntimeError as exc:
        raise HTTPException(503,str(exc)) from exc

@app.post("/api/generate")
def generate(req:GenerationRequest):
    try:
        return engine.generate(req.prompt,req.strategy,req.max_new_tokens,req.seed)
    except ValueError as exc:
        raise HTTPException(400,str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503,str(exc)) from exc

@app.post("/api/compare")
def compare(req:GenerationRequest):
    try:
        engine.load()
        return {"outputs":[engine.generate(req.prompt,s,req.max_new_tokens,req.seed) for s in STRATEGIES]}
    except ValueError as exc:
        raise HTTPException(400,str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503,str(exc)) from exc

@app.get("/api/benchmark/cases")
def benchmark_cases():
    return {"cases":CASES,"full_generations":len(CASES)*len(STRATEGIES),"quick_generations":len({c["task"] for c in CASES})*len(STRATEGIES)}

@app.post("/api/benchmark/start")
def benchmark_start(req:BenchmarkRequest):
    if req.scope not in {"quick","full"}:
        raise HTTPException(400,"Choose quick or full benchmark.")
    selected=CASES
    if req.scope=="quick":
        seen=set()
        selected=[]
        for c in CASES:
            if c["task"] not in seen:
                selected.append(c)
                seen.add(c["task"])
    with jobs_lock:
        if any(j["status"]=="running" for j in jobs.values()):
            raise HTTPException(409,"A benchmark is already running. Wait for it to finish.")
        job_id=uuid4().hex
        jobs[job_id]={"job_id":job_id,"status":"running","scope":req.scope,"completed":0,
                      "total":len(selected)*len(STRATEGIES),"rows":[]}
        while len(jobs)>4:
            jobs.popitem(last=False)
        snapshot=dict(jobs[job_id])
    Thread(target=run_benchmark,args=(job_id,selected,req.max_new_tokens,req.seed),daemon=True).start()
    return snapshot

@app.get("/api/benchmark/{job_id}")
def benchmark_status(job_id:str):
    with jobs_lock:
        if job_id not in jobs:
            raise HTTPException(404,"Benchmark session expired. Start a new run.")
        return dict(jobs[job_id])

if __name__=="__main__":
    uvicorn.run(app,host=os.environ.get("HOST","127.0.0.1"),port=int(os.environ.get("PORT","8002")))
