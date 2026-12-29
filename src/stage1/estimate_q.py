from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse, csv, hashlib, json, platform, random, shutil, subprocess, sys
from pathlib import Path
from typing import Any
import numpy as np
import torch, torchvision
from torch.utils.data import DataLoader, Subset
from ..data.datasets import get_targets, load_dataset
from ..models.model import build_model
from .loss import stage1_probabilities

REPRODUCIBILITY_POLICY = "strict_same_environment_deterministic"


def build_parser():
    p=argparse.ArgumentParser(description="Estimate one Q_hat for every frozen Stage-1 trial.",formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--stage1-run-dir",required=True)
    p.add_argument("--prepared-dir",default=None)
    p.add_argument("--data-root",default="./data")
    p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--num-workers",type=int,default=0)
    p.add_argument("--gpu-id",type=int,default=0)
    p.add_argument("--device",choices=["auto","cuda","cpu"],default="auto")
    p.add_argument("--no-download",dest="download",action="store_false")
    p.set_defaults(download=True)
    p.add_argument(
        "--anchors-per-class-use",
        type=int,
        default=None,
        help=(
            "Use only this many anchors per class from the frozen anchor pool. "
            "Omit to use the full prepared anchor pool. Values 1,2,5,10 with "
            "the same subset seed form nested anchor-budget sensitivity subsets."
        ),
    )
    p.add_argument(
        "--anchor-subset-seed",
        type=int,
        default=0,
        help="Fixed seed defining the nested ordering inside each frozen class-specific anchor pool.",
    )
    p.add_argument("--skip-synthetic-diagnostics",action="store_true")
    p.add_argument("--overwrite",action="store_true")
    return p

def load_json(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def save_json(path,payload):Path(path).write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding="utf-8")
def seed_worker(worker_id):
    del worker_id;s=torch.initial_seed()%(2**32);np.random.seed(s);random.seed(s)
def resolve_device(name,gpu_id):
    if name=="cpu":return torch.device("cpu")
    if name=="cuda":
        if not torch.cuda.is_available():raise RuntimeError("CUDA requested but unavailable.")
        if gpu_id>=torch.cuda.device_count():raise RuntimeError("Requested GPU index is not visible.")
        return torch.device(f"cuda:{gpu_id}")
    if torch.cuda.is_available():
        if gpu_id>=torch.cuda.device_count():raise RuntimeError("Requested GPU index is not visible.")
        return torch.device(f"cuda:{gpu_id}")
    return torch.device("cpu")
def source_control_metadata():
    root=Path(__file__).resolve().parents[2]
    def rg(*args):
        try:return subprocess.run(["git",*args],cwd=root,check=False,capture_output=True,text=True,timeout=5)
        except (FileNotFoundError,OSError,subprocess.TimeoutExpired):return None
    h=rg("rev-parse","HEAD");b=rg("rev-parse","--abbrev-ref","HEAD");d=rg("diff","--quiet","HEAD","--");ok=h is not None and h.returncode==0
    return {"git_available":ok,"git_commit":h.stdout.strip() if ok else None,"git_branch":b.stdout.strip() if b is not None and b.returncode==0 else None,"git_dirty_tracked":d.returncode!=0 if ok and d is not None else None}
def backend_metadata():
    c=torch.backends.cudnn.is_available();cb=getattr(torch.backends,"cuda",None);m=getattr(cb,"matmul",None)
    return {"policy":REPRODUCIBILITY_POLICY,"cudnn_benchmark":bool(torch.backends.cudnn.benchmark) if c else None,"cudnn_deterministic":bool(torch.backends.cudnn.deterministic) if c else None,"torch_deterministic_algorithms":bool(torch.are_deterministic_algorithms_enabled()),"cudnn_allow_tf32":bool(torch.backends.cudnn.allow_tf32) if c and hasattr(torch.backends.cudnn,"allow_tf32") else None,"cuda_matmul_allow_tf32":bool(m.allow_tf32) if m is not None and hasattr(m,"allow_tf32") else None}
def environment_metadata(device):
    return {"python":sys.version,"platform":platform.platform(),"numpy":np.__version__,"torch":torch.__version__,"torchvision":torchvision.__version__,"device":str(device),"gpu_name":torch.cuda.get_device_name(device.index or 0) if device.type=="cuda" else None,"cuda_available":bool(torch.cuda.is_available()),"torch_cuda_version":torch.version.cuda,"cudnn_version":torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,"CUBLAS_WORKSPACE_CONFIG":os.environ.get("CUBLAS_WORKSPACE_CONFIG"),"backend_reproducibility":backend_metadata()}
def set_inference_reproducibility(seed,backend):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        if backend.get("cudnn_allow_tf32") is not None and hasattr(torch.backends.cudnn,"allow_tf32"):torch.backends.cudnn.allow_tf32=bool(backend["cudnn_allow_tf32"])
    cb=getattr(torch.backends,"cuda",None);m=getattr(cb,"matmul",None)
    if m is not None and backend.get("cuda_matmul_allow_tf32") is not None and hasattr(m,"allow_tf32"):m.allow_tf32=bool(backend["cuda_matmul_allow_tf32"])
    torch.use_deterministic_algorithms(True,warn_only=False)
def safe_torch_load(path,device):
    try:return torch.load(path,map_location=device,weights_only=False)
    except TypeError:return torch.load(path,map_location=device)
def validate_stage1_config(cfg):
    if cfg.get("reproducibility_policy")!=REPRODUCIBILITY_POLICY:raise RuntimeError("Stage-1 experiment does not use the frozen reproducibility policy.")
    b=cfg.get("backend_reproducibility")
    if not isinstance(b,dict) or b.get("policy")!=REPRODUCIBILITY_POLICY or b.get("torch_deterministic_algorithms") is not True:raise RuntimeError("Stage-1 backend reproducibility metadata is incompatible.")
    if cfg.get("official_test_used") is not False or cfg.get("Q_true_used") is not False or cfg.get("anchors_used") is not False:raise RuntimeError("Stage-1 training provenance violates the frozen information boundary.")
    return b
def sha256_array(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()
def write_matrix_csv(path,m):
    with Path(path).open("w",newline="",encoding="utf-8") as f:csv.writer(f).writerows(m.tolist())
def sample_std(v):return 0.0 if len(v)<=1 else float(np.std(np.asarray(v,dtype=np.float64),ddof=1))
def select_anchor_subset(anchors,labels,k,use_per_class,seed):
    if use_per_class is None:
        selected=np.ascontiguousarray(anchors,dtype=np.int64)
    else:
        if use_per_class<=0:raise ValueError("--anchors-per-class-use must be > 0.")
        rng=np.random.default_rng(seed);parts=[]
        for cls in range(k):
            cls_idx=np.ascontiguousarray(anchors[labels==cls],dtype=np.int64)
            if cls_idx.size<use_per_class:raise ValueError(f"Class {cls} has only {cls_idx.size} anchors; requested {use_per_class}.")
            order=rng.permutation(cls_idx.size);parts.append(cls_idx[order[:use_per_class]])
        selected=np.sort(np.concatenate(parts).astype(np.int64,copy=False))
    return selected
def synthetic_q_diagnostics(q,qtrue):
    if qtrue.shape!=q.shape:raise ValueError("Q_true and Q_hat shapes differ.")
    e=q-qtrue;k=q.shape[0];off=~np.eye(k,dtype=bool)
    return {"frobenius_error":float(np.linalg.norm(e,ord="fro")),"rmse_all_entries":float(np.sqrt(np.mean(e**2))),"rmse_off_diagonal":float(np.sqrt(np.mean(e[off]**2))),"max_abs_error":float(np.max(np.abs(e))),"Q_true_row_sums":qtrue.sum(axis=1).tolist(),"Q_hat_row_sums":q.sum(axis=1).tolist(),"used_for_checkpoint_selection":False,"used_for_Q_hat_estimation":False}

@torch.inference_mode()
def estimate_q_from_anchors(model,loader,k,device):
    model.eval();sums=torch.zeros((k,k),dtype=torch.float64);counts=torch.zeros(k,dtype=torch.int64)
    for images,labels in loader:
        labels=torch.as_tensor(labels,dtype=torch.long).cpu();probs=stage1_probabilities(model(images.to(device,non_blocking=(device.type=="cuda")))).double().cpu()
        for cls in labels.unique(sorted=True).tolist():
            cls=int(cls);mask=labels==cls;sums[cls]+=probs[mask].sum(dim=0);counts[cls]+=int(mask.sum().item())
    if torch.any(counts==0):raise RuntimeError("Missing class-specific anchors.")
    q=(sums/counts[:,None]).numpy();q=np.clip(q,0.0,1.0);np.fill_diagonal(q,0.0);return np.ascontiguousarray(q),counts.numpy()
def prepare_q_dir(path,overwrite):
    path=Path(path)
    if path.exists() and any(path.iterdir()):
        if not overwrite:raise FileExistsError(f"Q-estimation directory is not empty: {path}.")
        shutil.rmtree(path)
    path.mkdir(parents=True,exist_ok=True)

def main():
    p=build_parser();a=p.parse_args()
    if a.batch_size<=0:p.error("--batch-size must be > 0.")
    if a.num_workers<0:p.error("--num-workers must be >= 0.")
    if a.anchors_per_class_use is not None and a.anchors_per_class_use<=0:p.error("--anchors-per-class-use must be > 0.")
    if a.anchor_subset_seed<0:p.error("--anchor-subset-seed must be >= 0.")
    root=Path(a.stage1_run_dir);cfg=load_json(root/"experiment_config.json");sm=load_json(root/"experiment_summary.json");validate_stage1_config(cfg)
    seeds=[int(x) for x in cfg["trial_seeds"]];dirs=list(sm["trial_directories"])
    if len(seeds)!=int(cfg["trials"]) or len(dirs)!=len(seeds):raise ValueError("Stage-1 trial metadata is inconsistent.")
    prepared=Path(a.prepared_dir) if a.prepared_dir is not None else Path(cfg["prepared_dir"]);meta=load_json(prepared/"metadata.json")
    if meta.get("official_test_loaded") is not False:raise RuntimeError("Prepared data violates test isolation.")
    if str(meta["dataset"])!=str(cfg["dataset"]) or int(meta["num_classes"])!=int(cfg["num_classes"]) or meta.get("setting")!=cfg.get("prepared_setting_for_bookkeeping"):raise ValueError("Prepared data does not match Stage-1 experiment.")
    if meta.get("files")!=cfg.get("prepared_file_hashes"):raise RuntimeError("Prepared metadata hashes differ from those frozen by Stage-1.")
    anchors=np.load(prepared/"anchor_indices.npy",allow_pickle=False).astype(np.int64,copy=False);anchor_hash=meta["files"]["anchor_indices.npy"]["sha256"]
    if sha256_array(anchors)!=anchor_hash:raise RuntimeError("anchor_indices.npy hash mismatch.")
    dataset=str(meta["dataset"]);k=int(meta["num_classes"]);device=resolve_device(a.device,a.gpu_id)
    if device.type=="cuda":torch.cuda.set_device(device)
    base=load_dataset(dataset,root=a.data_root,split="train",view="eval",download=a.download,normalization=str(cfg["normalization"]),augmentation="none");targets=get_targets(base);alabels=targets[anchors]
    full_per_class=int(meta.get("anchor_per_class", np.bincount(alabels,minlength=k)[0]))
    if not np.all(np.bincount(alabels,minlength=k)==full_per_class):raise ValueError("Anchor class counts do not match metadata.")
    if a.anchors_per_class_use is not None and a.anchors_per_class_use>full_per_class:raise ValueError(f"Requested {a.anchors_per_class_use} anchors/class but prepared pool has {full_per_class}.")
    selected_anchors=select_anchor_subset(anchors,alabels,k,a.anchors_per_class_use,a.anchor_subset_seed)
    selected_labels=targets[selected_anchors]
    realized_per_class=full_per_class if a.anchors_per_class_use is None else int(a.anchors_per_class_use)
    if not np.all(np.bincount(selected_labels,minlength=k)==realized_per_class):raise RuntimeError("Selected anchor subset is not class-balanced.")
    selected_anchor_hash=sha256_array(selected_anchors)
    variant_name="q_estimation" if a.anchors_per_class_use is None else f"q_estimation_anchor{realized_per_class}"
    summary_name="q_estimation_summary.json" if a.anchors_per_class_use is None else f"q_estimation_summary_anchor{realized_per_class}.json"
    ads=Subset(base,selected_anchors.tolist());source_control=source_control_metadata();records=[];metric_records=[];qhats=[]
    for pos,(seed,dname) in enumerate(zip(seeds,dirs),start=1):
        td=root/dname;tcfg=load_json(td/"run_config.json");backend=validate_stage1_config(tcfg);ckpt_path=td/"best_stage1.pt"
        if int(tcfg["trial_index"])!=pos or int(tcfg["trial_seed"])!=seed or tcfg.get("prepared_file_hashes")!=meta.get("files"):raise ValueError("Stage-1 trial provenance mismatch.")
        out=td/variant_name;prepare_q_dir(out,a.overwrite);set_inference_reproducibility(seed,backend);ck=safe_torch_load(ckpt_path,device)
        if int(ck["trial_seed"])!=seed or int(ck["num_classes"])!=k or str(ck["dataset"])!=dataset:raise ValueError("Stage-1 checkpoint provenance mismatch.")
        ckcfg=ck.get("run_config",{})
        for key in ("weak_seed","weak_train_sha256","weak_val_sha256"):
            if ckcfg.get(key)!=tcfg.get(key):raise RuntimeError(f"Stage-1 checkpoint/run-config weak-realization mismatch: {key}.")
        model=build_model(str(ck["model_name"]),num_classes=k).to(device);model.load_state_dict(ck["model_state_dict"],strict=True)
        loader=DataLoader(ads,batch_size=a.batch_size,shuffle=False,drop_last=False,num_workers=a.num_workers,pin_memory=(device.type=="cuda"),worker_init_fn=seed_worker,generator=torch.Generator().manual_seed(seed),persistent_workers=False)
        q,ac=estimate_q_from_anchors(model,loader,k,device);qpath=out/"Q_hat.npy";np.save(qpath,q);write_matrix_csv(out/"Q_hat.csv",q)
        selected_anchor_path=out/"selected_anchor_indices.npy";np.save(selected_anchor_path,np.ascontiguousarray(selected_anchors,dtype=np.int64))
        prov={"stage":"q_estimation","trial_index":pos,"trial_seed":seed,"dataset":dataset,"prepared_setting_for_bookkeeping":meta.get("setting"),"num_classes":k,"prepared_dir":str(prepared.resolve()),"prepared_file_hashes":meta.get("files"),"anchor_pool_indices_sha256":anchor_hash,"selected_anchor_indices_path":str(selected_anchor_path.resolve()),"selected_anchor_indices_sha256":selected_anchor_hash,"selected_anchor_count":int(selected_anchors.size),"anchor_pool_per_class":full_per_class,"anchors_per_class_used":realized_per_class,"anchor_subset_seed":None if a.anchors_per_class_use is None else int(a.anchor_subset_seed),"q_estimation_variant":variant_name,"weak_realization_index":tcfg.get("weak_realization_index"),"weak_seed":tcfg.get("weak_seed"),"weak_train_sha256":tcfg.get("weak_train_sha256"),"weak_val_sha256":tcfg.get("weak_val_sha256"),"stage1_trial_dir":str(td.resolve()),"stage1_checkpoint":str(ckpt_path.resolve()),"stage1_checkpoint_sha256":sha256_file(ckpt_path),"stage1_checkpoint_epoch":int(ck["best_epoch"]),"stage1_checkpoint_best_val_bce":float(ck["best_val_bce"]),"Q_hat_path":str(qpath.resolve()),"Q_hat_sha256":sha256_file(qpath),"Q_hat_row_sums":q.sum(axis=1).tolist(),"row_normalized":False,"reproducibility_policy":REPRODUCIBILITY_POLICY,"stage1_source_control":tcfg.get("source_control"),"q_estimation_source_control":source_control,"official_test_loaded":False,"Q_true_used_for_Q_hat_estimation":False,"Q_true_used_for_checkpoint_selection":False}
        save_json(out/"provenance.json",prov);metrics=dict(prov);metrics.update({"anchor_counts":ac.astype(int).tolist(),"training_performed":False,"num_workers":a.num_workers,"environment":environment_metadata(device)})
        records.append(prov);metric_records.append((out,metrics));qhats.append(q);del model,loader
        if device.type=="cuda":torch.cuda.empty_cache()
        print(f"[Q][trial {pos:02d}] seed={seed} | row_sums={np.array2string(q.sum(axis=1),precision=4)}")
    diagrows=[];synthetic=False;qtrue_path=prepared/"Q_true.npy"
    if not a.skip_synthetic_diagnostics and qtrue_path.is_file():
        qtrue=np.load(qtrue_path,allow_pickle=False).astype(np.float64,copy=False)
        expected_qtrue_hash=((meta.get("files") or {}).get("Q_true.npy") or {}).get("sha256")
        if expected_qtrue_hash is None or sha256_array(qtrue)!=expected_qtrue_hash:raise RuntimeError("Q_true diagnostic hash mismatch.")
        synthetic=True
        for (out,m),q in zip(metric_records,qhats):d=synthetic_q_diagnostics(q,qtrue);m["synthetic_diagnostics"]=d;diagrows.append(d);save_json(out/"metrics.json",m)
    else:
        for out,m in metric_records:save_json(out/"metrics.json",m)
    summary={"trials":len(seeds),"trial_seeds":seeds,"q_estimation_variant":variant_name,"anchor_pool_per_class":full_per_class,"anchors_per_class_used":realized_per_class,"anchor_subset_seed":None if a.anchors_per_class_use is None else int(a.anchor_subset_seed),"selected_anchor_indices_sha256":selected_anchor_hash,"Q_hat_paths":[r["Q_hat_path"] for r in records],"Q_hat_sha256":[r["Q_hat_sha256"] for r in records],"Q_hat_row_sums":[r["Q_hat_row_sums"] for r in records],"row_normalized":False,"official_test_loaded":False,"synthetic_diagnostics_available":synthetic,"Q_true_used_for_Q_hat_estimation":False,"Q_true_used_for_checkpoint_selection":False}
    for key in ["frobenius_error","rmse_all_entries","rmse_off_diagonal","max_abs_error"]:
        if diagrows:
            vals=[float(d[key]) for d in diagrows];summary[f"{key}_values"]=vals;summary[f"{key}_mean"]=float(np.mean(vals));summary[f"{key}_std"]=sample_std(vals)
    save_json(root/summary_name,summary);print(f"Repeated-trial Q estimation complete: {variant_name}.")

if __name__=="__main__":main()
