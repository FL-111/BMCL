from __future__ import annotations
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse,json,platform,random,subprocess,sys,time
from pathlib import Path
from typing import Any
import numpy as np
import torch,torchvision
from torch.utils.data import DataLoader
from ..data.datasets import load_dataset
from ..models.model import build_model
REPRODUCIBILITY_POLICY="strict_same_environment_deterministic"

from .revision import check_revision_provenance


def build_parser():
    p=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--stage2-run-dir",required=True);p.add_argument("--data-root",default="./data");p.add_argument("--batch-size",type=int,default=128);p.add_argument("--num-workers",type=int,default=0);p.add_argument("--gpu-id",type=int,default=0);p.add_argument("--device",choices=["auto","cuda","cpu"],default="auto");p.add_argument("--no-download",dest="download",action="store_false");p.set_defaults(download=True);p.add_argument("--overwrite",action="store_true");return p
def load_json(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def save_json(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding="utf-8")
def safe_load(p,d):
    try:return torch.load(p,map_location=d,weights_only=False)
    except TypeError:return torch.load(p,map_location=d)
def source_control_metadata():
    root=Path(__file__).resolve().parents[2]
    def rg(*a):
        try:return subprocess.run(["git",*a],cwd=root,check=False,capture_output=True,text=True,timeout=5)
        except (FileNotFoundError,OSError,subprocess.TimeoutExpired):return None
    h=rg("rev-parse","HEAD");b=rg("rev-parse","--abbrev-ref","HEAD");d=rg("diff","--quiet","HEAD","--");ok=h is not None and h.returncode==0
    return {"git_available":ok,"git_commit":h.stdout.strip() if ok else None,"git_branch":b.stdout.strip() if b is not None and b.returncode==0 else None,"git_dirty_tracked":d.returncode!=0 if ok and d is not None else None}
def resolve_device(n,g):
    if n=="cpu":return torch.device("cpu")
    if n=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA requested but unavailable.")
    if torch.cuda.is_available():
        if g>=torch.cuda.device_count():raise RuntimeError("Requested GPU index is not visible.")
        return torch.device(f"cuda:{g}")
    return torch.device("cpu")
def set_repro(seed,b):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        if b.get("cudnn_allow_tf32") is not None and hasattr(torch.backends.cudnn,"allow_tf32"):torch.backends.cudnn.allow_tf32=bool(b["cudnn_allow_tf32"])
    cb=getattr(torch.backends,"cuda",None);m=getattr(cb,"matmul",None)
    if m is not None and b.get("cuda_matmul_allow_tf32") is not None and hasattr(m,"allow_tf32"):m.allow_tf32=bool(b["cuda_matmul_allow_tf32"])
    torch.use_deterministic_algorithms(True,warn_only=False)
def seed_worker(_):
    s=torch.initial_seed()%(2**32);np.random.seed(s);random.seed(s)
def environment_metadata(device):
    cb=getattr(torch.backends,"cuda",None);m=getattr(cb,"matmul",None);c=torch.backends.cudnn.is_available()
    return {"python":sys.version,"platform":platform.platform(),"numpy":np.__version__,"torch":torch.__version__,"torchvision":torchvision.__version__,"device":str(device),"gpu_name":torch.cuda.get_device_name(device.index or 0) if device.type=="cuda" else None,"cuda_available":bool(torch.cuda.is_available()),"torch_cuda_version":torch.version.cuda,"cudnn_version":torch.backends.cudnn.version() if c else None,"CUBLAS_WORKSPACE_CONFIG":os.environ.get("CUBLAS_WORKSPACE_CONFIG"),"torch_deterministic_algorithms":bool(torch.are_deterministic_algorithms_enabled()),"cudnn_benchmark":bool(torch.backends.cudnn.benchmark) if c else None,"cudnn_deterministic":bool(torch.backends.cudnn.deterministic) if c else None,"cudnn_allow_tf32":bool(torch.backends.cudnn.allow_tf32) if c and hasattr(torch.backends.cudnn,"allow_tf32") else None,"cuda_matmul_allow_tf32":bool(m.allow_tf32) if m is not None and hasattr(m,"allow_tf32") else None}
@torch.inference_mode()
def accuracy(model,loader,device):
    model.eval();c=0;n=0
    for x,y in loader:
        x=x.to(device,non_blocking=(device.type=="cuda"));y=torch.as_tensor(y,dtype=torch.long,device=device);p=model(x).argmax(1);c+=int((p==y).sum().item());n+=int(y.numel())
    return c,n
def sample_std(v):return 0.0 if len(v)<=1 else float(np.std(np.asarray(v,dtype=np.float64),ddof=1))
def main():
    p=build_parser();a=p.parse_args();root=Path(a.stage2_run_dir);cfg=load_json(root/"experiment_config.json");sm=load_json(root/"experiment_summary.json");out=root/"test_summary.json"
    if out.exists() and not a.overwrite:raise FileExistsError(out)
    if cfg.get("official_test_used") is not False or cfg.get("reproducibility_policy")!=REPRODUCIBILITY_POLICY:raise RuntimeError("Stage-2 provenance/reproducibility mismatch.")
    seeds=[int(x) for x in cfg["trial_seeds"]];dirs=list(sm["trial_directories"])
    if len(seeds)!=int(cfg["trials"]) or len(dirs)!=len(seeds):raise ValueError("Stage-2 trial metadata mismatch.")
    device=resolve_device(a.device,a.gpu_id);backend=cfg.get("backend_reproducibility",{});set_repro(seeds[0],backend);dataset=str(cfg["dataset"]);test=load_dataset(dataset,root=a.data_root,split="test",view="eval",download=a.download,normalization=str(cfg["normalization"]),augmentation="none");accs=[];times=[];per=[]
    for i,(s,dname) in enumerate(zip(seeds,dirs),1):
        td=root/dname;cp=td/"best_stage2.pt";rp=td/"run_config.json";mp=td/"test_metrics.json"
        if mp.exists() and not a.overwrite:raise FileExistsError(mp)
        rc=load_json(rp)
        if int(rc["trial_index"])!=i or int(rc["trial_seed"])!=s:raise ValueError("Trial config mismatch.")
        set_repro(s,backend);ck=safe_load(cp,device)
        if int(ck.get("trial_index",-1))!=i or int(ck.get("trial_seed",-1))!=s or int(ck.get("best_epoch",-1))!=int(ck.get("epoch",-2)):raise RuntimeError("Best Stage-2 checkpoint provenance mismatch.")
        ckcfg=ck.get("run_config",{})
        check_revision_provenance(cfg,rc,ckcfg)
        for key in ("trial_index","trial_seed","q_source","Q_sha256","weak_seed","weak_train_sha256","weak_val_sha256"):
            if ckcfg.get(key)!=rc.get(key):raise RuntimeError(f"Checkpoint/run-config provenance mismatch: {key}.")
        if str(ck.get("model_name"))!=str(cfg.get("model")) or int(ck.get("num_classes",-1))!=int(cfg.get("num_classes",-2)):raise RuntimeError("Checkpoint model provenance mismatch.")
        model=build_model(str(ck["model_name"]),int(ck["num_classes"])).to(device);model.load_state_dict(ck["model_state_dict"],strict=True);loader=DataLoader(test,batch_size=a.batch_size,shuffle=False,drop_last=False,num_workers=a.num_workers,pin_memory=(device.type=="cuda"),worker_init_fn=seed_worker,generator=torch.Generator().manual_seed(s),persistent_workers=False);t=time.perf_counter();c,n=accuracy(model,loader,device);elapsed=time.perf_counter()-t;val=float(c/n);accs.append(val);times.append(elapsed);m={"trial_index":i,"trial_seed":s,"test_accuracy":val,"correct":c,"total":n,"test_seconds":elapsed,"checkpoint":str(cp),"checkpoint_epoch":int(ck["best_epoch"]),"checkpoint_best_val_set_nll":float(ck["best_val_set_nll"]),"official_test_loaded":True,"official_test_role":"final_classification_evaluation_only","Q_hat_loaded":False,"Q_true_loaded":False,"stage1_loaded":False,"weak_labels_loaded":False};m.update({"gamma":rc.get("gamma",0.0),"q_epsilon":rc.get("q_epsilon",0.0),"Q_used_array_sha256":rc.get("Q_used_array_sha256")});save_json(mp,m);per.append(m);print(f"[test][{i:02d}] seed={s} accuracy={val:.6f}");del model,loader
    mean=float(np.mean(accs));std=sample_std(accs);independent_weak=bool(cfg.get("weak_realization_varies_across_trials",False));reporting_protocol=("one official-test accuracy from each weak-validation-selected trial checkpoint; mean and sample std across independently paired weak-label/optimization trials" if independent_weak else "one official-test accuracy from each weak-validation-selected trial checkpoint; mean and sample std across optimization trials sharing one weak-label realization");summary={"dataset":dataset,"prepared_setting_for_bookkeeping":cfg.get("prepared_setting_for_bookkeeping"),"trials":len(accs),"trial_seeds":seeds,"weak_realization_seeds":cfg.get("weak_realization_seeds"),"weak_realization_varies_across_trials":independent_weak,"q_source":cfg.get("q_source","estimated"),"reporting_protocol":reporting_protocol,"test_accuracy_values":accs,"test_accuracy_mean":mean,"test_accuracy_std":std,"test_accuracy_mean_percent":100*mean,"test_accuracy_std_percent":100*std,"reported_form_percent":f"{100*mean:.2f} ± {100*std:.2f}","std_convention":"sample standard deviation (ddof=1) when trials>1; 0.0 when trials=1","test_seconds_values":times,"test_seconds_mean":float(np.mean(times)),"test_seconds_std":sample_std(times),"checkpoint_selection":cfg["checkpoint_selection"],"test_used_for_checkpoint_selection":False,"test_used_for_hyperparameter_selection":False,"official_test_loaded":True,"official_test_role":"final_classification_evaluation_only","source_control":source_control_metadata(),"environment":environment_metadata(device),"per_trial":per};summary.update({"gamma":cfg.get("gamma",0.0),"q_epsilon":cfg.get("q_epsilon",0.0)});save_json(out,summary);print(f"test_accuracy={100*mean:.2f} ± {100*std:.2f}%")
if __name__=="__main__":main()
