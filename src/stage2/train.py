from __future__ import annotations
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse,csv,hashlib,json,platform,random,shutil,subprocess,sys,time
from pathlib import Path
from typing import Any
import numpy as np
import torch,torchvision
from torch.utils.data import DataLoader
from ..data.datasets import WeakLabelDataset,get_dataset_spec,load_dataset,preprocessing_metadata
from ..models.model import available_models,build_model,count_trainable_parameters,get_model_spec
from .loss import SetLikelihoodLoss
from .revision import add_revision_args, revision_config, save_training_q
REPRODUCIBILITY_POLICY="strict_same_environment_deterministic"
TRIAL_PROTOCOL="paired_weak_realization_stage1_Q_and_stage2_seed"
NATIVE_BMCL_SETTINGS={"biased_2_without0","biased_2_with0"}
EXTERNAL_COMPATIBILITY_SETTINGS={"uniform_1","uniform_2","biased_1_without0","biased_1_with0"}
SUPPORTED_STAGE2_SETTINGS=NATIVE_BMCL_SETTINGS|EXTERNAL_COMPATIBILITY_SETTINGS

def build_parser():
    p=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--stage1-run-dir",required=True)
    add_revision_args(p)
    p.add_argument("--q-source",choices=["estimated"],default="estimated",help="Use the paired estimated Stage-1 matrix.")
    p.add_argument("--q-estimation-subdir",default="q_estimation",help="Per-trial Stage-1 Q-estimation subdirectory, e.g. q_estimation_anchor5 for anchor sensitivity.")
    p.add_argument("--prepared-dir",default=None)
    p.add_argument("--data-root",default="./data")
    p.add_argument("--output-dir",required=True)
    p.add_argument("--no-download",dest="download",action="store_false")
    p.set_defaults(download=True)
    p.add_argument("--model",default="mlp300x3",choices=available_models())
    p.add_argument("--trials",type=int,default=1)
    p.add_argument("--epochs",type=int,default=150)
    p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--val-batch-size",type=int,default=128)
    p.add_argument("--lr",type=float,default=1e-3)
    p.add_argument("--weight-decay",type=float,default=1e-4)
    p.add_argument("--beta1",type=float,default=0.9)
    p.add_argument("--beta2",type=float,default=0.999)
    p.add_argument("--adam-eps",type=float,default=1e-8)
    p.add_argument("--normalization",choices=["none","standard"],default="standard")
    p.add_argument("--augmentation",choices=["none","standard"],default="none")
    p.add_argument("--num-workers",type=int,default=0)
    p.add_argument("--gpu-id",type=int,default=0)
    p.add_argument("--device",choices=["auto","cuda","cpu"],default="auto")
    p.add_argument("--overwrite",action="store_true")
    return p

def load_json(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def save_json(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding="utf-8")
def sample_std(v):return 0.0 if len(v)<=1 else float(np.std(np.asarray(v,dtype=np.float64),ddof=1))
def set_reproducibility(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s)
    if torch.cuda.is_available():torch.cuda.manual_seed(s);torch.cuda.manual_seed_all(s)
    if torch.backends.cudnn.is_available():torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=False)
def seed_worker(_):
    s=torch.initial_seed()%(2**32);np.random.seed(s);random.seed(s)
def resolve_device(n,g):
    if n=="cpu":return torch.device("cpu")
    if n=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA requested but unavailable.")
    if torch.cuda.is_available():
        if g>=torch.cuda.device_count():raise RuntimeError("Requested GPU index is not visible.")
        return torch.device(f"cuda:{g}")
    return torch.device("cpu")
def source_control_metadata():
    root=Path(__file__).resolve().parents[2]
    def rg(*a):
        try:return subprocess.run(["git",*a],cwd=root,check=False,capture_output=True,text=True,timeout=5)
        except (FileNotFoundError,OSError,subprocess.TimeoutExpired):return None
    h=rg("rev-parse","HEAD");b=rg("rev-parse","--abbrev-ref","HEAD");d=rg("diff","--quiet","HEAD","--");ok=h is not None and h.returncode==0
    return {"git_available":ok,"git_commit":h.stdout.strip() if ok else None,"git_branch":b.stdout.strip() if b is not None and b.returncode==0 else None,"git_dirty_tracked":d.returncode!=0 if ok and d is not None else None}
def backend_metadata():
    c=torch.backends.cudnn.is_available();cb=getattr(torch.backends,"cuda",None);m=getattr(cb,"matmul",None)
    return {"policy":REPRODUCIBILITY_POLICY,"cudnn_benchmark":bool(torch.backends.cudnn.benchmark) if c else None,"cudnn_deterministic":bool(torch.backends.cudnn.deterministic) if c else None,"torch_deterministic_algorithms":bool(torch.are_deterministic_algorithms_enabled()),"cudnn_allow_tf32":bool(torch.backends.cudnn.allow_tf32) if c and hasattr(torch.backends.cudnn,"allow_tf32") else None,"cuda_matmul_allow_tf32":bool(m.allow_tf32) if m is not None and hasattr(m,"allow_tf32") else None}
def environment_metadata(device):return {"python":sys.version,"platform":platform.platform(),"numpy":np.__version__,"torch":torch.__version__,"torchvision":torchvision.__version__,"device":str(device),"gpu_name":torch.cuda.get_device_name(device.index or 0) if device.type=="cuda" else None,"cuda_available":bool(torch.cuda.is_available()),"torch_cuda_version":torch.version.cuda,"cudnn_version":torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,"CUBLAS_WORKSPACE_CONFIG":os.environ.get("CUBLAS_WORKSPACE_CONFIG"),"backend_reproducibility":backend_metadata()}
def sha256_array(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def sha256_file(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for ch in iter(lambda:f.read(1024*1024),b""):h.update(ch)
    return h.hexdigest()
def weak_realization_records(meta):
    r=meta.get("weak_realizations")
    if isinstance(r,list) and r:return [dict(x) for x in r]
    return [{"realization_index":1,"weak_seed":int(meta.get("weak_seed",-1)),"weak_train_file":"weak_train.npy","weak_val_file":"weak_val.npy"}]
def load_prepared(p,trials,allow_shared):
    p=Path(p);m=load_json(p/"metadata.json");tr=np.load(p/"train_indices.npy",allow_pickle=False).astype(np.int64,copy=False);va=np.load(p/"val_indices.npy",allow_pickle=False).astype(np.int64,copy=False);k=int(m["num_classes"])
    if m.get("official_test_loaded") is not False or np.intersect1d(tr,va).size:raise RuntimeError("Invalid prepared realization.")
    for fn,a in [("train_indices.npy",tr),("val_indices.npy",va)]:
        if sha256_array(a)!=m["files"][fn]["sha256"]:raise RuntimeError(f"Prepared hash mismatch: {fn}")
    records=weak_realization_records(m);shared=False
    if len(records)<trials:
        if allow_shared and len(records)==1:records=[dict(records[0]) for _ in range(trials)];shared=True
        else:raise RuntimeError(f"Prepared data has {len(records)} weak realization(s) for {trials} Stage-2 trials.")
    out=[]
    for pos,r in enumerate(records[:trials],1):
        tf=str(r["weak_train_file"]);vf=str(r["weak_val_file"]);wt=np.load(p/tf,allow_pickle=False).astype(np.uint8,copy=False);wv=np.load(p/vf,allow_pickle=False).astype(np.uint8,copy=False)
        if wt.shape!=(tr.size,k) or wv.shape!=(va.size,k):raise RuntimeError("Weak realization shape mismatch.")
        if sha256_array(wt)!=m["files"][tf]["sha256"] or sha256_array(wv)!=m["files"][vf]["sha256"]:raise RuntimeError("Weak realization hash mismatch.")
        out.append({"trial_index":pos,"realization_index":int(r.get("realization_index",1)),"weak_seed":int(r.get("weak_seed",-1)),"weak_train_file":tf,"weak_val_file":vf,"weak_train_sha256":sha256_array(wt),"weak_val_sha256":sha256_array(wv),"weak_train":wt,"weak_val":wv,"shared_across_trials":shared})
    return m,tr,va,out
def validate_q(q,k):
    if q.shape!=(k,k) or not np.all(np.isfinite(q)) or np.any(q<0) or np.any(q>1) or not np.array_equal(np.diag(q),np.zeros(k,dtype=q.dtype)):raise ValueError("Invalid Q matrix.")
def q_sources(root,cfg,sm,meta,trials,q_source,q_estimation_subdir,prepared):
    seeds=[int(x) for x in cfg["trial_seeds"]];dirs=list(sm["trial_directories"])
    if len(seeds)!=trials or len(dirs)!=trials:raise ValueError("Stage-1 trial count mismatch.")
    out=[];k=int(meta["num_classes"])
    if q_source=="oracle":
        qp=Path(prepared)/"Q_true.npy"
        if not qp.is_file():raise FileNotFoundError("Oracle-Q requested but Q_true.npy is missing.")
        q=np.load(qp,allow_pickle=False).astype(np.float64,copy=False);validate_q(q,k)
        if sha256_array(q)!=meta["files"]["Q_true.npy"]["sha256"]:raise RuntimeError("Q_true prepared hash mismatch.")
        qsha=sha256_file(qp)
        for i,(s,d) in enumerate(zip(seeds,dirs),1):
            out.append({"trial_index":i,"trial_seed":s,"q_source":"oracle","q_path":str(qp.resolve()),"q_sha256":qsha,"q_matrix":q.copy(),"stage1_trial_dir":str((Path(root)/d).resolve()),"stage1_checkpoint":None,"stage1_checkpoint_sha256":None})
        return out
    for i,(s,d) in enumerate(zip(seeds,dirs),1):
        td=Path(root)/d;qp=td/q_estimation_subdir/"Q_hat.npy";pp=td/q_estimation_subdir/"provenance.json";pr=load_json(pp);s1trial=load_json(td/"run_config.json")
        if int(pr["trial_index"])!=i or int(pr["trial_seed"])!=s or pr.get("prepared_file_hashes")!=meta.get("files") or pr.get("row_normalized") is not False or pr.get("Q_true_used_for_Q_hat_estimation") is not False or sha256_file(qp)!=pr.get("Q_hat_sha256"):raise RuntimeError("Q_hat provenance mismatch.")
        if int(s1trial.get("trial_index",-1))!=i or int(s1trial.get("trial_seed",-1))!=s:raise RuntimeError("Stage-1 trial provenance mismatch.")
        for key in ("weak_seed","weak_train_sha256","weak_val_sha256"):
            if pr.get(key)!=s1trial.get(key):raise RuntimeError(f"Q_hat/Stage-1 weak-realization provenance mismatch: {key}.")
        q=np.load(qp,allow_pickle=False).astype(np.float64,copy=False);validate_q(q,k);out.append({"trial_index":i,"trial_seed":s,"q_source":"estimated","q_path":str(qp.resolve()),"q_sha256":pr["Q_hat_sha256"],"q_matrix":q,"q_estimation_subdir":q_estimation_subdir,"anchors_per_class_used":pr.get("anchors_per_class_used"),"stage1_trial_dir":str(td.resolve()),"stage1_checkpoint":pr["stage1_checkpoint"],"stage1_checkpoint_sha256":pr["stage1_checkpoint_sha256"]})
    return out
def loaders(dataset,root,download,norm,aug,tr,va,wt,wv,bs,vbs,nw,seed,pin):
    tb=load_dataset(dataset,root=root,split="train",view="train",download=download,normalization=norm,augmentation=aug);vb=load_dataset(dataset,root=root,split="train",view="eval",download=download,normalization=norm,augmentation="none")
    common=dict(drop_last=False,num_workers=nw,pin_memory=pin,worker_init_fn=seed_worker,persistent_workers=False)
    return DataLoader(WeakLabelDataset(tb,tr,wt),batch_size=bs,shuffle=True,generator=torch.Generator().manual_seed(seed),**common),DataLoader(WeakLabelDataset(vb,va,wv),batch_size=vbs,shuffle=False,generator=torch.Generator().manual_seed(seed),**common)
def run_epoch(model,loader,criterion,device,opt):
    train=opt is not None;model.train(train);ls=0.;n=0;ctx=torch.enable_grad() if train else torch.inference_mode()
    with ctx:
        for x,z in loader:
            x=x.to(device,non_blocking=(device.type=="cuda"));z=z.to(device,non_blocking=(device.type=="cuda"));
            if train:opt.zero_grad(set_to_none=True)
            logits=model(x);loss=criterion(logits,z)
            if not torch.isfinite(loss):raise FloatingPointError("Non-finite Stage-2 set NLL.")
            if train:loss.backward();opt.step()
            b=int(logits.shape[0]);ls+=float(loss.item())*b;n+=b
    return ls/n
def write_history(p,r):
    f=["epoch","train_set_nll","val_set_nll","lr","train_seconds","val_seconds","epoch_seconds","cumulative_seconds","is_best"]
    with Path(p).open("w",newline="",encoding="utf-8") as h:w=csv.DictWriter(h,fieldnames=f);w.writeheader();w.writerows(r)
def window_stats(h,k,w=10):
    v=[float(r[k]) for r in h[-min(w,len(h)):]];return {"requested_window":w,"realized_window":len(v),"mean":float(np.mean(v)),"std":sample_std(v)}
def epoch_summary(p,hs):
    n=len(hs[0]);fields=["epoch","trials","train_set_nll_mean","train_set_nll_std","val_set_nll_mean","val_set_nll_std","epoch_seconds_mean","epoch_seconds_std"];rows=[]
    for e in range(n):
        tr=[float(h[e]["train_set_nll"]) for h in hs];va=[float(h[e]["val_set_nll"]) for h in hs];tm=[float(h[e]["epoch_seconds"]) for h in hs];rows.append({"epoch":e+1,"trials":len(hs),"train_set_nll_mean":float(np.mean(tr)),"train_set_nll_std":sample_std(tr),"val_set_nll_mean":float(np.mean(va)),"val_set_nll_std":sample_std(va),"epoch_seconds_mean":float(np.mean(tm)),"epoch_seconds_std":sample_std(tm)})
    with Path(p).open("w",newline="",encoding="utf-8") as h:w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(rows)
def train_trial(src,td,cfg,dataset,k,model_name,tr,va,weak_realization,a,device):
    i=src["trial_index"];s=src["trial_seed"];td.mkdir(parents=True);set_reproducibility(s);tl,vl=loaders(dataset,a.data_root,a.download,a.normalization,a.augmentation,tr,va,weak_realization["weak_train"],weak_realization["weak_val"],a.batch_size,a.val_batch_size or a.batch_size,a.num_workers,s,device.type=="cuda");model=build_model(model_name,k).to(device);revision=revision_config(a);q_used,q_info=save_training_q(td,src["q_matrix"],q_source=src["q_source"],epsilon=revision["q_epsilon"]);crit=SetLikelihoodLoss(torch.from_numpy(q_used),gamma=revision["gamma"]).to(device);opt=torch.optim.AdamW(model.parameters(),lr=a.lr,betas=(a.beta1,a.beta2),eps=a.adam_eps,weight_decay=a.weight_decay);tc=dict(cfg);tc.update(revision);tc.update(q_info);tc.update({"trial_index":i,"trial_seed":s,"seed":s,"q_source":src["q_source"],"Q_path":src["q_path"],"Q_sha256":src["q_sha256"],"stage1_checkpoint":src["stage1_checkpoint"],"weak_realization_index":int(weak_realization["realization_index"]),"weak_seed":int(weak_realization["weak_seed"]),"weak_train_file":weak_realization["weak_train_file"],"weak_val_file":weak_realization["weak_val_file"],"weak_train_sha256":weak_realization["weak_train_sha256"],"weak_val_sha256":weak_realization["weak_val_sha256"],"trainable_parameters":count_trainable_parameters(model),"backend_reproducibility":backend_metadata()});save_json(td/"run_config.json",tc);save_json(td/"environment.json",environment_metadata(device));best=float("inf");be=-1;hist=[];cum=0.;start=time.perf_counter();bp=td/"best_stage2.pt";lp=td/"last_stage2.pt"
    for e in range(1,a.epochs+1):
        e0=time.perf_counter();t=time.perf_counter();trn=run_epoch(model,tl,crit,device,opt);trs=time.perf_counter()-t;t=time.perf_counter();val=run_epoch(model,vl,crit,device,None);vas=time.perf_counter()-t;es=time.perf_counter()-e0;cum+=es;ib=val<best
        if ib:best=float(val);be=e
        ck={"stage":"stage2","trial_index":i,"trial_seed":s,"epoch":e,"best_epoch":be,"best_val_set_nll":best,"current_val_set_nll":float(val),"dataset":dataset,"num_classes":k,"model_name":model_name,"model_state_dict":model.state_dict(),"optimizer_state_dict":opt.state_dict(),"run_config":tc};torch.save(ck,lp)
        if ib:torch.save(ck,bp)
        row={"epoch":e,"train_set_nll":float(trn),"val_set_nll":float(val),"lr":float(opt.param_groups[0]["lr"]),"train_seconds":float(trs),"val_seconds":float(vas),"epoch_seconds":float(es),"cumulative_seconds":float(cum),"is_best":ib};hist.append(row);write_history(td/"history.csv",hist);print(f"[Stage-2][{i:02d}] {e:03d}/{a.epochs:03d} train={trn:.6f} val={val:.6f}")
    total=time.perf_counter()-start;sm={"trial_index":i,"trial_seed":s,"q_source":src["q_source"],"Q_sha256":src["q_sha256"],"weak_seed":int(weak_realization["weak_seed"]),"best_epoch":be,"best_val_set_nll":best,"total_seconds":float(total),"train_phase_seconds":float(sum(r["train_seconds"] for r in hist)),"last_10_train_set_nll":window_stats(hist,"train_set_nll"),"last_10_val_set_nll":window_stats(hist,"val_set_nll"),"best_checkpoint":str(bp),"selection_used_test":False,"selection_used_Q_true":src["q_source"]=="oracle","official_test_used":False};sm.update(revision);sm.update(q_info);save_json(td/"summary.json",sm);del model,crit,opt,tl,vl
    if device.type=="cuda":torch.cuda.empty_cache()
    return sm,hist

def main():
    p=build_parser();a=p.parse_args();
    if a.trials<=0 or a.epochs<=0 or a.batch_size<=0:p.error("trials/epochs/batch-size must be > 0")
    s1=Path(a.stage1_run_dir);s1c=load_json(s1/"experiment_config.json");s1s=load_json(s1/"experiment_summary.json")
    if int(s1c["trials"])!=a.trials or s1c.get("reproducibility_policy")!=REPRODUCIBILITY_POLICY:raise RuntimeError("Stage-1 trial/reproducibility mismatch.")
    prepared=Path(a.prepared_dir) if a.prepared_dir else Path(s1c["prepared_dir"]);allow_shared=not bool(s1c.get("weak_realization_varies_across_trials",False));meta,tr,va,weak_realizations=load_prepared(prepared,a.trials,allow_shared)
    if meta.get("files")!=s1c.get("prepared_file_hashes") or meta.get("setting")!=s1c.get("prepared_setting_for_bookkeeping"):raise RuntimeError("Prepared realization mismatch.")
    prepared_setting=str(meta.get("setting",""))
    if prepared_setting not in SUPPORTED_STAGE2_SETTINGS:
        raise ValueError(f"Unsupported Stage-2 benchmark setting: {prepared_setting!r}.")
    generation_matches_native_bmcl_model=prepared_setting in NATIVE_BMCL_SETTINGS
    benchmark_regime="native_bmcl" if generation_matches_native_bmcl_model else "external_protocol_compatibility"
    stage2_objective_interpretation="native_bmcl_likelihood" if generation_matches_native_bmcl_model else "cross_protocol_compatibility_evaluation"
    dataset=str(meta["dataset"]);k=int(meta["num_classes"]);sources=q_sources(s1,s1c,s1s,meta,a.trials,a.q_source,a.q_estimation_subdir,prepared)
    dataset_spec=get_dataset_spec(dataset);model_spec=get_model_spec(a.model)
    if dataset_spec.modality=="image":
        compatible=model_spec.input_kind=="image" and model_spec.input_channels==dataset_spec.input_channels
    elif dataset_spec.modality=="vector":
        compatible=model_spec.input_kind=="vector" and model_spec.input_dim==dataset_spec.feature_dim
    else:
        raise ValueError(f"Unsupported dataset modality {dataset_spec.modality!r}.")
    if not compatible:raise ValueError("Model/dataset input mismatch.")
    out=Path(a.output_dir)
    if out.exists() and any(out.iterdir()):
        if not a.overwrite:raise FileExistsError(out)
        shutil.rmtree(out)
    out.mkdir(parents=True);device=resolve_device(a.device,a.gpu_id);set_reproducibility(sources[0]["trial_seed"]);seeds=[s["trial_seed"] for s in sources];qs=[{k:v for k,v in s.items() if k!="q_matrix"} for s in sources]
    trial_protocol="legacy_fixed_weak_realization_stage2" if allow_shared else TRIAL_PROTOCOL
    cfg={"stage":"stage2","trial_protocol":trial_protocol,"trials":a.trials,"trial_seeds":seeds,"stage1_trial_seeds":seeds,"stage1_and_stage2_seed_paired":True,"prepared_realization_fixed_across_trials":allow_shared,"weak_realization_varies_across_trials":not allow_shared,"weak_realization_seeds":[int(r["weak_seed"]) for r in weak_realizations],"Q_hat_varies_by_paired_stage1_trial":a.q_source=="estimated","stage1_run_dir":str(s1.resolve()),"prepared_dir":str(prepared.resolve()),"prepared_file_hashes":meta.get("files"),"dataset":dataset,"prepared_setting_for_bookkeeping":meta.get("setting"),"benchmark_regime":benchmark_regime,"generation_matches_native_bmcl_model":generation_matches_native_bmcl_model,"stage2_objective_interpretation":stage2_objective_interpretation,"num_classes":k,"q_source":a.q_source,"q_estimation_subdir":a.q_estimation_subdir if a.q_source=="estimated" else None,"q_sources":qs,"model":a.model,"loss":"set_level_negative_log_likelihood","full_T_materialized":False,"optimizer":"torch.optim.AdamW","epochs":a.epochs,"batch_size":a.batch_size,"val_batch_size":a.val_batch_size or a.batch_size,"lr":a.lr,"weight_decay":a.weight_decay,"betas":[a.beta1,a.beta2],"adam_eps":a.adam_eps,"normalization":a.normalization,"augmentation":a.augmentation,"preprocessing":preprocessing_metadata(dataset,normalization=a.normalization,augmentation=a.augmentation),"reproducibility_policy":REPRODUCIBILITY_POLICY,"backend_reproducibility":backend_metadata(),"source_control":source_control_metadata(),"checkpoint_selection":"minimum weak validation set NLL within each trial only","official_test_used":False,"true_train_val_labels_used":False,"Q_true_loaded":a.q_source=="oracle","Q_true_used_for_training":a.q_source=="oracle","Q_true_used_for_checkpoint_selection":a.q_source=="oracle","anchors_used":False,"Q_estimation_metrics_loaded":False,"Q_estimation_provenance_loaded":a.q_source=="estimated","Stage1_weights_loaded":False,"Q_hat_used":a.q_source=="estimated","Q_hat_row_normalized":False};cfg.update(revision_config(a));save_json(out/"experiment_config.json",cfg);save_json(out/"environment.json",environment_metadata(device));summ=[];hs=[];start=time.perf_counter()
    for s,weak_realization in zip(sources,weak_realizations):
        s1trial=load_json(Path(s["stage1_trial_dir"])/"run_config.json")
        if int(s1trial.get("weak_seed",-999))!=int(weak_realization["weak_seed"]) or s1trial.get("weak_train_sha256")!=weak_realization["weak_train_sha256"] or s1trial.get("weak_val_sha256")!=weak_realization["weak_val_sha256"]:raise RuntimeError("Stage-1/Stage-2 weak-realization pairing mismatch.")
        sm,h=train_trial(s,out/f"trial_{s['trial_index']:02d}_seed_{s['trial_seed']}",cfg,dataset,k,a.model,tr,va,weak_realization,a,device);summ.append(sm);hs.append(h)
    epoch_summary(out/"epoch_summary.csv",hs);best=[x["best_val_set_nll"] for x in summ];times=[x["total_seconds"] for x in summ];summary={"trials":a.trials,"trial_seeds":seeds,"trial_directories":[f"trial_{s['trial_index']:02d}_seed_{s['trial_seed']}" for s in sources],"q_source":a.q_source,"Q_sha256":[s["q_sha256"] for s in sources],"weak_realization_seeds":[int(r["weak_seed"]) for r in weak_realizations],"best_epochs":[x["best_epoch"] for x in summ],"best_val_set_nll_values":best,"best_val_set_nll_mean":float(np.mean(best)),"best_val_set_nll_std":sample_std(best),"trial_total_seconds_values":times,"trial_total_seconds_mean":float(np.mean(times)),"trial_total_seconds_std":sample_std(times),"experiment_total_seconds":float(time.perf_counter()-start),"official_test_used":False,"test_accuracy_available":False,"std_convention":"sample standard deviation (ddof=1) when trials>1; 0.0 when trials=1"};summary.update(revision_config(a));save_json(out/"experiment_summary.json",summary);print("Stage-2 paired repeated-trial training complete.")
if __name__=="__main__":main()
