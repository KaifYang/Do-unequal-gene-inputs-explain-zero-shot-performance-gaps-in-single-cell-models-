"""Frozen CUDA encoder forward passes over packed inputs generated on the CPU."""
import os
import json
import hashlib
import platform
import sys
import time
from pathlib import Path
import torch
import transformers
import numpy as np
from encoder import load_model, CHECKPOINT_SHA256, FILE_SHA256
from common import (CFG,ROOT,C,R,GPU_JOBS,N,ordered,sha,digest,log,dump,atomic,
                    save_matrix,load_matrix,matrix_file,panel_hash)

WEIGHTS = Path(os.environ["PANCREAS_WEIGHTS"])
GF_HASH = "8d860e2125884475dd42bc2cd9a0e60c60808a7351241e08f2154931ffc142da"
GF_ENCODER = "54f54cc60d8a2095c97a51495301f88c11897a72cf350284b33b64d4a562910d"


def load(method):
    if method == "scGPT":
        d = WEIGHTS / "scgpt/scGPT_human"
        for file, checksum in CHECKPOINT_SHA256.items():
            assert sha(d/file)==checksum
        config=json.loads((d/"args.json").read_text())
        vocab=json.loads((d/"vocab.json").read_text())
        model,n=load_model(d,config,vocab,"pretrained",0)
        assert n==153 and config["max_seq_len"]==1200
        pad=vocab["<pad>"]
        provenance=dict(checkpoint="wanglab/scGPT-human@a24c237",files=CHECKPOINT_SHA256,
                        tensors=n,pooling="final CLS, L2-normalized",limit=1200)
    else:
        d=WEIGHTS/"Geneformer/default"
        assert sha(d/"pytorch_model.bin")==GF_HASH and sha(d/"config.json")==FILE_SHA256["config.json"]
        state=torch.load(d/"pytorch_model.bin",map_location="cpu",weights_only=True)
        keys=sorted(k for k in state if k.startswith("bert.") and not k.endswith(("position_ids","token_type_ids")))
        h=hashlib.sha256()
        for k in keys:
            h.update(k.encode())
            h.update(state[k].contiguous().numpy().tobytes())
        assert len(keys)==101 and h.hexdigest()==GF_ENCODER
        cfg=transformers.BertConfig.from_json_file(str(d/"config.json"))
        model=transformers.BertModel(cfg,add_pooling_layer=False)
        model.load_state_dict({k[5:]:state[k] for k in keys},strict=True)
        pad=cfg.pad_token_id
        assert cfg.max_position_embeddings==2048 and cfg.num_hidden_layers==6
        provenance=dict(checkpoint="ctheodoris/Geneformer@5d0082c",files={"pytorch_model.bin":GF_HASH,
                        "config.json":FILE_SHA256["config.json"]},encoder_sha256=GF_ENCODER,
                        tensors=len(keys),pooling="penultimate layer, nonpad mean",limit=2048)
    model=model.eval().requires_grad_(False).cuda()
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    return model,pad,provenance


def inputs(job,ids):
    path=C/"inputs"/("_".join(job)+".npz")
    with np.load(path) as z:
        ordered(z["cell_ids"],ids)
        assert str(z["genes_sha"])==panel_hash(job[1]) and str(z["design"])==sha(ROOT/"design.json")
        off,codes,values=z["offset"],z["tokens"],z["values"]
    lengths=np.diff(off)
    assert lengths.min()>0 and len(lengths)==N and off[-1]==len(codes)
    assert lengths.max()<=(1200 if job[0]=="scGPT" else 2048)
    return off,codes,values,lengths,sha(path)


@torch.inference_mode()
def forward(method,encoder,data,index):
    model,pad,_=encoder
    gpt=method=="scGPT"
    off,codes,values,lengths,_=data
    start=time.perf_counter()
    # Sort only for batching. Scatter once at the end to recover the exact original row order.
    perm=np.argsort(lengths[index],kind="stable")
    order=index[perm]
    out=torch.empty((len(order),512 if gpt else 256),device="cuda",dtype=torch.float32)
    torch.cuda.reset_peak_memory_stats()
    lo=0
    while lo<len(order):
        hi=min(len(order),lo+128)
        while (hi-lo)*lengths[order[hi-1]]>32768 and hi-lo>1:
            hi=lo+(hi-lo)//2
        ix=order[lo:hi]
        positions=np.arange(lengths[ix[-1]])[None,:]
        padding=positions>=lengths[ix,None]
        loc=off[ix,None]+positions
        loc[padding]=0
        tokens=codes[loc].astype(np.int64)
        tokens[padding]=pad
        x=torch.as_tensor(tokens,device="cuda")
        if gpt:
            val=values[loc].astype(np.float32)
            val[padding]=-2
            y=model(x,torch.as_tensor(val,device="cuda"),x.eq(pad))
        else:
            mask=x.ne(pad)
            hidden=model(input_ids=x,attention_mask=mask,output_hidden_states=True).hidden_states[-2]
            y=(hidden*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
        out[lo:hi]=y.float()
        lo=hi
    arr=out.cpu().numpy()
    result=np.empty_like(arr)
    result[perm]=arr
    # Verify that the scatter is a permutation even for the pilot subset.
    assert np.array_equal(np.sort(order),np.sort(index)) and len(set(index))==len(index)
    assert np.isfinite(result).all() and np.min(np.linalg.norm(result,axis=1))>0
    if gpt:
        np.testing.assert_allclose(np.linalg.norm(result,axis=1),1,atol=2e-5)
    return result,dict(seconds=time.perf_counter()-start,cells=len(index),
         mean_tokens=float(lengths[index].mean()),max_tokens=int(lengths[index].max()),
         peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20)


def execute(job, models, ids, expected):
    m,p=job
    tag='_'.join(job)
    data=inputs(job,ids)
    assert data[-1]==expected['sha'] and expected['cells']==N
    path=matrix_file(*job)
    pilot=R/('pilot_'+tag+'.json')
    if p in ['hvg1000','hvg'+str(max(CFG['counts'])),'nativeGPT','nativeGF'] and not pilot.exists():
        ix=np.argsort(data[3],kind='stable')[np.linspace(0,N-1,256,dtype=int)]
        a,details=forward(m,models[m],data,ix)
        b,_=forward(m,models[m],data,ix)
        np.testing.assert_allclose(a,b,atol=1e-5,rtol=1e-4)
        details['max_repeat_delta']=float(np.abs(a-b).max())
        dump(pilot,details)
    if path.exists():
        y,meta=load_matrix(m,p,ids)
        assert meta['input_sha']==data[-1] and meta['run_sha']==sha(R/'gpu_run.json')
    else:
        y,meta=forward(m,models[m],data,np.arange(N))
        meta.update(input_sha=data[-1],run_sha=sha(R/'gpu_run.json'),device='cuda')
        save_matrix(m,p,y,ids,meta)
    dump(ROOT/'checks'/(tag+'.json'),dict(sha=sha(path),job=list(job),**meta))
    log('Completed',tag,round(meta['seconds'],2),'s')

def main():
    from common import BASE
    assert torch.cuda.is_available()
    torch.manual_seed(7)
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision("high")
    ids=np.load(C/"cell_ids.npy")
    ordered(ids,ids)
    assert digest(ids)==json.loads((R/'prepared.json').read_text())['cell_hash']
    models={m:load(m) for m in ("scGPT","Geneformer")}
    run=dict(gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),cuda=torch.version.cuda,
          python=platform.python_version(),transformers=transformers.__version__,numpy=np.__version__,
          precision="float32, high matmul precision (TF32 enabled)",max_cells=128,max_tokens=32768,
          cells_sha=digest(ids),design=sha(ROOT/'design.json'),code_sha={p:sha(BASE/p) for p in ("gpu.py","encoder.py","common.py")},
          models={k:v[2] for k,v in models.items()})
    if (R/'gpu_run.json').exists():
        assert run==json.loads((R/'gpu_run.json').read_text())
    else:dump(R/'gpu_run.json',run)
    log('Ready',N,'cells',run['gpu'])
    last=time.monotonic()
    while True:
        pending=[j for j in GPU_JOBS if not (ROOT/'checks'/('_'.join(j)+'.json')).exists()]
        if not pending:break
        ready=[j for j in pending if (ROOT/'ready'/('_'.join(j)+'.json')).exists()]
        if not ready:
            if time.monotonic()-last > 600: return
            time.sleep(2)
            continue
        job=ready[0]
        manifest=json.loads((ROOT/'ready'/('_'.join(job)+'.json')).read_text())
        assert manifest['job']==list(job)
        log('Starting',job,len(pending),'remaining')
        execute(job,models,ids,manifest)
        torch.cuda.empty_cache()
        last=time.monotonic()
    log('All passes complete')

if __name__=='__main__':main()
