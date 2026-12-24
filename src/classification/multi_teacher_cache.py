"""Training-only, resumable probability cache for the final paired V2 experiment."""
import hashlib
import json
from pathlib import Path
import time

import torch

from src.classification.evaluation import sha256_file
from src.classification.grade_resume import save_checkpoint, write_run_metadata
from src.classification.lens_v4_data import check_patients, subset
from src.classification.lesion_cache import cohorts
from src.eyepacs_paths import PROJECT_ROOT

BENCH = PROJECT_ROOT / 'runs/lens-ensemble/20261215T141736Z-33e58a27'
BENCH_SHA = 'd28dafd2d1b477de7dcf6af84eb023a4aa0fe185fda5ae4065e60a6c94c62366'
ROOT = PROJECT_ROOT / 'runs/lens-multi-teacher'
ORDER = 'GDFC'
BATCH = 16


def benchmark():
    path = BENCH / 'inputs.json'
    if sha256_file(path) != BENCH_SHA:
        raise ValueError('Ensemble provenance changed')
    return json.loads(path.read_text(encoding='utf-8'))


def roster(smoke=False):
    rows, digest = cohorts()
    check_patients(rows)
    if digest != benchmark()['split_sha256'] or [len(rows[s]) for s in ('train','val')] != [21250,4626]:
        raise ValueError('Wrong clean_dataset split')
    return subset(rows, 8 if smoke else None), digest


def identity(frame, digest):
    if (frame.empty or not frame.split.eq('train').all() or not frame.image.is_unique
            or not frame.patient_id.eq(frame.image.str.split('_').str[0]).all()
            or not frame.level.isin(range(5)).all()):
        raise ValueError('Invalid training identities')
    return dict(split_sha256=digest, split='train', images=frame.image.tolist(),
                patients=frame.patient_id.tolist(), levels=frame.level.tolist(),
                benchmark_sha256=BENCH_SHA, order=ORDER, version=1)


def tensor_sha(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def validate(payload, key):
    p = payload['probabilities']
    if (payload['key'] != key or p.shape != (len(key['images']),4,5) or p.dtype != torch.float32
            or not torch.isfinite(p).all() or (p<=0).any()
            or not torch.allclose(p.sum(-1),torch.ones_like(p[:,:,0]),rtol=0,atol=2e-6)
            or tensor_sha(p) != payload['sha256']):
        raise ValueError('Invalid teacher probabilities or cache identity')
    return p


def read_cache(folder, frame, digest):
    cache = torch.load(folder/'train.pt',map_location='cpu',weights_only=True)
    p = validate(cache,identity(frame,digest))
    q = p.mean(1)
    meta = json.loads((folder/'config.json').read_text(encoding='utf-8'))
    sources = benchmark()['models']
    if (meta['split_sha256'] != digest or meta['benchmark'] != BENCH.name or meta['split'] != 'train'
            or meta['order'] != ORDER or meta['eyes'] != len(frame) or meta['patients'] != frame.patient_id.nunique()
            or meta['probabilities_sha256'] != cache['sha256'] or meta['q_sha256'] != tensor_sha(q)
            or any(meta['sources'][k][f] != sources[k][f] for k in ORDER for f in ('epoch','path','sha256'))
            or not torch.equal(cache['q'],q)):
        raise ValueError('Teacher average changed')
    return q


def verify_files(digest):
    sources = {}
    for k,epoch in zip(ORDER,(72,40,5,4),strict=True):
        info = benchmark()['models'][k]
        path = PROJECT_ROOT/info['path']
        for f,field in [(path,'sha256'),(path.with_name('config.json'),'config_sha256'),
                        (path.with_name('history.csv'),'history_sha256')]:
            if sha256_file(f) != info[field]:
                raise ValueError(f'Changed benchmark source {f}')
        state = torch.load(path,weights_only=True,map_location='cpu',mmap=True)
        if (state['epoch']!=epoch or state['split_sha256']!=digest or state['run_id']!=path.parent.name):
            raise ValueError(f'Invalid checkpoint identity for {k}')
        sources[k] = dict(path=info['path'],epoch=epoch,sha256=info['sha256'])
    return sources


def teachers(frame,digest,device):
    from src.classification.detail_joint import DetailGrades
    from src.classification.lens_v4_data import load_head, read_vectors
    from src.classification.lesion_cache import load_lens
    from src.classification.train_convnext_tiny_5class import create_grade_model

    info = benchmark()['models']
    global_model = load_lens(digest,device)
    detail,conv = DetailGrades(),create_grade_model(False,.3,'convnext_tiny')
    for k,model in [('D',detail),('C',conv)]:
        ck = torch.load(PROJECT_ROOT/info[k]['path'],weights_only=True,map_location='cpu',mmap=True)
        model.load_state_dict(ck['model_state_dict'],strict=True)
        model.requires_grad_(False).eval().to(device)
    detail.to(memory_format=torch.channels_last)
    head,meta,epoch = load_head((PROJECT_ROOT/info['F']['path']).parent)
    rows,vectors,provenance = read_vectors()
    if (meta['training']['seed']!=43 or epoch!=5 or meta['variant']!='split' or meta['data']!=provenance
            or not rows['train'].loc[frame.index].equals(frame)):
        raise ValueError('Frozen encoder cache does not match the benchmark')
    vectors = vectors['train'][rows['train'].index.get_indexer(frame.index)].to(device)
    return global_model,detail,head.requires_grad_(False).eval().to(device),conv,vectors


@torch.inference_mode()
def prepare(folder,smoke=False, *, stop_after=None):
    from src.classification.lens_v4_images import make_loader, normalization, transfer
    from src.classification.train_lens_v4_images import setup

    rows,digest = roster(smoke)
    frame = rows['train']
    key = identity(frame,digest)
    if (folder/'train.pt').exists():
        q = read_cache(folder,frame,digest)
        print(f'Validated cached targets for {len(q)} training eyes. No inference.',flush=True)
        return 0
    started = time.monotonic()
    sources = verify_files(digest)
    blocks = folder/'batches'
    blocks.mkdir(parents=True,exist_ok=True)
    chunks,missing = {},[]
    for start in range(0,len(frame),BATCH):
        path = blocks/f'{start:05d}.pt'
        if path.exists():
            chunks[start] = validate(torch.load(path,weights_only=True,map_location='cpu'),
                                     identity(frame.iloc[start:start+BATCH],digest))
        else:
            missing.append(start)
    print(f'Training cache: {len(chunks)} batches restored, {len(missing)} pending',flush=True)
    count = 0
    if missing:
        device = setup(42)
        torch.cuda.reset_peak_memory_stats()
        g,d,f,c,vectors = teachers(frame,digest,device)
        norm = normalization(device)
        indices = [i for start in missing for i in range(start,min(start+BATCH,len(frame)))]
        loader = make_loader(frame.iloc[indices],'train',BATCH,0 if smoke else 4,42,augment=False)
        for start,batch in zip(missing,loader,strict=True):
            (x,local,mask),y,idx = transfer(batch,device,norm)
            part = frame.iloc[start:start+BATCH]
            if ([indices[i] for i in idx.tolist()] != list(range(start,start+len(part)))
                    or y.tolist()!=part.level.tolist() or
                    [loader.dataset.names[i] for i in idx.tolist()]!=part.image.tolist()):
                raise ValueError('Unaligned teacher batch')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                zg = g(x)
                zd = torch.cat([d(a,b) for a,b in zip(local.split(8),mask.split(8),strict=True)])
                zc = c(x.contiguous())
            zf = f(vectors[start:start+len(part)])
            p = torch.stack([z.float().softmax(1) for z in (zg,zd,zf,zc)],1).cpu()
            payload = dict(key=identity(part,digest),probabilities=p,sha256=tensor_sha(p))
            chunks[start] = validate(payload,identity(part,digest))
            save_checkpoint(blocks/f'{start:05d}.pt',payload)
            count += 1
            if count%50==0:
                print(f'Committed {len(chunks)} / {(len(frame)+BATCH-1)//BATCH} teacher batches',flush=True)
            if count==stop_after:
                return count
    p = torch.cat([chunks[i] for i in sorted(chunks)])
    payload = dict(key=key,probabilities=p,q=p.mean(1),sha256=tensor_sha(p))
    validate(payload,key)
    meta = dict(dataset='clean_dataset',split='train',split_sha256=digest,benchmark=BENCH.name,
                sources=sources,order=ORDER,eyes=len(frame),patients=frame.patient_id.nunique(),
                normalization='ImageNet RGB, CLAHE 512 G/C, 1024 with FOV mask D, verified original F embeddings',
                precision='CUDA BF16 image models, native heads, FP32 Frozen and probabilities',
                batch=BATCH,detail_batch=8,augmentation=False,temperature_applied=False,
                probabilities_sha256=payload['sha256'],q_sha256=tensor_sha(payload['q']),
                elapsed_last_pass=time.monotonic()-started,computed_batches=count,
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if count else None)
    write_run_metadata(folder,meta)
    save_checkpoint(folder/'train.pt',payload)
    read_cache(folder,frame,digest)
    print(json.dumps(meta,indent=2),flush=True)
    return count


if __name__=='__main__':
    prepare(ROOT/'cache')
