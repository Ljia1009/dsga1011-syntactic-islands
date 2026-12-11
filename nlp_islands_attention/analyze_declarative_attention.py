#!/usr/bin/env python3
"""Period-to-inserted-filler attention for the three BLiMP declarative datasets.
Run from the existing SLOR project. Python 3.8+ syntax; existing dependencies.
Layer/head numbers in outputs are zero-based. Attention is a probability, not SLOR.
"""
import argparse
import gc
import hashlib
import json
import re
from pathlib import Path

FILES = {
    'adjunct': 'adjunct_island_declarative.jsonl',
    'fronted': 'adjunct_island_fronted_declarative.jsonl',
    'complex_np': 'complex_NP_island_declarative.jsonl',
}
MODELS = {
    'gpt2-small': 'openai-community/gpt2',
    'gpt2-medium': 'openai-community/gpt2-medium',
    'pythia-410m': 'EleutherAI/pythia-410m',
}
LABELS = ('good', 'bad')


def locate_target(sentence, filler, dataset, label):
    """Character span of inserted filler in the supplied declarative templates."""
    if not sentence.endswith('.') or not filler or filler not in ('Bob', 'something', 'patients'):
        raise ValueError('Expected a period-terminated sentence and default gap filler')
    matches = list(re.finditer(r'(?<!\w)' + re.escape(filler) + r'(?!\w)', sentence))
    if dataset == 'complex_np' or (dataset, label) in [('adjunct', 'bad'), ('fronted', 'good')]:
        # These templates always place the inserted occurrence immediately before the period.
        candidates = [m for m in matches if m.end() == len(sentence)-1]
    elif (dataset, label) == ('fronted', 'bad'):
        candidates = [m for m in matches if sentence[m.end():].startswith(', ')]
    elif (dataset, label) == ('adjunct', 'good'):
        candidates = [m for m in matches if re.match(r' (after|before|while|without)\b', sentence[m.end():])]
    else:
        raise ValueError('Unknown dataset/label')
    if len(candidates) != 1:
        raise ValueError('Cannot uniquely identify inserted target: ' + sentence)
    return candidates[0].span()


def load_data(data_dir, limit=None):
    data, hashes = {}, {}
    for name, filename in FILES.items():
        path = Path(data_dir) / filename
        raw = path.read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        rows = [json.loads(line) for line in raw.decode('utf-8-sig').splitlines() if line.strip()]
        if len(rows) < 2 or len({str(r['pairID']) for r in rows}) != len(rows):
            raise ValueError('{}: need at least two unique pair IDs'.format(path))
        data[name] = {str(r['pairID']): r for r in rows}
        for r in rows:
            for label in LABELS:
                locate_target(r['sentence_'+label], r['gap_filler'], name, label)
    ids = list(data['adjunct'])
    if set(ids) != set(data['fronted']):
        raise ValueError('Adjunct and fronted pair IDs differ')
    for pid in ids:
        if data['adjunct'][pid]['gap_filler'] != data['fronted'][pid]['gap_filler']:
            raise ValueError('Adjunct filler mismatch: ' + pid)
    data['fronted'] = {pid: data['fronted'][pid] for pid in ids}
    selected = {}
    for name, mapping in data.items():
        rows = list(mapping.values())[:limit]
        if len(rows) < 2:
            raise ValueError('Need at least two pairs for statistics')
        selected[name] = rows
        print('{}: {} selected / {} validated pairs'.format(name, len(rows), len(mapping)), flush=True)
    return selected, hashes


def token_positions(text, offsets, span):
    """Map exact character spans to all overlapping subtokens; no special tokens yet."""
    start, end = span
    if not (0 <= start < end <= len(text)-1):
        raise ValueError('Invalid target span')
    positions = [i for i, (a,b) in enumerate(offsets) if a < end and b > start]
    covered = set()
    for i in positions:
        a,b = offsets[i]
        covered.update(range(max(a,start), min(b,end)))
        if text[a:min(b,start)].strip() or text[max(a,end):b].strip():
            raise ValueError('Target token overlaps another nonspace character: ' + text)
    if any(i not in covered for i in range(start,end) if not text[i].isspace()):
        raise ValueError('Tokenizer failed to cover filler: ' + text)
    q = [i for i,(a,b) in enumerate(offsets) if a <= len(text)-1 < b]
    if len(q) != 1 or q[0] != len(offsets)-1:
        raise ValueError('Final period is not the final token: ' + text)
    a,b = offsets[q[0]]
    if text[a:b].strip() != '.' or not positions or max(positions) >= q[0]:
        raise ValueError('Period is not a standalone token or target precedes it incorrectly: ' + text)
    return q[0], positions


def extract_batch(attentions, query, targets, valid):
    """Return [batch, layer, head], summing keys only at inserted target subtokens."""
    import torch
    if not attentions or any(a is None for a in attentions):
        raise RuntimeError('Model returned no attention tensors; eager attention is required')
    result = []
    batch = torch.arange(len(query), device=query.device)
    for a in attentions:
        if a.ndim != 4 or a.shape[0] != len(query) or a.shape[2:] != (valid.shape[1], valid.shape[1]):
            raise RuntimeError('Unexpected attention tensor shape: ' + str(a.shape))
        # Index query dimension, retaining head and key dimensions.
        weights = a[batch, :, query, :].float()
        if not torch.isfinite(weights).all() or (weights < -1e-6).any():
            raise RuntimeError('Invalid attention weights')
        if not torch.allclose(weights.sum(-1), torch.ones_like(weights.sum(-1)), atol=1e-4, rtol=1e-4):
            raise RuntimeError('Attention rows are not normalized')
        if (weights.masked_fill(valid[:,None,:], 0).abs().sum(-1) > 1e-4).any():
            raise RuntimeError('Nonzero attention to padding')
        result.append((weights * targets[:,None,:]).sum(-1))
    return torch.stack(result, dim=1).cpu().numpy()


def score_dataset(model, tokenizer, rows, dataset, batch_size, device, audit):
    import numpy as np
    import torch
    from tqdm import tqdm
    bos = tokenizer.bos_token_id
    if bos is None:
        bos = tokenizer.eos_token_id
    if bos is None:
        raise ValueError('No BOS/EOS context token')
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = bos
    entries = [(r,label) for r in rows for label in LABELS]
    chunks = []
    with torch.inference_mode():
        for start in tqdm(range(0,len(entries),batch_size), desc=dataset):
            batch = entries[start:start+batch_size]
            texts = [r['sentence_'+label] for r,label in batch]
            enc = tokenizer(texts, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
            seqs = enc['input_ids']
            width = max(map(len,seqs))+1
            context_limit = getattr(model.config,'max_position_embeddings',None)
            if context_limit is not None and width > context_limit:
                raise ValueError('Sentence exceeds model context')
            ids = torch.full((len(batch),width),pad,dtype=torch.long)
            mask = torch.zeros_like(ids,dtype=torch.bool)
            target = torch.zeros_like(mask)
            query = torch.empty(len(batch),dtype=torch.long)
            for i, ((r,label),text,seq,offsets) in enumerate(zip(batch,texts,seqs,enc['offset_mapping'])):
                span = locate_target(text,r['gap_filler'],dataset,label)
                q, keys = token_positions(text,offsets,span)
                ids[i,:len(seq)+1] = torch.tensor([bos]+seq)
                mask[i,:len(seq)+1] = True
                query[i] = q+1
                target[i,[k+1 for k in keys]] = True
                audit.append(dict(dataset=dataset,pairID=str(r['pairID']),label=label,sentence=text,
                                  gap_filler=r['gap_filler'],target_char_start=span[0],target_char_end=span[1],
                                  target_token_indices=json.dumps([k+1 for k in keys]),
                                  target_tokens=json.dumps(tokenizer.convert_ids_to_tokens([seq[k] for k in keys])),
                                  period_token_index=q+1,period_token=tokenizer.convert_ids_to_tokens(seq[q]),
                                  target_token_count=len(keys),distance_from_last_target_token=q-max(keys),
                                  text_token_count=len(seq),filler_already_present=r.get('filler_already_present',False)))
            ids,mask,query,target = (v.to(device) for v in (ids,mask,query,target))
            out = model.base_model(input_ids=ids, attention_mask=mask.long(), use_cache=False,
                                   output_attentions=True, return_dict=True)
            chunks.append(extract_batch(out.attentions,query,target,mask))
            del out
    arr = np.concatenate(chunks,axis=0)
    if arr.shape != (2*len(rows),model.config.num_hidden_layers,model.config.num_attention_heads):
        raise RuntimeError('Unexpected output shape: ' + str(arr.shape))
    return arr.reshape(len(rows),2,*arr.shape[1:])


def holm(p):
    import numpy as np
    p = np.asarray(p,dtype=float)
    if not np.isfinite(p).all() or (p<0).any() or (p>1).any():
        raise ValueError('Invalid p-values')
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return adjusted


def head_stats(arr):
    import numpy as np
    from scipy import stats
    if arr.ndim != 4 or arr.shape[1] != 2 or arr.shape[0] < 2 or not np.isfinite(arr).all():
        raise ValueError('Expected finite [pair, good/bad, layer, head] data')
    arr = arr.astype(np.float64)
    n = len(arr)
    d = arr[:,0]-arr[:,1]
    mean = d.mean(0)
    sd = d.std(0,ddof=1)
    se = sd / np.sqrt(n)
    # Treat constant differences conservatively as untestable (p=1), including all-zero heads.
    t = np.divide(mean,se,out=np.zeros_like(mean),where=se>0)
    p = np.where(se>0,stats.t.sf(t,n-1),1.)
    half = stats.t.ppf(.975,n-1)*se
    return dict(n=n,mean_good=arr[:,0].mean(0),mean_bad=arr[:,1].mean(0),mean_difference=mean,
                sd_difference=sd,sem_difference=se,t_statistic=t,p_raw_one_sided=p,
                ci95_low=mean-half,ci95_high=mean+half,
                cohens_dz=np.divide(mean,sd,out=np.full_like(mean,np.nan),where=sd>0),
                fraction_positive=(d>0).mean(0),constant_difference=(sd==0))


def tables(scores, alpha):
    import numpy as np
    import pandas as pd
    all_rows=[]
    for (model,dataset),arr in scores.items():
        s=head_stats(arr)
        for layer,head in np.ndindex(arr.shape[2:]):
            row=dict(model=model,dataset=dataset,layer=layer,head=head,n=s['n'],df=s['n']-1)
            row.update({k:v[layer,head] for k,v in s.items() if k!='n'})
            all_rows.append(row)
    df=pd.DataFrame(all_rows)
    # Exploratory single-dataset tests, corrected across all models, heads, datasets.
    df['p_holm_individual']=holm(df.p_raw_one_sided.to_numpy())
    df['significant_individual']=(df.p_holm_individual<=alpha)&(df.mean_difference>0)
    key=['model','layer','head']
    cols=key+['n','mean_difference','p_raw_one_sided']
    a=df[df.dataset=='adjunct'][cols].merge(df[df.dataset=='fronted'][cols],on=key,suffixes=('_adjunct','_fronted'),validate='one_to_one')
    a['p_conjunction_raw']=np.maximum(a.p_raw_one_sided_adjunct,a.p_raw_one_sided_fronted)
    c=df[df.dataset=='complex_np'].copy()
    # One joint family for BOTH requested research questions across all three models.
    p=holm(np.r_[a.p_conjunction_raw.to_numpy(),c.p_raw_one_sided.to_numpy()])
    a['p_holm_primary']=p[:len(a)]; c['p_holm_primary']=p[len(a):]
    a['significant']=(a.p_holm_primary<=alpha)&(a.mean_difference_adjunct>0)&(a.mean_difference_fronted>0)
    c['significant']=(c.p_holm_primary<=alpha)&(c.mean_difference>0)
    return df,a,c


def plot_all(df,a,c,out):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for model in df.model.unique():
        sub=df[df.model==model]
        dims=(int(sub.layer.max())+1,int(sub['head'].max())+1)
        vmax=max(float(sub.mean_good.max()),float(sub.mean_bad.max()),1e-9)*100
        dmax=max(float(sub.mean_difference.abs().max()),1e-9)*100
        fig,axes=plt.subplots(3,3,figsize=(15,15),layout='constrained')
        for i,dataset in enumerate(FILES):
            d=sub[sub.dataset==dataset].sort_values(['layer','head'])
            sig=(c if dataset=='complex_np' else a)
            sig=sig[(sig.model==model)&sig.significant]
            for j,(column,title) in enumerate([('mean_good','Good'),('mean_bad','Bad'),('mean_difference','Good − bad')]):
                ax=axes[i,j]
                vals=d[column].to_numpy().reshape(dims)*100
                im=ax.imshow(vals,origin='lower',aspect='auto',interpolation='nearest',
                             cmap='viridis' if j<2 else 'RdBu_r',vmin=0 if j<2 else -dmax,vmax=vmax if j<2 else dmax)
                ax.set_title('{}: {}'.format(dataset,title))
                ax.set_xlabel('Head (0-based)');ax.set_ylabel('Layer (0-based)')
                ax.set_xticks(range(dims[1]));ax.set_yticks(range(dims[0]));ax.tick_params(labelsize=7)
                if j==2 and len(sig):
                    ax.scatter(sig['head'],sig.layer,marker='o',facecolors='none',edgecolors='black',s=28,linewidths=1)
                fig.colorbar(im,ax=ax,shrink=.76,label='Attention (%)' if j<2 else 'Difference (percentage points)')
        fig.suptitle(model+' | Period → inserted target\nCircles: Holm-significant primary claims (both adjuncts, or complex NP)',fontsize=15)
        for ext in ('png','pdf'):
            fig.savefig(out/('attention_heatmaps_'+model+'.'+ext),dpi=180)
        plt.close(fig)
        # Separate binary masks: quick lookup even when effect size is very small.
        fig,axes=plt.subplots(1,2,figsize=(11,6),layout='constrained')
        for ax,tbl,title in zip(axes,(a,c),('Both adjunct datasets','Complex NP')):
            subset=tbl[tbl.model==model].sort_values(['layer','head'])
            mat=subset.significant.to_numpy().reshape(dims)
            ax.imshow(mat,origin='lower',aspect='auto',interpolation='nearest',cmap='Greens',vmin=0,vmax=1)
            ax.set_title('{}: {} heads'.format(title,int(mat.sum())))
            ax.set_xlabel('Head (0-based)');ax.set_ylabel('Layer (0-based)')
            ax.set_xticks(range(dims[1]));ax.set_yticks(range(dims[0]));ax.tick_params(labelsize=7)
        fig.suptitle(model+' | Significant good > bad attention (dark cells)')
        for ext in ('png','pdf'):
            fig.savefig(out/('significant_heads_'+model+'.'+ext),dpi=180)
        plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',default='data/declarative')
    p.add_argument('--output-dir',default='declarative_attention_results')
    p.add_argument('--device',default='cuda')
    p.add_argument('--local-files-only',action='store_true')
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--limit',type=int)
    p.add_argument('--alpha',type=float,default=.05)
    p.add_argument('--validate-only',action='store_true',help='Check dataset and target locations without importing models')
    args=p.parse_args()
    if args.batch_size<1 or (args.limit is not None and args.limit<2) or not 0<args.alpha<1:
        p.error('Need batch size >=1, limit >=2 and 0 < alpha <1')
    data,hashes=load_data(args.data_dir,args.limit)
    if args.validate_only:
        return
    import numpy as np
    import pandas as pd
    import scipy
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; request GPU or use --device cpu')
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    scores={}; metadata={}
    for name,checkpoint in MODELS.items():
        print('Loading '+name,flush=True)
        kwargs=dict(local_files_only=args.local_files_only)
        tok=AutoTokenizer.from_pretrained(checkpoint,use_fast=True,**kwargs)
        if not tok.is_fast:
            raise RuntimeError('Fast tokenizer is required for offsets')
        model=AutoModelForCausalLM.from_pretrained(checkpoint,torch_dtype=torch.float32,
                                                 attn_implementation='eager',use_safetensors=True,**kwargs)
        model.to(device).eval()
        metadata[name]=dict(checkpoint=checkpoint,revision=getattr(model.config,'_commit_hash',None),
                            layers=model.config.num_hidden_layers,heads=model.config.num_attention_heads,
                            bos_token_id=tok.bos_token_id,eos_token_id=tok.eos_token_id)
        audit=[]
        for dataset,rows in data.items():
            arr=score_dataset(model,tok,rows,dataset,args.batch_size,device,audit)
            scores[name,dataset]=arr
            np.savez_compressed(out/('attention_'+name+'_'+dataset+'.npz'),attention=arr,
                                pair_ids=np.array([str(r['pairID']) for r in rows]),labels=np.array(LABELS),
                                layer_indices=np.arange(arr.shape[2]),head_indices=np.arange(arr.shape[3]))
        pd.DataFrame(audit).to_csv(out/('token_audit_'+name+'.csv'),index=False)
        del model,tok
        gc.collect()
        if device.type=='cuda':
            torch.cuda.empty_cache()
    df,a,c=tables(scores,args.alpha)
    df.to_csv(out/'all_head_statistics.csv',index=False)
    a.to_csv(out/'adjunct_conjunction_tests.csv',index=False)
    c.to_csv(out/'complex_np_tests.csv',index=False)
    a[a.significant].sort_values('p_holm_primary').to_csv(out/'significant_both_adjuncts.csv',index=False)
    c[c.significant].sort_values('p_holm_primary').to_csv(out/'significant_complex_np.csv',index=False)
    plot_all(df,a,c,out)
    (out/'metadata.json').write_text(json.dumps(dict(models=metadata,settings=vars(args),input_sha256=hashes,
        versions=dict(torch=str(torch.__version__),transformers=transformers.__version__,scipy=scipy.__version__,numpy=np.__version__),
        attention='sum of post-softmax attention from final period to inserted filler subtokens; BOS context, no EOS; float32 eager eval',
        stats='one-sided paired t-tests; conjunction max(p_adjunct,p_fronted); Holm across conjunction and complex NP claims, all heads and models; constant differences p=1',
        primary_family_size=len(a)+len(c),indexing='zero-based',npz_axes=['pair','label (good,bad)','layer','head']),indent=2),encoding='utf-8')
    for name in MODELS:
        print('{}: {} significant in both adjuncts; {} significant complex NP'.format(name,
              int(a[a.model==name].significant.sum()),int(c[c.model==name].significant.sum())))
    print('Saved results to '+str(out))

if __name__=='__main__':
    main()
