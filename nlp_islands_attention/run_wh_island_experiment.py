#!/usr/bin/env python3
"""BLiMP wh-island SLOR + bidirectional period-to-target attention.
Run alongside slor.py and analyze.py in the existing HPC project (Python 3.8+).
Prepare uses the one-prefix fields to recover the matrix predicate; no LM inference.
"""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import platform
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABELS = ('good', 'bad')
MODELS = {'gpt2-small': 'openai-community/gpt2',
          'gpt2-medium': 'openai-community/gpt2-medium',
          'pythia-410m': 'EleutherAI/pythia-410m'}
DIRECTIONS = ('good_gt_bad', 'bad_gt_good')

def load_pairs(path):
    """Accept BLiMP JSONL (or a JSON array), without changing any sentences."""
    raw = Path(path).read_text(encoding='utf-8-sig')
    if raw.lstrip().startswith('['):
        rows = json.loads(raw)
    else:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not isinstance(rows, list) or len(rows) < 2:
        raise ValueError('Expected at least two BLiMP sentence pairs')
    seen = set()
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict) or 'pairID' not in row or row['pairID'] is None:
            raise ValueError(f'Entry {i}: missing pairID')
        pair_id = str(row['pairID'])
        if not pair_id.strip() or pair_id in seen:
            raise ValueError(f'Entry {i}: empty or duplicate pairID {pair_id!r}')
        seen.add(pair_id)
        for label in LABELS:
            s = row.get('sentence_' + label)
            if not isinstance(s, str) or not s.strip():
                raise ValueError(f'Pair {pair_id}: invalid sentence_{label}')
    return rows


# Exact matrix verb inventory observed in the supplied BLiMP file.
MATRIX_FORMS = set('conceal concealed concealing discover discovered discovering forget forgetting forgotten investigate investigated investigating know known learn learned learning realize realized realizing remember remembered remembering reveal revealed revealing'.split())
PHRASAL = {'find out', 'found out', 'finding out', 'figure out', 'figured out', 'figuring out'}
AUX = set("had has was is could can might did will have does would should are were do hadn't weren't aren't hasn't wasn't haven't isn't couldn't won't can't shouldn't didn't wouldn't don't doesn't".split())
BASE = {'conceal': ('conceals','concealed'), 'discover': ('discovers','discovered'),
        'forget': ('forgets','forgot'), 'investigate': ('investigates','investigated'),
        'know': ('knows','knew'), 'learn': ('learns','learned'),
        'realize': ('realizes','realized'), 'remember': ('remembers','remembered'),
        'reveal': ('reveals','revealed'), 'find': ('finds','found'), 'figure': ('figures','figured')}


def declarative_pair(row):
    g, b = (row['sentence_'+label] for label in LABELS)
    prefix = row['one_prefix_prefix']
    p = prefix.split()
    if len(p)<4 or p[0] not in ('Who','What') or p[1] not in AUX:
        raise ValueError('Unexpected matrix wh-word or auxiliary')
    if not g.endswith('?') or not b.endswith('?'):
        raise ValueError('Expected question punctuation')
    gw,bw = g[:-1].split(), b[:-1].split()
    i=len(p)
    if (gw[:i]!=p or bw[:i]!=p or len(gw)<=i+1 or len(bw)<=i+1 or
            gw[i]!=row['one_prefix_word_good'] or bw[i]!=row['one_prefix_word_bad'] or
            gw[i] not in ('he','she','they','it') or bw[i] not in ('who','what') or gw[i+1:]!=bw[i+1:]):
        raise ValueError('One-prefix metadata does not identify the embedded subject contrast')
    if ' '.join(p[-2:]) in PHRASAL:
        verb=p[-2:]; subject=p[2:-2]
    elif p[-1] in MATRIX_FORMS:
        verb=p[-1:]; subject=p[2:-1]
    else:
        raise ValueError('Unrecognized matrix predicate: '+prefix)
    if not subject:
        raise ValueError('Missing matrix subject')
    aux=p[1]
    if aux in ('do','does','did'):
        if verb[0] not in BASE:
            raise ValueError('Unrecognized do-support verb: '+verb[0])
        inflected=verb[0] if aux=='do' else BASE[verb[0]][0 if aux=='does' else 1]
        matrix=subject+[inflected]+verb[1:]
    else:
        matrix=subject+[aux]+verb
    filler='Bob' if p[0]=='Who' else 'something'
    def make(tokens):
        text=' '.join(matrix+tokens[i:]+[filler])
        return text[0].upper()+text[1:]+'.'
    good,bad=make(gw),make(bw)
    # The embedded subject is the only differing word; final filler position is fixed.
    a,z=good.split(),bad.split()
    if len(a)!=len(z) or sum(x!=y for x,y in zip(a,z))!=1:
        raise ValueError('Declarative pair does not have exactly one differing word')
    result=dict(row, sentence_good=good, sentence_bad=bad,
                source_sentence_good=g,source_sentence_bad=b,gap_filler=filler,
                sentence_type='declarative',
                label_note='Source BLiMP labels, not new acceptability judgments',
                filler_already_present=bool(re.search(r'(?<!\w)'+re.escape(filler)+r'(?!\w)',g,re.I) or
                                            re.search(r'(?<!\w)'+re.escape(filler)+r'(?!\w)',b,re.I)))
    # Prefix-test fields describe source questions, not transformed declaratives.
    for key in ('one_prefix_prefix','one_prefix_word_good','one_prefix_word_bad','one_prefix_method','simple_LM_method','two_prefix_method','lexically_identical'):
        if key in result:
            result['source_'+key]=result.pop(key)
    for label in LABELS:
        start,end=locate_target(result['sentence_'+label],filler,'wh_island',label)
        result['target_char_span_'+label]=[start,end]
    return result


def locate_target(sentence, filler, dataset=None, label=None):
    # Every gap is sentence-final; earlier occurrences are never counted.
    suffix=' '+filler+'.'
    if filler not in ('Bob','something') or not sentence.endswith(suffix):
        raise ValueError('Expected inserted final filler followed by a period: '+sentence)
    return len(sentence)-len(filler)-1,len(sentence)-1


def write_jsonl(path, rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False)+'\n')

def score_slor(args, rows, out):
    import numpy as np
    import pandas as pd
    from slor import Unigram, CausalScorer
    from analyze import atomic_csv, make_items, sha256
    if args.unigram_counts:
        saved = json.loads(Path(args.unigram_counts).read_text(encoding='utf-8'))
        if args.alpha is not None and args.alpha != saved['alpha']:
            raise ValueError('--alpha conflicts with the saved unigram counts')
        unigram = Unigram(saved['counts'], saved['alpha'])
        corpus = str(args.unigram_counts)
    else:
        unigram = Unigram.from_corpus(args.unigram_corpus, 1.0 if args.alpha is None else args.alpha)
        corpus = str(args.unigram_corpus or 'NLTK Brown')
    items = make_items({'original': rows}, unigram)
    counts_path = out / 'unigram_counts.json'
    counts_path.write_text(json.dumps({'alpha': unigram.alpha, 'counts': dict(unigram.counts)},
                                      sort_keys=True) + '\n', encoding='utf-8')
    settings = dict(input_sha256=sha256(args.input), unigram_counts_sha256=sha256(counts_path),
                    corpus=corpus, alpha=unigram.alpha, n_pairs=len(rows), dtype=args.dtype,
                    bos='model BOS or EOS fallback', score_eos=False,
                    punctuation_in_lm=True, punctuation_in_unigram=False,
                    versions={p: importlib.metadata.version(p) for p in
                              ['torch', 'transformers', 'numpy', 'scipy', 'pandas', 'nltk']},
                    python=platform.python_version(), dataset='wh_island')
    unique = list(dict.fromkeys(item['sentence'] for item in items))
    for name in args.models:
        print(f'Scoring {name}: {len(items)} sentences', flush=True)
        scorer = CausalScorer(name, args.device, args.dtype, args.local_files_only, args.revision)
        # Materialize generator first; compatible with Python < 3.10.
        values = list(scorer.score(unique, args.batch_size))
        if len(values) != len(unique):
            raise ValueError(f'{name}: expected {len(unique)} scores, got {len(values)}')
        scores = dict(zip(unique, values))
        records = []
        for item in items:
            logp, tokens = scores[item['sentence']]
            records.append({**item, 'model': name, 'model_id': scorer.model_id,
                            'model_revision': scorer.revision, 'lm_logprob': logp,
                            'lm_token_count': tokens,
                            'slor': (logp - item['unigram_logprob']) / item['word_count']})
        if not np.isfinite([r['slor'] for r in records]).all():
            raise ValueError(f'Nonfinite scores for {name}')
        atomic_csv(pd.DataFrame(records), out / f'scores_{name}.csv')
        (out / f'metadata_{name}.json').write_text(json.dumps({**settings,
            'model_id': scorer.model_id, 'model_revision': scorer.revision,
            'device': str(scorer.device), 'batch_size': args.batch_size}, indent=2) + '\n', encoding='utf-8')
        del scorer
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f'Completed {name}', flush=True)


def summarize(scores, models, pair_ids):
    import numpy as np
    import pandas as pd
    from analyze import mean_ci, paired_stats, holm
    if scores.duplicated(['model', 'condition', 'pairID', 'label']).any():
        raise ValueError('Duplicate score keys')
    if not np.isfinite(scores['slor']).all():
        raise ValueError('Nonfinite SLORs')
    if set(scores.model) != set(models) or set(scores.condition) != {'original'}:
        raise ValueError('Unexpected models or conditions')
    means, tests = [], []
    for name in models:
        wide = scores[scores.model == name].pivot(index='pairID', columns='label', values='slor')
        if set(wide.columns) != set(LABELS) or wide.isna().any().any() or set(wide.index) != pair_ids:
            raise ValueError(f'Incomplete or unexpected pairs for {name}')
        for label in LABELS:
            mean, sd, sem, lo, hi = mean_ci(wide[label])
            means.append(dict(model=name, condition='original', label=label, n=len(wide),
                              mean_slor=mean, sd=sd, sem=sem, ci95_low=lo, ci95_high=hi))
        tests.append(dict(model=name, condition='original', **paired_stats(wide['good'] - wide['bad'])))
    tests = pd.DataFrame(tests)
    tests['p_holm'] = holm(tests['p_raw'])
    tests['significant_holm_0.05'] = tests['p_holm'] < .05
    return pd.DataFrame(means), tests


def plot_results(means, tests, models, out):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(8, 5))
    for j, (label, color) in enumerate(zip(LABELS, ('#377eb8', '#e17c36'))):
        d = means[means.label == label].set_index('model').loc[models]
        ax.bar(x + (j-.5)*.36, d.mean_slor, width=.36,
               yerr=d.ci95_high-d.mean_slor, capsize=4, label=label.capitalize(), color=color)
    ax.axhline(0, color='0.4', linewidth=.8)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel('Mean SLOR (natural log / word)')
    ax.set_title('BLiMP wh-island questions')
    ax.legend(frameon=False)
    fig.text(.5, .015, 'Error bars: 95% t confidence intervals for each mean (not paired differences).',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'slor_original.{ext}', dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    d = tests.set_index('model').loc[models]
    ax.errorbar(x, d.mean_difference, yerr=d.difference_ci95_high-d.mean_difference,
                fmt='o', capsize=4, color='#377eb8')
    ax.axhline(0, color='0.4', linestyle='--')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel('Mean paired SLOR difference (good − bad)')
    ax.set_title('Wh-island preference')
    fig.text(.5, .015, 'Error bars: 95% unadjusted paired t confidence intervals.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'paired_differences.{ext}', dpi=200)
    plt.close(fig)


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


def score_attention_dataset(model, tokenizer, rows, dataset, batch_size, device, audit):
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
                                  target_token_count=len(keys),target_token_ids=json.dumps([seq[k] for k in keys]),
                                  period_token_id=seq[q],distance_from_last_target_token=q-max(keys),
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


def head_tests(arr):
    """Two opposite one-sided paired t-tests; same conservative constant policy as earlier analysis."""
    import numpy as np
    from scipy import stats
    d = arr[:, 0] - arr[:, 1]
    n = len(d)
    mean = d.mean(axis=0)
    sd = d.std(axis=0, ddof=1)
    se = sd / np.sqrt(n)
    constant = np.all(d == d[0], axis=0) | (se == 0)
    t = np.divide(mean, se, out=np.zeros_like(mean), where=~constant)
    pg = np.where(constant, 1., stats.t.sf(t, n-1))
    pb = np.where(constant, 1., stats.t.cdf(t, n-1))
    half = stats.t.ppf(.975, n-1) * se
    return dict(mean_good=arr[:, 0].mean(0), mean_bad=arr[:, 1].mean(0),
                mean_difference_good_minus_bad=mean, sd_difference=sd,
                t_good_minus_bad=t, p_raw_good_gt_bad=pg, p_raw_bad_gt_good=pb,
                ci95_low_good_minus_bad=mean-half, ci95_high_good_minus_bad=mean+half,
                cohens_dz_good_minus_bad=np.divide(mean, sd, out=np.full_like(mean, np.nan), where=~constant),
                constant_difference=constant)


def holm(p):
    import numpy as np
    p = np.asarray(p, dtype=float)
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError('Invalid p-values')
    order = np.argsort(p)
    out = np.empty_like(p)
    out[order] = np.minimum(1., np.maximum.accumulate(p[order] * (len(p)-np.arange(len(p)))))
    return out


def audit_positions(audit):
    """Check relative and absolute positions; never silently filter by position."""
    import pandas as pd
    df=pd.DataFrame(audit)
    fields=['text_token_count','period_token_index','target_token_indices',
            'target_token_ids','period_token_id','distance_from_last_target_token']
    g=df[df.label=='good'].set_index('pairID'); b=df[df.label=='bad'].set_index('pairID')
    if not g.index.equals(b.index):
        raise ValueError('Attention audit pair order mismatch')
    result=pd.DataFrame(index=g.index)
    for field in fields:
        result[field+'_good']=g[field]; result[field+'_bad']=b[field]
        result[field+'_match']=g[field]==b[field]
    result['exact_position_match']=result[[f+'_match' for f in fields]].all(axis=1)
    return result.reset_index()


def load_saved_attention(path, expected_ids):
    import numpy as np
    with np.load(path,allow_pickle=False) as z:
        arr=z['attention']; ids=z['pair_ids'].astype(str)
        if list(ids)!=expected_ids or list(z['labels'].astype(str))!=list(LABELS):
            raise ValueError('Saved array pair IDs or labels do not match: '+str(path))
        if (arr.ndim!=4 or arr.shape[:2]!=(len(ids),2) or not np.isfinite(arr).all() or
                arr.min() < -1e-6 or arr.max()>1+1e-6 or
                not np.array_equal(z['layer_indices'],np.arange(arr.shape[2])) or
                not np.array_equal(z['head_indices'],np.arange(arr.shape[3]))):
            raise ValueError('Invalid attention array: '+str(path))
        return arr


def attention_statistics(scores, alpha):
    import numpy as np
    import pandas as pd
    rows=[]
    for model,arr in scores.items():
        r=head_tests(arr.astype(np.float64))
        for l,h in np.ndindex(arr.shape[2:]):
            row=dict(model=model,dataset='wh_island',layer=l,head=h,n=len(arr),df=len(arr)-1)
            row.update({k:v[l,h].item() for k,v in r.items()})
            rows.append(row)
    df=pd.DataFrame(rows)
    # One family, all selected models, every head and both directional tests.
    raw=df[['p_raw_'+d for d in DIRECTIONS]].to_numpy()
    adj=holm(raw.ravel()).reshape(raw.shape)
    for i,direction in enumerate(DIRECTIONS):
        sign=1 if i==0 else -1
        df['p_holm_'+direction]=adj[:,i]
        df['significant_'+direction]=(adj[:,i]<=alpha)&(sign*df.mean_difference_good_minus_bad>0)
    return df


def plot_attention(df, scores, out, alpha):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    colors={'good_gt_bad':'#238443','bad_gt_good':'#9b3a6c'}
    grey='#eeeeee'
    def axes_grid(ax, dims):
        ax.set_xlabel('Head (0-based)'); ax.set_ylabel('Layer (0-based)')
        ax.set_xticks(np.arange(dims[1])); ax.set_yticks(np.arange(dims[0]))
        ax.tick_params(labelsize=7,length=0)
        ax.set_xticks(np.arange(-.5,dims[1],1),minor=True)
        ax.set_yticks(np.arange(-.5,dims[0],1),minor=True)
        ax.grid(which='minor',color='white',linewidth=.35)
        ax.tick_params(which='minor',bottom=False,left=False)
    def save(fig,stem):
        for ext in ('png','pdf'):
            fig.savefig(out/(stem+'.'+ext),dpi=200,bbox_inches='tight')
        plt.close(fig)
    def matrix(model,col):
        dims=scores[model].shape[2:]
        sub=df[df.model==model].sort_values(['layer','head'])
        return sub[col].to_numpy().reshape(dims)
    def binary(ax,m, direction):
        mask=matrix(m,'significant_'+direction)
        cmap=ListedColormap([grey,colors[direction]])
        ax.imshow(mask.astype(int),origin='lower',interpolation='nearest',aspect='equal',cmap=cmap,
                  norm=BoundaryNorm([-.5,.5,1.5],2))
        axes_grid(ax,mask.shape)
        ax.set_title('{} | {}/{} heads (n={})'.format(m,mask.sum(),mask.size,len(scores[m])),fontsize=10)
    for m,arr in scores.items():
        g,b=matrix(m,'mean_good')*100,matrix(m,'mean_bad')*100
        diff=g-b
        vmax=max(g.max(),b.max(),1e-8); dmax=max(abs(diff).max(),1e-8)
        fig,axs=plt.subplots(1,3,figsize=(14,7),constrained_layout=True)
        for j,(v,title) in enumerate([(g,'Good mean'),(b,'Bad mean'),(diff,'Good − bad')]):
            ax=axs[j]; im=ax.imshow(v,origin='lower',aspect='equal',interpolation='nearest',
                cmap='viridis' if j<2 else 'RdBu_r',vmin=0 if j<2 else -dmax,vmax=vmax if j<2 else dmax)
            axes_grid(ax,v.shape); ax.set_title(title)
            fig.colorbar(im,ax=ax,shrink=.75,label='Attention (%)' if j<2 else 'Percentage points')
            if j==2:
                for direction in DIRECTIONS:
                    l,h=np.where(matrix(m,'significant_'+direction))
                    ax.scatter(h,l,s=22,facecolors='none',edgecolors='black',marker='o' if direction=='good_gt_bad' else 's',linewidths=.8)
        fig.suptitle(m+' | wh-island declaratives (circles: good > bad; squares: bad > good)')
        save(fig,'attention_heatmaps_'+m)
        fig,axs=plt.subplots(1,2,figsize=(10,7),constrained_layout=True)
        for ax,d in zip(axs,DIRECTIONS):
            binary(ax,m,d); ax.set_title(('Good > bad' if d==DIRECTIONS[0] else 'Bad > good')+' | '+str(matrix(m,'significant_'+d).sum())+' heads')
        fig.suptitle(m+' | Holm-adjusted p ≤ '+str(alpha))
        save(fig,'significant_heads_'+m)
    for d in DIRECTIONS:
        fig,axs=plt.subplots(1,len(scores),figsize=(5*len(scores),7),squeeze=False)
        for ax,m in zip(axs[0],scores):
            binary(ax,m,d)
        label='Good > bad' if d==DIRECTIONS[0] else 'Bad > good'
        fig.suptitle('Wh islands | '+label+' | Holm-adjusted p ≤ '+str(alpha))
        fig.legend(handles=[Patch(facecolor=colors[d],label='Significant'),Patch(facecolor=grey,label='Not significant')],
                   loc='lower center',ncol=2,frameon=False)
        fig.tight_layout(rect=(0,.07,1,.94))
        save(fig,'significant_'+d+'_all_models')


def run_attention(args, rows, out):
    import numpy as np
    import pandas as pd
    expected=[str(r['pairID']) for r in rows]
    scores={}; meta={}; position_summary={}
    if args.stage!='attention-stats':
        import torch
        import transformers
        from transformers import AutoTokenizer, AutoModelForCausalLM
        device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
        if device.type=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; request GPU or use --device cpu')
        for m in args.models:
            print('Loading attention model '+m,flush=True)
            kwargs=dict(revision=args.revision,local_files_only=args.local_files_only)
            tok=AutoTokenizer.from_pretrained(MODELS[m],use_fast=True,**kwargs)
            if not tok.is_fast:
                raise RuntimeError('Fast tokenizer required for offsets')
            model=AutoModelForCausalLM.from_pretrained(MODELS[m],torch_dtype=torch.float32,
                    attn_implementation='eager',use_safetensors=True,**kwargs)
            model.to(device).eval()
            audit=[]
            arr=score_attention_dataset(model,tok,rows,'wh_island',args.attention_batch_size,device,audit)
            scores[m]=arr
            np.savez_compressed(out/('attention_'+m+'_wh_island.npz'),attention=arr,
                                pair_ids=np.array(expected),labels=np.array(LABELS),
                                layer_indices=np.arange(arr.shape[2]),head_indices=np.arange(arr.shape[3]))
            pd.DataFrame(audit).to_csv(out/('token_audit_'+m+'.csv'),index=False)
            pos=audit_positions(audit)
            pos.to_csv(out/('position_audit_'+m+'.csv'),index=False)
            position_summary[m]=dict(n=len(pos),exact_position_matches=int(pos.exact_position_match.sum()),
                                    distance_matches=int(pos.distance_from_last_target_token_match.sum()))
            meta[m]=dict(checkpoint=MODELS[m],revision=getattr(model.config,'_commit_hash',None),
                         layers=arr.shape[2],heads=arr.shape[3],bos_token_id=tok.bos_token_id,
                         eos_token_id=tok.eos_token_id)
            del model,tok
            gc.collect()
            if device.type=='cuda': torch.cuda.empty_cache()
        (out/'inference_metadata.json').write_text(json.dumps(dict(models=meta,position_summary=position_summary,
             versions=dict(torch=str(torch.__version__),transformers=transformers.__version__),
             dataset_sha256=hashlib.sha256((out.parent/'wh_island_declarative.jsonl').read_bytes()).hexdigest(),
             attention='FP32 eager; BOS context, no EOS; final period query, sum over filler subtokens'),indent=2))
    else:
        for m in args.models:
            scores[m]=load_saved_attention(out/('attention_'+m+'_wh_island.npz'),expected)
    df=attention_statistics(scores,args.attention_alpha)
    df.to_csv(out/'all_head_statistics.csv',index=False)
    for d in DIRECTIONS:
        df[df['significant_'+d]].sort_values('p_holm_'+d).to_csv(out/('significant_'+d+'.csv'),index=False)
    counts=[]
    for m,sub in df.groupby('model',sort=False):
        counts.append(dict(model=m,n_pairs=int(sub.n.iloc[0]),total_heads=len(sub),
                           good_gt_bad=int(sub.significant_good_gt_bad.sum()),bad_gt_good=int(sub.significant_bad_gt_good.sum())))
    pd.DataFrame(counts).to_csv(out/'head_counts.csv',index=False)
    (out/'statistics_metadata.json').write_text(json.dumps(dict(alpha=args.attention_alpha,
        correction='Holm across all models, heads, both directions',family_size=2*len(df),
        constant_difference_policy='p=1',indexing='zero-based',axes=['pair','good/bad','layer','head']),indent=2))
    plot_attention(df,scores,out,args.attention_alpha)
    print(pd.DataFrame(counts).to_string(index=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'data'/'wh_island.jsonl')
    p.add_argument('--output-dir',type=Path,default=ROOT/'wh_island_results')
    p.add_argument('--stage',choices=['all','prepare','slor','attention','attention-stats'],default='all')
    p.add_argument('--models',nargs='+',choices=list(MODELS),default=list(MODELS))
    p.add_argument('--device',default='cuda')
    p.add_argument('--local-files-only',action='store_true')
    p.add_argument('--revision',default='main')
    p.add_argument('--dtype',choices=['float32','float16','bfloat16'],default='float32',help='SLOR only; attention always FP32')
    p.add_argument('--batch-size',type=int,default=16,help='SLOR batch size')
    p.add_argument('--attention-batch-size',type=int,default=8)
    p.add_argument('--limit',type=int)
    source=p.add_mutually_exclusive_group()
    source.add_argument('--unigram-corpus')
    source.add_argument('--unigram-counts',help='Reuse previous SLOR unigram_counts.json; defaults to results/unigram_counts.json if present, otherwise Brown')
    p.add_argument('--alpha',type=float,help='Unigram smoothing, defaults to saved alpha or 1')
    p.add_argument('--attention-alpha',type=float,default=.05)
    args=p.parse_args()
    if len(set(args.models))!=len(args.models) or args.batch_size<1 or args.attention_batch_size<1 or not 0<args.attention_alpha<1:
        p.error('Require distinct models, positive batch sizes and 0 < attention alpha < 1')
    source_rows=load_pairs(args.input)
    decl=[]
    for r in source_rows:
        try: decl.append(declarative_pair(r))
        except ValueError as e: raise ValueError('Pair {}: {}'.format(r['pairID'],e)) from e
    if args.limit is not None and not 2<=args.limit<=len(source_rows):
        p.error('--limit must be between 2 and dataset size')
    rows=source_rows[:args.limit]; decl=decl[:args.limit]
    out=args.output_dir
    # Do not write into a directory containing earlier unrelated experimental results.
    if any((out/x).exists() for x in ('adjunct_island_fronted.json','complex_np_tests.csv','finite_adjunct_questions.jsonl','fronting_interaction_tests.csv')):
        p.error('Use a dedicated wh-island output directory')
    out.mkdir(parents=True,exist_ok=True)
    if args.stage=='attention-stats':
        saved=load_pairs(out/'wh_island_declarative.jsonl')
        if saved!=decl:
            p.error('Saved declaratives differ from selected inputs; use the original input and --limit')
        metadata=json.loads((out/'attention'/'inference_metadata.json').read_text())
        if metadata['dataset_sha256']!=hashlib.sha256((out/'wh_island_declarative.jsonl').read_bytes()).hexdigest():
            p.error('Saved declaratives differ from the attention inference metadata')
    else:
        # Prevent a smoke test or changed source from silently replacing the dataset behind prior arrays.
        existing=out/'wh_island_declarative.jsonl'
        if existing.exists() and load_pairs(existing)!=decl:
            p.error('Output directory already contains a different selection of pairs; choose another --output-dir')
        write_jsonl(existing,decl)
        write_jsonl(out/'wh_island_questions.jsonl',rows)
    print('Validated {} source pairs; selected {} pairs ({} Who, {} What)'.format(len(source_rows),len(rows),sum(r['gap_filler']=='Bob' for r in decl),sum(r['gap_filler']=='something' for r in decl)),flush=True)
    if args.stage in ('all','slor'):
        import pandas as pd
        from analyze import atomic_csv
        if args.unigram_counts is None and args.unigram_corpus is None and (ROOT/'results'/'unigram_counts.json').is_file():
            args.unigram_counts=str(ROOT/'results'/'unigram_counts.json')
        dest=out/'slor'; dest.mkdir(exist_ok=True)
        score_slor(args,rows,dest)
        scores=pd.concat([pd.read_csv(dest/('scores_'+m+'.csv'),dtype={'pairID':str},keep_default_na=False) for m in args.models],ignore_index=True)
        means,tests=summarize(scores,args.models,{str(r['pairID']) for r in rows})
        for name,df in [('sentence_scores',scores),('summary_means',means),('paired_tests',tests)]:
            atomic_csv(df,dest/(name+'.csv'))
        plot_results(means,tests,args.models,dest)
        print(tests.to_string(index=False),flush=True)
    if args.stage in ('all','attention','attention-stats'):
        dest=out/'attention'; dest.mkdir(exist_ok=True)
        run_attention(args,decl,dest)
    print('Saved to '+str(out),flush=True)

if __name__=='__main__':
    main()
