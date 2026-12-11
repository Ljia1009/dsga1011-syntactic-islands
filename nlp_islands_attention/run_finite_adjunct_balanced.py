#!/usr/bin/env python3
"""Position-matched finite adjunct experiment. Run in the original HPC project.
Stages: prepare (tokenizers only), slor, attention, all (default).
Selection is based ONLY on tokenizer positions, never on model scores.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path

from make_finite_adjuncts_balanced import read_jsonl, write_jsonl
from analyze_declarative_attention import token_positions, extract_batch, head_stats, holm, MODELS, LABELS


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def get_encoding(tok, text, span=None):
    enc=tok(text,add_special_tokens=False,return_offsets_mapping=True,truncation=False)
    ids=list(enc['input_ids']); offsets=enc['offset_mapping']
    if span is None:
        # Explicitly require standalone final question mark as well.
        if not text.endswith('?') or text[slice(*offsets[-1])].strip()!='?':
            raise ValueError('Question mark not a standalone final token')
        return ids
    if text[span[0]:span[1]] == '' or span[1]!=len(text)-1:
        raise ValueError('Invalid sentence-final target span')
    q,keys=token_positions(text,offsets,span)
    return ids,q,keys


def alignment(tok, variant):
    qrow,drow=variant['question'],variant['declarative']
    qids=[get_encoding(tok,qrow['sentence_'+l]) for l in LABELS]
    d=[]
    for l in LABELS:
        text=drow['sentence_'+l]; span=drow['target_span_'+l]
        if text[span[0]:span[1]]!=drow['gap_filler']:
            raise ValueError('Target span mismatch')
        d.append(get_encoding(tok,text,span))
    (gi,gq,gk),(bi,bq,bk)=d
    # Zero-based text indices, before BOS. The same single BOS is prepended during inference.
    ok=(len(qids[0])==len(qids[1]) and len(gi)==len(bi) and gq==bq and gk==bk
        and [gi[k] for k in gk]==[bi[k] for k in bk] and gi[gq]==bi[bq])
    # Record both absolute position and relative query-key distances.
    detail=dict(question_tokens_good=len(qids[0]),question_tokens_bad=len(qids[1]),
                declarative_tokens_good=len(gi),declarative_tokens_bad=len(bi),
                period_index_good=gq,period_index_bad=bq,
                target_indices_good=json.dumps(gk),target_indices_bad=json.dumps(bk),
                target_ids_good=json.dumps([gi[k] for k in gk]),target_ids_bad=json.dumps([bi[k] for k in bk]),
                distance_good=gq-max(gk),distance_bad=bq-max(bk),matched=bool(ok))
    return ok,detail


def prepare(args,out):
    import pandas as pd
    from transformers import AutoTokenizer
    tok={name:AutoTokenizer.from_pretrained(checkpoint,use_fast=True,local_files_only=args.local_files_only,revision=args.revision)
         for name,checkpoint in MODELS.items()}
    if not all(t.is_fast for t in tok.values()): raise RuntimeError('Fast tokenizers required')
    groups=read_jsonl(args.candidates)
    if len({str(g['pairID']) for g in groups})!=len(groups): raise ValueError('Duplicate candidate pairIDs')
    selected=[];audit=[];exclusions=[]
    for group in groups:
        pid=str(group['pairID']); variants=group['variants']; first=variants[0]['question']
        if first['communication_predicate']=='let_know' and not args.include_let_know:
            exclusions.append(dict(pairID=pid,reason='multiword_matrix_predicate'));continue
        if args.who_only and first['wh_word']!='Who':
            exclusions.append(dict(pairID=pid,reason='what_filtered'));continue
        chosen=None
        for v in variants:
            details=[]; all_match=True
            for name,t in tok.items():
                try: ok,detail=alignment(t,v)
                except ValueError as exc: ok,detail=False,dict(matched=False,error=str(exc))
                all_match &= ok
                details.append(dict(pairID=pid,model=name,communication_predicate=v['question']['communication_predicate'],**detail))
            for detail in details: detail['all_models_match']=bool(all_match)
            audit.extend(details)
            if all_match and chosen is None:
                chosen=v
                for detail in details: detail['first_matching_variant']=True
        if chosen is None: exclusions.append(dict(pairID=pid,reason='no_common_token_position_match'))
        else: selected.append(chosen)
    if args.limit is not None:
        if not 2<=args.limit<=len(selected): raise ValueError('--limit must be 2..number of matched pairs')
        for v in selected[args.limit:]: exclusions.append(dict(pairID=v['question']['pairID'],reason='smoke_test_limit'))
        selected=selected[:args.limit]
    if len(selected)<2: raise ValueError('Fewer than two matched pairs')
    q=[v['question'] for v in selected];d=[v['declarative'] for v in selected]
    chosen_map={str(r['pairID']):r['communication_predicate'] for r in q}
    for r in audit: r['selected_for_run']=chosen_map.get(r['pairID'])==r['communication_predicate']
    qp=out/'finite_adjunct_questions.jsonl'; dp=out/'finite_adjunct_declaratives.jsonl'
    # Protect prior model outputs from a changed cache/tokenizer selection.
    if (out/'slor').exists() or (out/'attention').exists():
        for path,rows in ((qp,q),(dp,d)):
            if not path.is_file() or read_jsonl(path)!=rows:
                raise RuntimeError('Matched dataset differs from prior results; use a fresh output directory')
    pd.DataFrame(audit).to_csv(out/'position_matching_audit.csv',index=False)
    pd.DataFrame(exclusions,columns=['pairID','reason']).to_csv(out/'matching_exclusions.csv',index=False)
    write_jsonl(qp,q);write_jsonl(dp,d)
    summary=dict(n_candidates=len(groups),n_selected=len(q),include_let_know=args.include_let_know,who_only=args.who_only,
                 limit=args.limit,models=MODELS,revision=args.revision,candidate_sha256=sha(args.candidates),
                 question_sha256=sha(qp),declarative_sha256=sha(dp),
                 predicate_counts=pd.Series([r['communication_predicate'] for r in q]).value_counts().to_dict(),
                 marker_counts=pd.Series([r['finite_adjunct_marker'] for r in q]).value_counts().to_dict(),
                 without_replacement_counts=pd.Series([r['finite_adjunct_marker'] for r in q if r['original_adjunct_marker']=='without'],dtype=str).value_counts().to_dict(),
                 exclusions=pd.Series([r['reason'] for r in exclusions],dtype=str).value_counts().to_dict(),
                 indexing='position audit excludes BOS; scoring adds one BOS; all head/layer indices zero-based')
    (out/'matching_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)
    return selected,tok


def run_slor(args,out,selected):
    import numpy as np
    import pandas as pd
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from slor import CausalScorer,Unigram
    from analyze import make_items,atomic_csv,mean_ci,paired_stats
    dest=out/'slor';dest.mkdir(exist_ok=True)
    if args.unigram_counts:
        saved=json.loads(Path(args.unigram_counts).read_text()); uni=Unigram(saved['counts'],saved['alpha'])
        baseline=str(args.unigram_counts)
    else:
        uni=Unigram.from_corpus(args.unigram_corpus,1.0);baseline=args.unigram_corpus or 'NLTK Brown'
    (dest/'unigram_counts.json').write_text(json.dumps({'alpha':uni.alpha,'counts':dict(uni.counts)},sort_keys=True)+'\n')
    rows=[v['question'] for v in selected]; items=make_items({'finite_adjunct':rows},uni)
    unique=list(dict.fromkeys(i['sentence'] for i in items)); all_scores=[]; meta={}
    for name in MODELS:
        print('SLOR: '+name,flush=True)
        scorer=CausalScorer(name,args.device,'float32',args.local_files_only,args.revision)
        if not all(alignment(scorer.tokenizer,v)[0] for v in selected):
            raise RuntimeError('SLOR tokenizer disagrees with position matching')
        vals=list(scorer.score(unique,args.slor_batch_size))
        if len(vals)!=len(unique): raise RuntimeError('Scoring returned incorrect number of values')
        lookup=dict(zip(unique,vals)); records=[]
        for item in items:
            lp,nt=lookup[item['sentence']]
            records.append(dict(item,model=name,model_id=scorer.model_id,model_revision=scorer.revision,
                                lm_logprob=lp,lm_token_count=nt,slor=(lp-item['unigram_logprob'])/item['word_count']))
        df=pd.DataFrame(records)
        if not np.isfinite(df.slor).all(): raise RuntimeError('Nonfinite SLOR')
        atomic_csv(df,dest/('scores_'+name+'.csv'));all_scores.append(df)
        meta[name]=dict(checkpoint=scorer.model_id,revision=scorer.revision)
        del scorer;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    scores=pd.concat(all_scores,ignore_index=True);means=[];tests=[]
    for name in MODELS:
        wide=scores[scores.model==name].pivot(index='pairID',columns='label',values='slor')
        if set(wide.index)!={str(r['pairID']) for r in rows} or wide.isna().any().any(): raise RuntimeError('Incomplete SLOR pairs')
        for l in LABELS:
            mean,sd,sem,lo,hi=mean_ci(wide[l]);means.append(dict(model=name,label=l,n=len(wide),mean_slor=mean,sd=sd,sem=sem,ci95_low=lo,ci95_high=hi))
        tests.append(dict(model=name,**paired_stats(wide.good-wide.bad)))
    means=pd.DataFrame(means);tests=pd.DataFrame(tests);tests['p_holm']=holm(tests.p_raw.to_numpy());tests['significant_holm_0.05']=tests.p_holm<=.05
    for filename,df in [('sentence_scores',scores),('summary_means',means),('paired_tests',tests)]:atomic_csv(df,dest/(filename+'.csv'))
    x=np.arange(len(MODELS)); names=list(MODELS)
    fig,ax=plt.subplots(figsize=(8,5))
    for j,l in enumerate(LABELS):
        sub=means[means.label==l].set_index('model').loc[names]
        ax.bar(x+(j-.5)*.36,sub.mean_slor,.36,yerr=sub.ci95_high-sub.mean_slor,capsize=4,label=l.capitalize())
    ax.set_xticks(x);ax.set_xticklabels(names);ax.set_ylabel('Mean SLOR (nats / word)');ax.set_title('Position-matched finite adjunct vs. complement questions');ax.legend();ax.axhline(0,color='0.4',lw=.8)
    fig.text(.5,.02,'Error bars: 95% t confidence intervals for individual means.',ha='center',fontsize=9);fig.tight_layout(rect=(0,.05,1,1))
    for ext in ('png','pdf'):fig.savefig(dest/('slor_good_bad.'+ext),dpi=200)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5));t=tests.set_index('model').loc[names]
    ax.errorbar(x,t.mean_difference,yerr=t.difference_ci95_high-t.mean_difference,fmt='o',capsize=4);ax.axhline(0,color='0.4',ls='--');ax.set_xticks(x);ax.set_xticklabels(names);ax.set_ylabel('Mean paired SLOR difference (good − bad)');ax.set_title('Complement vs. finite adjunct extraction');fig.text(.5,.02,'Error bars: unadjusted 95% paired t confidence intervals.',ha='center',fontsize=9);fig.tight_layout(rect=(0,.05,1,1))
    for ext in ('png','pdf'):fig.savefig(dest/('paired_differences.'+ext),dpi=200)
    plt.close(fig)
    (dest/'metadata.json').write_text(json.dumps(dict(models=meta,baseline=baseline,alpha=uni.alpha,question_sha256=sha(out/'finite_adjunct_questions.jsonl'),unigram_sha256=sha(dest/'unigram_counts.json'),n_pairs=len(rows),stats='two-sided paired t-tests, Holm across three models',dtype='float32',bos='BOS or EOS fallback',score_eos=False),indent=2))
    print(tests[['model','n_pairs','mean_difference','p_raw','p_holm']].to_string(index=False),flush=True)


def attention_batch_data(tok,rows,device):
    import torch
    encoded=[]; audit=[]
    bos=tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    if bos is None:raise ValueError('No BOS/EOS token')
    pad=tok.pad_token_id if tok.pad_token_id is not None else bos
    for r,l in rows:
        text=r['sentence_'+l];span=r['target_span_'+l]
        if text[span[0]:span[1]]!=r['gap_filler']:raise ValueError('Target span mismatch')
        ids,q,keys=get_encoding(tok,text,span);encoded.append((ids,q,keys))
        audit.append(dict(pairID=str(r['pairID']),label=l,sentence=text,gap_filler=r['gap_filler'],
                          target_char_start=span[0],target_char_end=span[1],target_token_indices=json.dumps([k+1 for k in keys]),
                          target_tokens=json.dumps(tok.convert_ids_to_tokens([ids[k] for k in keys])),period_token_index=q+1,
                          period_token=tok.convert_ids_to_tokens(ids[q]),distance_from_last_target_token=q-max(keys),text_token_count=len(ids)))
    width=1+max(len(e[0]) for e in encoded)
    ids=torch.full((len(rows),width),pad,dtype=torch.long);mask=torch.zeros_like(ids,dtype=torch.bool);targets=torch.zeros_like(mask);query=torch.empty(len(rows),dtype=torch.long)
    for i,(seq,q,keys) in enumerate(encoded):
        ids[i,:len(seq)+1]=torch.tensor([bos]+seq);mask[i,:len(seq)+1]=True;query[i]=q+1;targets[i,[k+1 for k in keys]]=True
    return tuple(x.to(device) for x in (ids,mask,query,targets)),audit


def run_attention(args,out,selected,tok):
    import numpy as np
    import pandas as pd
    import torch
    from transformers import AutoModelForCausalLM
    from tqdm import tqdm
    dest=out/'attention';dest.mkdir(exist_ok=True)
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    rows=[v['declarative'] for v in selected];entries=[(r,l) for r in rows for l in LABELS]
    stats=[];meta={}
    for name,checkpoint in MODELS.items():
        print('Attention: '+name,flush=True); t=tok[name]
        if not all(alignment(t,v)[0] for v in selected):raise RuntimeError('Unmatched pair reached attention analysis')
        model=AutoModelForCausalLM.from_pretrained(checkpoint,revision=args.revision,local_files_only=args.local_files_only,torch_dtype=torch.float32,attn_implementation='eager',use_safetensors=True).to(device).eval()
        meta[name]=dict(checkpoint=checkpoint,revision=getattr(model.config,'_commit_hash',None),layers=model.config.num_hidden_layers,heads=model.config.num_attention_heads)
        chunks=[];audit=[]
        with torch.inference_mode():
            for start in tqdm(range(0,len(entries),args.attention_batch_size),desc=name):
                (ids,mask,q,k),a=attention_batch_data(t,entries[start:start+args.attention_batch_size],device);audit.extend(a)
                pred=model.base_model(input_ids=ids,attention_mask=mask.long(),use_cache=False,output_attentions=True,return_dict=True)
                chunks.append(extract_batch(pred.attentions,q,k,mask));del pred
        arr=np.concatenate(chunks,axis=0).reshape(len(rows),2,model.config.num_hidden_layers,model.config.num_attention_heads)
        np.savez_compressed(dest/('attention_'+name+'.npz'),attention=arr,pair_ids=np.array([str(r['pairID']) for r in rows]),labels=np.array(LABELS),layer_indices=np.arange(arr.shape[2]),head_indices=np.arange(arr.shape[3]))
        pd.DataFrame(audit).to_csv(dest/('token_audit_'+name+'.csv'),index=False)
        s=head_stats(arr)
        for layer,head in np.ndindex(arr.shape[2:]):
            record=dict(model=name,layer=layer,head=head,n=s['n'],df=s['n']-1);record.update({k:v[layer,head] for k,v in s.items() if k!='n'});stats.append(record)
        del model;gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()
    table=pd.DataFrame(stats);table['p_holm']=holm(table.p_raw_one_sided.to_numpy());table['significant']=(table.p_holm<=args.attention_alpha)&(table.mean_difference>0)
    table.to_csv(dest/'all_head_statistics.csv',index=False);table[table.significant].sort_values('p_holm').to_csv(dest/'significant_heads.csv',index=False)
    plot_attention(table,dest)
    (dest/'metadata.json').write_text(json.dumps(dict(models=meta,n_pairs=len(rows),declarative_sha256=sha(out/'finite_adjunct_declaratives.jsonl'),stats='one-sided paired t-tests, Holm jointly across all heads and models; constant differences p=1',family_size=len(table),alpha=args.attention_alpha,attention='final period query to summed target subtokens; float32 eager; BOS prepended, no EOS',indexing='zero-based, NPZ axes pair,label,layer,head'),indent=2))
    print(table.groupby('model').significant.sum().to_string(),flush=True)


def plot_attention(table,dest):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for name in MODELS:
        d=table[table.model==name].sort_values(['layer','head']);dims=(int(d.layer.max())+1,int(d['head'].max())+1)
        vmax=max(d.mean_good.max(),d.mean_bad.max(),1e-9)*100;dmax=max(d.mean_difference.abs().max(),1e-9)*100
        fig,axes=plt.subplots(1,4,figsize=(18,5.8),constrained_layout=True)
        sig=d[d.significant]
        for ax,col,title in zip(axes,['mean_good','mean_bad','mean_difference','significant'],['Good','Bad','Good − bad','Significant heads']):
            vals=d[col].to_numpy().reshape(dims)
            if col=='significant': im=ax.imshow(vals,origin='lower',aspect='auto',interpolation='nearest',cmap='Greens',vmin=0,vmax=1);title+=' ({})'.format(len(sig))
            else:
                diff=col=='mean_difference';im=ax.imshow(vals*100,origin='lower',aspect='auto',interpolation='nearest',cmap='RdBu_r' if diff else 'viridis',vmin=-dmax if diff else 0,vmax=dmax if diff else vmax)
                fig.colorbar(im,ax=ax,shrink=.75,label='Difference (percentage points)' if diff else 'Attention (%)')
                if diff and len(sig):ax.scatter(sig['head'],sig.layer,s=24,facecolors='none',edgecolors='black',linewidths=.9)
            ax.set_title(title);ax.set_xlabel('Head (0-based)');ax.set_ylabel('Layer (0-based)');ax.set_xticks(range(dims[1]));ax.set_yticks(range(dims[0]));ax.tick_params(labelsize=7)
        fig.suptitle(name+' | Final period → inserted target | Matched positions; circles: Holm-significant good > bad')
        for ext in ('png','pdf'):fig.savefig(dest/('attention_heatmaps_'+name+'.'+ext),dpi=200)
        plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidates',default='data/finite_adjunct_balanced/candidates.jsonl');p.add_argument('--output-dir',default='finite_adjunct_balanced_results')
    p.add_argument('--stage',choices=['all','prepare','slor','attention'],default='all');p.add_argument('--device',default='cuda');p.add_argument('--local-files-only',action='store_true');p.add_argument('--revision',default='main')
    p.add_argument('--include-let-know',action='store_true',help='Include supplementary multiword communication construction');p.add_argument('--who-only',action='store_true',help='Restrict to Who source items; heuristic for animate recipients')
    p.add_argument('--limit',type=int);p.add_argument('--slor-batch-size',type=int,default=16);p.add_argument('--attention-batch-size',type=int,default=8);p.add_argument('--attention-alpha',type=float,default=.05)
    u=p.add_mutually_exclusive_group();u.add_argument('--unigram-counts');u.add_argument('--unigram-corpus')
    a=p.parse_args()
    if min(a.slor_batch_size,a.attention_batch_size)<1 or not 0<a.attention_alpha<1:p.error('Invalid batch size or alpha')
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    # Each stage recomputes deterministic matching. Refuse to mix incompatible stages in one directory.
    if (out/'matching_summary.json').exists():
        prior=json.loads((out/'matching_summary.json').read_text())
        settings=(prior['candidate_sha256'],prior['include_let_know'],prior['who_only'],prior['limit'],prior['revision'])
        if settings!=(sha(a.candidates),a.include_let_know,a.who_only,a.limit,a.revision):p.error('Existing results use different matching settings; use a new output directory')
    selected,tok=prepare(a,out)
    if a.stage in ('all','slor'):run_slor(a,out,selected)
    if a.stage in ('all','attention'):run_attention(a,out,selected,tok)
if __name__=='__main__':main()
