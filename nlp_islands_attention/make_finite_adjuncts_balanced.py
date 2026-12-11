#!/usr/bin/env python3
"""Generate word-position-matched finite adjunct / complement stimuli (stdlib only).
Requires the existing make_declaratives.py for BLiMP template parsing.
"""
import argparse
import csv
import json
import random
from pathlib import Path
from collections import Counter
from make_declaratives import load, questions, split_subject_verb, ADJUNCTS, WORD_RE

# Exhaustive past forms of the subordinate predicates observed in adjunct_island.
PAST_ADJ = dict(pair.split(':') for pair in '''admiring:admired aggravating:aggravated alarming:alarmed annoying:annoyed appreciating:appreciated approaching:approached arguing:argued arriving:arrived astounding:astounded attacking:attacked biking:biked boasting:boasted boring:bored bothering:bothered boycotting:boycotted breaking:broke bringing:brought buying:bought cleaning:cleaned climbing:climbed complaining:complained concealing:concealed confusing:confused criticizing:criticized curing:cured describing:described disagreeing:disagreed discovering:discovered discussing:discussed disgusting:disgusted distracting:distracted disturbing:disturbed driving:drove dropping:dropped embarrassing:embarrassed escaping:escaped examining:examined exiting:exited exploring:explored finding:found firing:fired fixing:fixed fleeing:fled going:went healing:healed helping:helped hiding:hid hiring:hired hugging:hugged hurting:hurt impressing:impressed insulting:insulted investigating:investigated irritating:irritated kissing:kissed leaving:left lifting:lifted listening:listened looking:looked messing:messed noticing:noticed observing:observed passing:passed praising:praised questioning:questioned referencing:referenced researching:researched returning:returned revealing:revealed running:ran scanning:scanned scaring:scared selling:sold shocking:shocked skated:skated stunning:stunned taking:took talking:talked thinking:thought touring:toured upsetting:upset visiting:visited walking:walked watching:watched wearing:wore working:worked worrying:worried'''.split())
IRREG = dict(bring='brought',buy='bought',find='found',flee='fled',have='had',hide='hid',know='knew',leave='left',run='ran',see='saw',sell='sold',think='thought',wear='wore',hurt='hurt',hug='hugged',scan='scanned',tell='told',let='let',go='went',take='took')
IRREG['break'] = 'broke'
COMM = {'tell':('tell','told','telling','tells'), 'inform':('inform','informed','informing','informs'), 'notify':('notify','notified','notifying','notifies'), 'let_know':('let','let','letting','lets')}

def past(v):
    if v in IRREG: return IRREG[v]
    if v.endswith('e'): return v+'d'
    if v.endswith('y') and v[-2] not in 'aeiou': return v[:-1]+'ied'
    return v+'ed'

def third(v):
    if v=='have': return 'has'
    if v.endswith('y') and v[-2] not in 'aeiou': return v[:-1]+'ies'
    if v.endswith(('s','x','z','ch','sh','o')): return v+'es'
    return v+'s'

def declarative_pred(aux, pred):
    if aux=='do': return pred
    if aux=='does': return [third(pred[0])]+pred[1:]
    if aux=='did': return [past(pred[0])]+pred[1:]
    return [aux]+pred

def comm_pred(aux, name, obj, declarative):
    forms=COMM[name]
    if aux in {'had','has','have'}: v=forms[1]
    elif aux in {'is','are','was','were'}: v=forms[2]
    elif declarative and aux=='did': v=forms[1]
    elif declarative and aux=='does': v=forms[3]
    else: v=forms[0]
    p=[v]+obj+(['know'] if name=='let_know' else [])
    return ([aux]+p) if declarative and aux not in {'do','does','did'} else p

def sent(tokens, end):
    s=' '.join(tokens)
    return s[0].upper()+s[1:]+end

def write_jsonl(path, rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')

def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding='utf-8-sig').splitlines() if x.strip()]

def generate(row, without='exclude', replacement=None):
    g,b=questions(row)
    matches=[(i,j) for i in range(2,len(g)) if g[i] in ADJUNCTS for j in range(i+1,len(g)) if g[:i]+g[j:]+g[i:j]==b]
    if len(matches)!=1: raise ValueError('Nonunique adjunct boundary')
    i,j=matches[0]; marker=g[i]; obj=g[j:]; aux=g[1]
    subject, verb=split_subject_verb(g[2:i]); subordinate=g[i+1:j]
    if marker=='without' and without=='exclude': return [], 'without_has_no_direct_finite_equivalent'
    if marker=='without':
        if without=='balanced':
            if replacement not in {'while','before','after'}: raise ValueError('Missing balanced marker assignment')
            marker=replacement
        else: marker='unless'  # optional sensitivity condition; NOT equivalent in meaning
    corrected=False
    if aux in {'is','are','was','were'} and verb[0]=='skated':
        verb=['skating']+verb[1:];corrected=True
    finite=[PAST_ADJ[subordinate[0]]]+subordinate[1:]
    wh=g[0]; filler='Bob' if wh=='Who' else 'something'
    tail=['Theo']+finite
    badq=sent([wh,aux]+subject+verb+obj+[marker]+tail,'?')
    badd=sent(subject+declarative_pred(aux,verb)+obj+[marker]+tail+[filler],'.')
    variants=['tell','inform','notify'] if len(verb)==1 else ['let_know']
    out=[]
    for name in variants:
        goodq=sent([wh,aux]+subject+comm_pred(aux,name,obj,False)+['that']+tail,'?')
        goodd=sent(subject+comm_pred(aux,name,obj,True)+['that']+tail+[filler],'.')
        meta=dict(row,UID='finite_adjunct_vs_complement',lexically_identical=False,
                  source_UID=row['UID'],source_sentence_good=row['sentence_good'],source_sentence_bad=row['sentence_bad'],
                  original_adjunct_marker=g[i],finite_adjunct_marker=marker,wh_word=wh,
                  communication_predicate=name,recipient=' '.join(obj),embedded_subject='Theo',
                  embedded_predicate=' '.join(finite),source_matrix_predicate=' '.join(g[2+len(subject):i]),
                  source_progressive_corrected=corrected,recipient_plausibility_unverified=True,
                  gap_filler=filler, label_note='constructed labels: complement extraction (good), finite adjunct extraction (bad); not human-validated')
        q=dict(meta,sentence_good=goodq,sentence_bad=badq,sentence_type='interrogative')
        d=dict(meta,sentence_good=goodd,sentence_bad=badd,sentence_type='declarative',
               label_note='inherited extraction labels; both declaratives intended to be grammatical')
        for label,text in [('good',goodd),('bad',badd)]:
            end=len(text)-1;start=end-len(filler)
            assert text[start:end]==filler and text[start-1]==' '
            d['target_span_'+label]=[start,end]
        for x,y in ((goodq,badq),(goodd,badd)):
            if len(WORD_RE.findall(x))!=len(WORD_RE.findall(y)) or len(x.split())!=len(y.split()):
                raise ValueError('Word position mismatch')
        assert goodd.split()[-1]==badd.split()[-1]
        out.append(dict(question=q,declarative=d))
    return out,None

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',default='data/adjunct_island.jsonl')
    p.add_argument('--output-dir',default='data/finite_adjunct_balanced')
    p.add_argument('--without',choices=['balanced','exclude','unless'],default='balanced')
    p.add_argument('--seed',type=int,default=42,help='Seed for balanced assignment of original without items')
    a=p.parse_args(); rows=load(a.input);out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    groups=[];excluded=[]
    # Identify original markers by the same unique boundary test used by generate().
    without_ids=[]
    for row in rows:
        g,b=questions(row)
        matches=[(i,j) for i in range(2,len(g)) if g[i] in ADJUNCTS for j in range(i+1,len(g)) if g[:i]+g[j:]+g[i:j]==b]
        if len(matches)!=1: raise ValueError('Nonunique adjunct boundary for '+str(row['pairID']))
        if g[matches[0][0]]=='without': without_ids.append(str(row['pairID']))
    assignments={}
    if a.without=='balanced':
        without_ids.sort()
        random.Random(a.seed).shuffle(without_ids)
        assignments={pid:('while','before','after')[i%3] for i,pid in enumerate(without_ids)}
    with (out/'without_marker_assignments.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['pairID','original_adjunct_marker','finite_adjunct_marker']);w.writeheader()
        w.writerows(dict(pairID=pid,original_adjunct_marker='without',finite_adjunct_marker=marker) for pid,marker in sorted(assignments.items()))
    for row in rows:
        try: variants,reason=generate(row,a.without,assignments.get(str(row['pairID'])))
        except Exception as e: raise ValueError('Source pair '+str(row['pairID'])+': '+str(e)) from e
        if reason: excluded.append(dict(pairID=row['pairID'],reason=reason,sentence_bad=row['sentence_bad']))
        else: groups.append(dict(pairID=row['pairID'],variants=variants))
    write_jsonl(out/'candidates.jsonl',groups)
    write_jsonl(out/'finite_adjunct_questions_word_matched.jsonl',[g['variants'][0]['question'] for g in groups])
    write_jsonl(out/'finite_adjunct_declaratives_word_matched.jsonl',[g['variants'][0]['declarative'] for g in groups])
    primary=[g['variants'][0] for g in groups if g['variants'][0]['question']['communication_predicate']!='let_know']
    write_jsonl(out/'finite_adjunct_questions_primary_word_matched.jsonl',[v['question'] for v in primary])
    write_jsonl(out/'finite_adjunct_declaratives_primary_word_matched.jsonl',[v['declarative'] for v in primary])
    with (out/'source_exclusions.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['pairID','reason','sentence_bad']);w.writeheader();w.writerows(excluded)
    summary=dict(source_pairs=len(rows),word_matched_pairs=len(groups),primary_word_matched_pairs=len(primary),excluded_pairs=len(excluded),
                 marker_counts=dict(Counter(g['variants'][0]['question']['finite_adjunct_marker'] for g in groups)),
                 predicate_counts=dict(Counter(g['variants'][0]['question']['communication_predicate'] for g in groups)),
                 source_progressive_corrections=sum(g['variants'][0]['question']['source_progressive_corrected'] for g in groups),
                 without_policy=a.without,assignment_seed=a.seed if a.without=='balanced' else None,
                 without_replacement_counts=dict(Counter(assignments.values())),
                 primary_without_replacement_counts=dict(Counter(v['question']['finite_adjunct_marker'] for v in primary if v['question']['original_adjunct_marker']=='without')),
                 token_matched=False)
    (out/'generation_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
