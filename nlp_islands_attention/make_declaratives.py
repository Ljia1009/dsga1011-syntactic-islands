#!/usr/bin/env python3
"""Convert these BLiMP adjunct and complex NP island minimal pairs to declaratives.

Standard library only; compatible with Python 3.8+. Run from the project root.
The good/bad keys identify source conditions, not new grammaticality judgments.
"""
import argparse
from collections import Counter
import json
import re
from pathlib import Path

WORD_RE = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*", re.UNICODE)

ADJUNCTS = {'after', 'before', 'while', 'without'}
PARTICLES = {'to', 'about', 'from', 'with', 'for', 'up', 'around', 'by', 'through', 'at', 'down'}
LIKE_VERBS = {'look', 'looked', 'looking', 'sound', 'sounded', 'sounding'}
PAST = dict(bring='brought', buy='bought', find='found', flee='fled',
            have='had', hide='hid', know='knew', leave='left', run='ran', see='saw',
            sell='sold', think='thought', wear='wore', hurt='hurt', hug='hugged',
            scan='scanned')
PAST['break'] = 'broke'
# Explicitly restrict positive do-support removal to the base verbs observed in these files.
DO_VERBS = set('admire aggravate annoy appreciate approach argue arrive astound attack boast bore bother break bring buy clean climb complain conceal confuse criticize cure descend disagree discover discuss disgust distract disturb embarrass escape exit explore find fire fix flee hate have heal hide hug hurt impress investigate irritate know leave lift like look love mess notice observe praise remember research respect return reveal run scan scare see sell skate talk think visit watch wear work worry'.split())
AUXILIARIES = set("had has was is could can might did will have does would should are were do hadn't weren't aren't hasn't wasn't haven't isn't couldn't won't can't shouldn't didn't wouldn't don't doesn't".split())


def load(path):
    raw = Path(path).read_text(encoding='utf-8-sig')
    rows = json.loads(raw) if raw.lstrip().startswith('[') else [json.loads(s) for s in raw.splitlines() if s.strip()]
    if not isinstance(rows, list) or not rows:
        raise ValueError(f'{path}: expected a nonempty JSON array or JSONL')
    ids = [str(r['pairID']) for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f'{path}: duplicate pairID')
    return rows


def questions(row):
    g, b = (row['sentence_' + k] for k in ('good', 'bad'))
    if not (g.endswith('?') and b.endswith('?')):
        raise ValueError('Expected questions ending in ?')
    g, b = g[:-1].split(), b[:-1].split()
    if len(g) < 4 or g[:2] != b[:2] or g[0] not in {'Who', 'What'} or g[1] not in AUXILIARIES:
        raise ValueError('Unexpected wh-word or auxiliary')
    return g, b


def split_subject_verb(words):
    """For these BLiMP templates, the matrix predicate is one verb, optionally + particle."""
    if len(words) < 2:
        raise ValueError('Missing subject or verb')
    two = words[-1] in PARTICLES or (words[-1] == 'like' and words[-2] in LIKE_VERBS)
    k = 2 if two else 1
    if len(words) <= k:
        raise ValueError('Missing subject')
    return words[:-k], words[-k:]


def finite_predicate(aux, verb):
    """Preserve tense, agreement, modality and negation; remove positive do-support."""
    if aux not in {'do', 'does', 'did'}:
        return [aux] + verb
    v = verb[0]
    if v not in DO_VERBS:
        raise ValueError(f'Unrecognized do-support verb: {v}')
    if aux == 'do':
        return verb[:]
    if aux == 'does':
        if v == 'have':
            form = 'has'
        elif v.endswith('y') and v[-2] not in 'aeiou':
            form = v[:-1] + 'ies'
        elif v.endswith(('s', 'x', 'z', 'ch', 'sh', 'o')):
            form = v + 'es'
        else:
            form = v + 's'
    elif v in PAST:
        form = PAST[v]
    elif v.endswith('e'):
        form = v + 'd'
    elif v.endswith('y') and v[-2] not in 'aeiou':
        form = v[:-1] + 'ied'
    else:
        form = v + 'ed'
    return [form] + verb[1:]


def sentence(tokens):
    s = ' '.join(tokens)
    return s[0].upper() + s[1:] + '.'


def filler_tokens(value):
    tokens = value.split()
    if not tokens or any(c in value for c in ',.!?;:'):
        raise ValueError('Use a nonempty noun phrase without sentence punctuation as filler')
    return tokens


def output_row(row, good, bad, filler):
    # Keep all original BLiMP metadata and preserve the original question labels.
    result = dict(row, sentence_good=good, sentence_bad=bad)
    result['source_sentence_good'] = row['sentence_good']
    result['source_sentence_bad'] = row['sentence_bad']
    result['gap_filler'] = ' '.join(filler)
    source_words = WORD_RE.findall(row['sentence_good'].casefold())
    filler_words = WORD_RE.findall(' '.join(filler).casefold())
    result['filler_already_present'] = any(source_words[i:i+len(filler_words)] == filler_words
                                            for i in range(len(source_words)))
    result['sentence_type'] = 'declarative'
    result['label_note'] = 'good/bad labels inherited from source questions; not new acceptability judgments'
    def bag(s):
        return Counter(WORD_RE.findall(s.casefold()))
    if bag(good) != bag(bad):
        raise ValueError('Declarative pair differs in word multiset')
    return result


def adjunct_pair(row, fronted_row, who, what):
    g, b = questions(row)
    matches = [(i,j) for i in range(2,len(g)) if g[i] in ADJUNCTS
               for j in range(i+1,len(g)) if g[:i] + g[j:] + g[i:j] == b]
    if len(matches) != 1:
        raise ValueError(f'Expected one adjunct split, got {len(matches)}')
    i,j = matches[0]
    subject, verb = split_subject_verb(g[2:i])
    matrix = subject + finite_predicate(g[1], verb)
    head, obj = g[i:j], g[j:]
    filler = who if g[0] == 'Who' else what
    # Confirm the supplied fronted dataset really is the corresponding transformation.
    def wh_front(adj, mat):
        return g[0] + ', ' + ' '.join(adj) + ', ' + ' '.join(mat) + '?'
    if (fronted_row['sentence_good'] != wh_front(head+obj,g[1:i]) or
            fronted_row['sentence_bad'] != wh_front(head,g[1:i]+obj)):
        raise ValueError('Fronted source does not match the original pair')
    orig = output_row(row, sentence(matrix+filler+head+obj), sentence(matrix+obj+head+filler), filler)
    # With no wh-word, place the adjunct at the left edge, before the matrix subject.
    def decl_front(adj, mat):
        return sentence([*adj[:-1], adj[-1]+','] + mat)
    front = output_row(fronted_row, decl_front(head+obj,matrix+filler),
                       decl_front(head+filler,matrix+obj), filler)
    if Counter(orig['sentence_good'].lower().rstrip('.').split()) != Counter(front['sentence_good'].lower().replace(',','').rstrip('.').split()):
        raise ValueError('Fronted and unfronted good versions differ in words')
    if Counter(orig['sentence_bad'].lower().rstrip('.').split()) != Counter(front['sentence_bad'].lower().replace(',','').rstrip('.').split()):
        raise ValueError('Fronted and unfronted bad versions differ in words')
    return orig, front


def complex_pair(row, who, what):
    g,b = questions(row)
    x,y = g[2:],b[2:]
    # Good = relative-clause NP prefix + its object + matrix verb.
    # Bad = that object + matrix verb + relative-clause NP prefix.
    matches = [i for i in range(1,len(x)) if x[i:]+x[:i]==y]
    if len(matches) != 1:
        raise ValueError(f'Expected one NP rotation, got {len(matches)}')
    i = matches[0]
    relative_prefix = x[:i]
    obj, verb = split_subject_verb(x[i:])
    if not any(w in {'who','that'} for w in relative_prefix):
        raise ValueError('No relative-clause marker in complex NP')
    pred = finite_predicate(g[1],verb)
    filler = who if g[0]=='Who' else what
    return output_row(row, sentence(relative_prefix+obj+pred+filler),
                      sentence(obj+pred+relative_prefix+filler), filler)


def write(path, rows):
    Path(path).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--adjunct',default='data/adjunct_island.jsonl')
    p.add_argument('--fronted',default='data/adjunct_island_fronted.json')
    p.add_argument('--complex-np',default='data/complex_NP_island.jsonl')
    p.add_argument('--output-dir',default='data/declarative')
    p.add_argument('--adjunct-who',default='Bob')
    p.add_argument('--complex-who',default='patients')
    p.add_argument('--what',default='something')
    args=p.parse_args()
    adj,front,comp = load(args.adjunct),load(args.fronted),load(args.complex_np)
    front_by_id = {str(r['pairID']):r for r in front}
    if {str(r['pairID']) for r in adj} != set(front_by_id):
        raise ValueError('Original and fronted pair IDs do not match')
    aw,cw,what=map(filler_tokens,(args.adjunct_who,args.complex_who,args.what))
    ao,fo,co=[],[],[]
    for r in adj:
        try:
            a,f=adjunct_pair(r,front_by_id[str(r['pairID'])],aw,what)
            ao.append(a);fo.append(f)
        except ValueError as e:
            raise ValueError(f'Adjunct pair {r["pairID"]}: {e}') from e
    for r in comp:
        try:
            co.append(complex_pair(r,cw,what))
        except ValueError as e:
            raise ValueError(f'Complex NP pair {r["pairID"]}: {e}') from e
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('adjunct_island_declarative.jsonl',ao),('adjunct_island_fronted_declarative.jsonl',fo),('complex_NP_island_declarative.jsonl',co)]:
        write(out/name,rows)
        print(f'{out/name}: {len(rows)} pairs, {2*len(rows)} sentences')

if __name__=='__main__':
    main()
