import json
import math
from collections import Counter
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch
from scipy import stats

from transform import read_jsonl, transform_pair
from slor import Unigram, words, shifted_logprobs, MODELS
from analyze import summarize, plot_results, holm

ROOT = Path(__file__).resolve().parents[1]


class ProjectTests(unittest.TestCase):
    def test_all_transformed_pairs(self):
        original = read_jsonl(ROOT/'data/adjunct_island.jsonl')
        saved = json.loads((ROOT/'data/adjunct_island_fronted.json').read_text())
        self.assertEqual(len(original), 1000)
        self.assertEqual(len(saved), 1000)
        self.assertEqual(saved[0]['sentence_good'], 'Who, after shocking Richard, should Derek hug?')
        self.assertEqual(saved[0]['sentence_bad'], 'Who, after shocking, should Derek hug Richard?')
        for a,b in zip(original,saved):
            self.assertEqual(transform_pair(a), b)
            for key in a.keys() - {'sentence_good','sentence_bad'}:
                self.assertEqual(a[key], b[key])
            for key in ['sentence_good','sentence_bad']:
                self.assertEqual(Counter(words(a[key])),Counter(words(b[key])))
                self.assertEqual(b[key].count(','),2)
                self.assertTrue(b[key].endswith('?'))

    def test_unigram(self):
        u = Unigram(Counter({'who':2,'hug':1}),1.)
        lp,n,oov = u.logprob('Who, hug stranger?')
        self.assertAlmostEqual(lp, math.log(3/6)+math.log(2/6)+math.log(1/6))
        self.assertEqual((n,oov),(3,1))
        self.assertEqual(u.logprob('Who hug?'),u.logprob('Hug, who?'))

    def test_shift_and_padding(self):
        logits = torch.tensor([[[0.,2.,1.],[3.,0.,1.],[0.,0.,4.],[1.,2.,3.]],
                               [[0.,1.,3.],[0.,3.,2.],[1.,0.,1.],[2.,1.,0.]]])
        ids = torch.tensor([[0,1,0,2],[0,2,0,0]])
        mask = torch.tensor([[1,1,1,1],[1,1,0,0]])
        got = shifted_logprobs(logits,ids,mask)
        logp = logits.log_softmax(-1)
        expected = torch.stack([logp[0,0,1]+logp[0,1,0]+logp[0,2,2],logp[1,0,2]])
        torch.testing.assert_close(got,expected)

    def test_stats_and_figures(self):
        records=[]
        for model in MODELS:
            for i in range(5):
                for cond in ('original','fronted'):
                    for label in ('good','bad'):
                        value = i*.2 + (i*.15+.1 if label=='good' else 0) + (.25 if cond=='fronted' and label=='good' else 0)
                        records.append(dict(model=model,condition=cond,pairID=str(i),label=label,slor=value))
        means,tests,interactions = summarize(pd.DataFrame(records))
        self.assertEqual(len(means),12)
        self.assertEqual(len(tests),6)
        self.assertEqual(len(interactions),3)
        self.assertAlmostEqual(tests.iloc[0].p_raw,stats.ttest_rel(np.arange(5)*.35+.1,np.arange(5)*.2).pvalue)
        self.assertAlmostEqual(interactions.iloc[0].mean_difference,.25)
        np.testing.assert_allclose(holm([.04,.01,.03]),[.06,.03,.06])
        with tempfile.TemporaryDirectory() as tmp:
            plot_results(means,tests,Path(tmp))
            self.assertEqual(len(list(Path(tmp).glob('*.png'))),3)
            self.assertEqual(len(list(Path(tmp).glob('*.pdf'))),3)


if __name__=='__main__':
    unittest.main()
