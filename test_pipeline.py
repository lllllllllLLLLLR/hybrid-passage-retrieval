"""Offline evaluation of the functions in notebook 5 with deterministic encodings."""
import ast
import json
from pathlib import Path
import re
import unittest

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi


class Encoder:
    def encode(self, texts, **kwargs):
        return np.array([[float('cat' in s), float('dog' in s)] for s in texts])


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).parent / 'notebooks/notebook5_eval_prep.ipynb'
        cells = json.loads(path.read_text())['cells']
        env = dict(np=np, re=re, BM25Okapi=BM25Okapi, preprocess=str.split)
        for i in (6, 16, 18, 29, 34):
            tree = ast.parse(''.join(cells[i]['source']))
            tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef)
                         and f.name != 'get_generator' or isinstance(f, ast.Assign)
                         and ast.unparse(f.targets[0]) == 'MAX_BEIR_WORDS']
            exec(compile(tree, path.name, 'exec'), env)
        cls.env = env

    def test_scoring(self):
        corpus = {i: {'text': word} for i, word in enumerate(['dog', 'bird', 'cat'])}
        args = corpus, {'q': 'cat'}, {'q': {2: 2, 1: 0}}
        for result in (self.env['evaluate_dense_on_beir'](*args, Encoder()),
                       self.env['evaluate_bm25_on_beir'](*args)):
            self.assertEqual(result, {'nDCG@10': 1, 'MRR': 1, 'MAP': 1})

    def test_chunking(self):
        fixed = self.env['chunk_fixed_size']
        self.assertEqual(fixed('a b c d e', 3, 1), ['a b c', 'c d e'])
        with self.assertRaises(ValueError):
            fixed('a', 1, 1)
        self.assertEqual(self.env['chunk_sentences']('a b c d. e.', 2), ['a b','c d.','e.'])
        self.assertEqual(self.env['chunk_semantic']('cat. cat. dog.', Encoder()),
                         ['cat. cat.', 'dog.'])

    def test_generation(self):
        docs = pd.DataFrame({'text': ['cat', 'dog']}, index=[100, 200])
        def generate(prompt, **kwargs):
            self.assertIn('context: dog', prompt)
            return [{'generated_text': 'answer'}]
        result = self.env['rag_answer']('animal?', lambda q,k: ([1], [1.]), docs,
                                        generator=generate)
        self.assertEqual(result, ('answer', ['dog']))
