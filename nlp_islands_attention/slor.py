"""Word-level unigram baseline and batched causal-LM sentence log probabilities."""
import math
import re
from collections import Counter
from pathlib import Path

# Preserve apostrophes/hyphens within words; ignore surrounding punctuation.
WORD_RE = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*", re.UNICODE)
UNK = '<UNK>'
MODELS = {
    'gpt2-small': 'openai-community/gpt2',
    'gpt2-medium': 'openai-community/gpt2-medium',
    'pythia-410m': 'EleutherAI/pythia-410m',
}


def words(text):
    return WORD_RE.findall(text.casefold())


class Unigram:
    """Add-alpha distribution over observed words and a single unknown-word bucket."""
    def __init__(self, counts, alpha=1.0):
        if not counts or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError('Need nonempty corpus and finite positive alpha')
        self.counts = Counter(counts)
        self.alpha = alpha
        self.total = sum(counts.values())
        self.denominator = self.total + alpha * (len(counts) + 1)

    def logprob(self, sentence):
        ws = words(sentence)
        if not ws:
            raise ValueError('Sentence has no words')
        logp = math.fsum(math.log((self.counts.get(w, 0) + self.alpha) / self.denominator) for w in ws)
        return logp, len(ws), sum(w not in self.counts for w in ws)

    @classmethod
    def from_corpus(cls, corpus_path=None, alpha=1.0):
        counts = Counter()
        if corpus_path:
            with Path(corpus_path).open(encoding='utf-8') as f:
                for line in f:
                    counts.update(words(line))
        else:
            from nltk.corpus import brown
            try:
                # Brown word tokens joined as text and normalized with the target regex.
                for fileid in brown.fileids():
                    counts.update(words(' '.join(brown.words(fileid))))
            except LookupError as exc:
                raise RuntimeError('Brown corpus missing: run python -m nltk.downloader brown, or use --unigram-corpus PATH') from exc
        return cls(counts, alpha)


def shifted_logprobs(logits, input_ids, attention_mask):
    """Sum true next-token log probabilities, including first text token, excluding pads."""
    import torch
    import torch.nn.functional as F
    # Compute in float32 even if the model is in reduced precision.
    logp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
    token_logp = logp.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    return token_logp.masked_fill(~attention_mask[:, 1:].bool(), 0.0).sum(dim=1)


class CausalScorer:
    def __init__(self, model_name, device='auto', dtype='float32', local_files_only=False, revision='main'):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch
        self.device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device)
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable; check your HPC allocation / PyTorch build')
        if self.device.type == 'cpu' and dtype != 'float32':
            raise ValueError('Use float32 for CPU runs')
        self.model_id = MODELS[model_name]
        kwargs = dict(revision=revision, local_files_only=local_files_only)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, **kwargs)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, torch_dtype=getattr(torch, dtype), use_safetensors=True, **kwargs)
        self.model.to(self.device).eval()
        # For GPT-2 and Pythia this is the end-of-text document-boundary token.
        self.bos = self.tokenizer.bos_token_id
        if self.bos is None:
            self.bos = self.tokenizer.eos_token_id
        if self.bos is None:
            raise ValueError('Model lacks a BOS/EOS context token')
        self.pad = self.tokenizer.pad_token_id
        if self.pad is None:
            self.pad = self.bos
        self.revision = getattr(self.model.config, '_commit_hash', None) or revision

    def score(self, sentences, batch_size=16):
        """Yield (log P(text | BOS), number of text subword tokens). No EOS target."""
        torch = self.torch
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        with torch.inference_mode():
            for start in range(0, len(sentences), batch_size):
                batch = sentences[start:start+batch_size]
                text_ids = self.tokenizer(batch, add_special_tokens=False, truncation=False)['input_ids']
                lengths = [len(ids) for ids in text_ids]
                if not all(lengths):
                    raise ValueError('Empty tokenized sentence')
                width = max(lengths) + 1
                limit = getattr(self.model.config, 'max_position_embeddings', None)
                if limit is not None and width > limit:
                    raise ValueError(f'Sentence exceeds model context ({limit}); no truncation performed')
                ids = torch.full((len(batch), width), self.pad, dtype=torch.long)
                mask = torch.zeros_like(ids)
                for i, seq in enumerate(text_ids):
                    ids[i, :len(seq)+1] = torch.tensor([self.bos] + seq)
                    mask[i, :len(seq)+1] = 1
                ids, mask = ids.to(self.device), mask.to(self.device)
                logits = self.model(input_ids=ids, attention_mask=mask, use_cache=False).logits
                sums = shifted_logprobs(logits, ids, mask).cpu().tolist()
                yield from zip(sums, lengths)
