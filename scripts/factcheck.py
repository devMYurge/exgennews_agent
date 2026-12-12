"""Fact-check a generated article against its sources with an NLI model (the "factuality" measure of
docs/prompt_engineering.md, section 1, point 3).

    from factcheck import NLI, check
    nli = NLI()                                   # cross-encoder/nli-deberta-v3-base, on the GPU if there is one
    res = check(article, sources, nli)            # sources: the dicts the retriever returned
    res['supported_share'], res['unsupported_numbers'], ...

For each sentence of the article (citations [S#] removed, sentences under 6 words skipped), the NLI model reads
each source snippet (exactly what the writer saw, prompting.snippet) as the premise and the sentence as the
hypothesis:
- supported:    some source entails the sentence (p_entail >= 0.5)
- contradicted: no source supports it and some source contradicts it (p_contradict >= 0.5)
- unverified:   neither (the usual case for invented detail)
Plus two lexical checks that NLI misses: numbers in the article that appear in no source, and quotes of 4+ words
that appear in no source. And, for the grounded styles, whether the cited [S#] is a source that supports the
sentence (citation precision).
NLI on news snippets is a proxy: a sentence that paraphrases two sources at once can read as unverified. Report
it as a comparison between styles, not as an absolute truth rate.
"""
import re

import numpy as np

from prompting import CITE, snippet, strip_citations

SENT = re.compile(r'(?<=[.!?])\s+(?=[A-Z"“‘\'])')
NUMBER = re.compile(r'\d[\d,.]*')
QUOTE = re.compile(r'["“]([^"”]{10,}?)["”]')
WORD = re.compile(r"[A-Za-z0-9]+")


def sentences(text, min_words=6):
    out = []
    for para in text.split('\n'):
        for s in SENT.split(para.strip()):
            if len(WORD.findall(strip_citations(s))) >= min_words:
                out.append(s.strip())
    return out


def numbers(text):
    return {n.replace(',', '').rstrip('.') for n in NUMBER.findall(text)}


def norm(text):
    return ' '.join(WORD.findall(text.lower()))


class NLI:
    """A sentence-pair NLI classifier. predict(pairs) -> (p_entail, p_contradict) arrays."""

    def __init__(self, name='cross-encoder/nli-deberta-v3-base', device=None, batch=32):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(self.device).eval()
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.ent, self.con = labels['entailment'], labels['contradiction']
        self.batch = batch

    def predict(self, pairs):
        ent, con = [], []
        with self.torch.no_grad():
            for i in range(0, len(pairs), self.batch):
                p, h = zip(*pairs[i:i + self.batch])
                enc = self.tok(list(p), list(h), truncation='only_first', max_length=512, padding=True,
                               return_tensors='pt').to(self.device)
                prob = self.model(**enc).logits.float().softmax(-1).cpu().numpy()
                ent += prob[:, self.ent].tolist()
                con += prob[:, self.con].tolist()
        return np.array(ent), np.array(con)


def check(article, sources, nli, threshold=0.5):
    sents = sentences(article)
    premises = [snippet(s['text']) for s in sources]
    src_text = ' '.join(premises + [s['headline'] for s in sources])
    res = {'n_sentences': len(sents), 'n_sources': len(sources)}
    if sents and premises:
        pairs = [(p, strip_citations(s)) for s in sents for p in premises]
        ent, con = nli.predict(pairs)
        ent, con = ent.reshape(len(sents), len(premises)), con.reshape(len(sents), len(premises))
        sup = ent.max(1) >= threshold
        contra = ~sup & (con.max(1) >= threshold)
        res.update(supported_share=float(sup.mean()), contradicted_share=float(contra.mean()),
                   unverified_share=float((~sup & ~contra).mean()))
        cited_ok = cited = 0
        for i, s in enumerate(sents):
            ids = [int(x) - 1 for x in CITE.findall(s)]
            if ids:
                cited += 1
                cited_ok += any(0 <= j < len(premises) and ent[i, j] >= threshold for j in ids)
        res.update(cited_share=cited / len(sents), citation_precision=cited_ok / cited if cited else float('nan'))
    else:
        res.update(supported_share=float('nan'), contradicted_share=float('nan'), unverified_share=float('nan'),
                   cited_share=float('nan'), citation_precision=float('nan'))
    art = strip_citations(article)
    nums = numbers(art)
    res['unsupported_numbers'] = sorted(nums - numbers(src_text))
    res['number_share_unsupported'] = len(res['unsupported_numbers']) / len(nums) if nums else 0.0
    quotes = [q for q in QUOTE.findall(art) if len(q.split()) >= 4]
    src_norm = norm(src_text)
    res['unsupported_quotes'] = [q for q in quotes if norm(q) not in src_norm]
    res['n_quotes'] = len(quotes)
    return res
