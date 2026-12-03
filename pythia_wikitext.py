"""Read the pinned WikiText-2 raw corpus from local Parquet files."""

import hashlib
from pathlib import Path
from random import Random
import re
import unicodedata

import torch

from pythia_experiment import sha256


DATA_DIR = Path(__file__).resolve().parent / "out" / "wikitext-2-raw-v1"
REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
HASHES = {
    "train": "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
    "validation": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
    "test": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
}
TITLE = re.compile(r"= ([^=].*?) =")
ARTICLE_COUNTS = {"train": 600, "validation": 60, "test": 60}
SUBSET_SEED = 20261127


def read_articles(directory, split):
    import pyarrow.parquet as parquet

    path = directory / f"{split}-00000-of-00001.parquet"
    if not path.is_file() or sha256(path) != HASHES[split]:
        raise ValueError(f"Missing or mismatched pinned WikiText-2 file: {path}. See PYTHIA_EXPERIMENTS.md.")
    rows = parquet.read_table(path, columns=["text"])["text"].to_pylist()
    articles, lines = [], []
    title = None
    for i, row in enumerate(rows):
        heading = TITLE.fullmatch(row.strip())
        # Top-level article titles have blank rows on both sides. Isolated
        # equals signs in tables and formulas otherwise mimic this heading syntax.
        if heading and (i == 0 or i + 1 == len(rows) or rows[i - 1].strip() or rows[i + 1].strip()):
            heading = None
        if heading:
            if title is not None:
                articles.append((title, "".join(lines)))
            title = unicodedata.normalize("NFKC", heading[1]).casefold()
            lines = []
        elif title is None and row.strip():
            raise ValueError(f"WikiText-2 {split} contains nonempty text before its first title.")
        if title is not None:
            lines.append(row if row.endswith("\n") else row + "\n")
    if title is not None:
        articles.append((title, "".join(lines)))
    if len(articles) != ARTICLE_COUNTS[split] or len({title for title, _ in articles}) != len(articles):
        raise ValueError(f"Could not identify unique article titles in WikiText-2 {split}.")
    return articles


def load_wikitext(tokenizer, directory, *, splits=("train", "validation"), train_cap=None):
    directory = Path(directory)
    records = {split: read_articles(directory, split) for split in splits}
    title_sets = [{title for title, _ in articles} for articles in records.values()]
    if len(set.union(*title_sets)) != sum(map(len, title_sets)):
        raise ValueError("WikiText-2 splits share normalized article titles.")
    output, summaries = {}, {}
    for split, articles in records.items():
        titles, texts = zip(*articles)
        ids = tokenizer(list(texts), add_special_tokens=False, verbose=False).input_ids
        selected = list(range(len(ids)))
        if split == "train" and train_cap is not None:
            Random(SUBSET_SEED).shuffle(selected)
            kept, remaining = [], train_cap
            for i in selected:
                if len(ids[i]) <= remaining:
                    kept.append(i)
                    remaining -= len(ids[i])
            selected = sorted(kept)
        if not selected:
            raise ValueError("Corpus selection yielded no articles.")
        output[split] = [torch.tensor(ids[i], dtype=torch.long) for i in selected]
        summaries[split] = {"source_sha256": HASHES[split], "source_articles": len(titles),
                            "articles": len(selected), "tokens": sum(map(len, output[split])),
                            "selection_sha256": hashlib.sha256("\n".join(titles[i] for i in selected).encode()).hexdigest()}
    metadata = {"corpus": "Salesforce/wikitext / wikitext-2-raw-v1", "corpus_revision": REVISION,
                "article_splits": summaries, "train_token_cap": train_cap,
                "subset_seed": SUBSET_SEED if train_cap is not None else None}
    return output, metadata


def document_schedule(documents, block_size, steps, batch_size, seed):
    # Draw uniformly from all valid starts, then map each rank to its article offset.
    lengths = torch.tensor([len(doc) for doc in documents], dtype=torch.long)
    ends = (lengths - block_size).clamp_min(0).cumsum(0)
    if ends[-1] < 1:
        raise ValueError("No article is long enough for one training window.")
    ranks = torch.randint(int(ends[-1]), (steps, batch_size), generator=torch.Generator().manual_seed(seed))
    indices = torch.searchsorted(ends, ranks, right=True)
    starts = lengths.cumsum(0) - lengths
    first_rank = torch.cat((ends[:1].new_zeros(1), ends[:-1]))
    return starts[indices] + ranks - first_rank[indices]
