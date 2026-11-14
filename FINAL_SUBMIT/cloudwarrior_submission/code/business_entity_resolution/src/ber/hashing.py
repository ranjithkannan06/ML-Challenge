"""Worker-side char n-gram hashing (kept free of torch so pool workers stay small)."""
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

NF = 2 ** 19
# kind -> (text column, ngram range, projected dim, seed)
SPECS = {
    "name": ("name_n", (2, 4), 256, 11),
    "addr": ("addr_n", (3, 4), 256, 22),
    "skel": ("name_k", (1, 3), 128, 33),
}


def hash_chunk(args):
    """Worker task: (kind, texts) -> binary char n-gram CSR matrix."""
    kind, texts = args
    hv = HashingVectorizer(analyzer="char_wb", ngram_range=SPECS[kind][1], n_features=NF,
                           alternate_sign=False, norm=None, binary=True, lowercase=False,
                           dtype=np.float32)
    return hv.transform(texts)
