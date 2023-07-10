import os
import pickle
from functools import cache

import gdown
import numpy as np


#DOWNLOAD_URL = "https://drive.google.com/file/d/0B7XkCwpI5KDYNlNUTTlSS21pQmM/edit"
DOWNLOAD_URL = "https://drive.google.com/uc?id=1hJVHw0gdh9itJBtAn8ZPJGxP2jRe332k"
DOWNLOAD_PATH = os.path.join("./data", "GoogleNews-vectors-negative300.bin")


def download_data():
    gdown.download(DOWNLOAD_URL, DOWNLOAD_PATH)


@cache
def load_vectors(is_retry: bool = False) -> tuple[np.array, np.array]:
    try:
        with open(DOWNLOAD_PATH, "rb") as f:
            words, vectors = pickle.load(f)
    except FileNotFoundError as e:
        if not is_retry:
            download_data()
            return load_vectors(is_retry=True)
        raise e
    return np.array(words), vectors
