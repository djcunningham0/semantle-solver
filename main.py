import argparse
import random
import numpy as np
from numpy.linalg import norm

from download_data import load_vectors

DELTA = 0.05


def semantle_similarities(vector: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity of `vector` to each row of `matrix`, on Semantle's 0-100 scale."""
    cos_sim = matrix @ vector / (norm(matrix, axis=1) * norm(vector))
    return cos_sim * 100


def print_remaining_string(words_ary: np.ndarray):
    print(f"--------- remaining solutions: {len(words_ary):,} ---------")


def solve() -> int:
    parser = argparse.ArgumentParser(description="Solve a Semantle puzzle.")
    parser.add_argument(
        "word",
        nargs="?",
        help="initial guess (defaults to a random word)",
    )
    args = parser.parse_args()

    words, vectors = load_vectors()

    if args.word is None:
        current_idx = random.randint(0, len(words) - 1)
    else:
        matches = np.flatnonzero(words == args.word.lower())
        if len(matches) == 0:
            parser.error(f"word not found in vocabulary: {args.word!r}")
        current_idx = matches[0]

    current_guess = words[current_idx]
    current_v = vectors[current_idx]
    print_remaining_string(words)
    print(f"current guess: {current_guess}")

    done = False
    n_guesses = 1
    while not done:
        # get similarity from Semantle and input here
        try:
            current_similarity = float(input("Similarity = "))
            if current_similarity == 100:
                print(f"\nSucceeded after {n_guesses} guesses!")
                return n_guesses

        except KeyboardInterrupt:
            # user enters Ctrl-C to exit
            print(f"\nExited after {n_guesses} guesses.")
            return n_guesses

        except ValueError:
            # user entered invalid value for similarity
            continue

        # calculate similarities with word universe
        similarities = semantle_similarities(current_v, vectors)

        # sort words and vectors by closest to the current similarity
        sort_order = np.argsort(np.abs(similarities - current_similarity))
        words = words[sort_order]
        vectors = vectors[sort_order]

        # limit to the ones that are close
        n_keep = sum(
            (similarities > current_similarity - DELTA)
            & (similarities < current_similarity + DELTA)
        )
        words = words[:n_keep]
        vectors = vectors[:n_keep]

        # guess the first one in the list
        print_remaining_string(words)
        try:
            print(f"Next guess: {words[0]}")
        except IndexError:
            # no close matches remaining
            print(f"\nNo close matches remaining. Failed after {n_guesses} guesses.")
            return n_guesses

        current_word = words[0]
        current_v = vectors[0]
        n_guesses += 1


if __name__ == "__main__":
    solve()
