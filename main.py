import argparse
import random
import numpy as np

from download_data import load_vectors

DELTA = 0.05


def cosine_similarity(a: np.array, b: np.array) -> float:
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    similarity = dot_product / (norm_a * norm_b)
    return similarity


def cosine_similarity_matrix(vector: np.array, matrix: np.array) -> np.array:
    dot_product = np.dot(matrix, vector)
    norm_vector = np.linalg.norm(vector)
    norm_array = np.linalg.norm(matrix, axis=1)
    similarity = dot_product / (norm_vector * norm_array)
    return similarity


def get_semantle_similarity(a: np.array, b: np.array) -> float:
    return cosine_similarity(a, b) * 100


def get_semantle_similarity_matrix(vector: np.array, matrix: np.array) -> np.array:
    return cosine_similarity_matrix(vector, matrix) * 100


def print_remaining_string(words_ary: np.array):
    print(f"--------- remaining solutions: {len(words_ary):,} ---------")


def main():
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
    while not done:
        # get similarity from Semantle and input here
        current_similarity = float(input("Similarity = "))

        # calculate similarities with word universe
        similarities = get_semantle_similarity_matrix(current_v, vectors)

        # sort words and vectors by closest to the current similarity
        sort_order = np.argsort(np.abs(similarities - current_similarity))
        words = words[sort_order]
        vectors = vectors[sort_order]

        # limit to the ones that are close
        n_keep = sum((similarities > current_similarity - DELTA) & (similarities < current_similarity + DELTA))
        words = words[:n_keep]
        vectors = vectors[:n_keep]

        # guess the first one in the list (or one of the next 5)
        print_remaining_string(words)
        print(f"Recommended guess: {words[0]}")
        response = 0
        #if input("See alternatives? (<Enter> for no) "):
        #    print(f"alternatives: {[(i, x) for i, x in enumerate(words[:6])]}")
        #    response = int(input("Used recommendation? (<Enter> for recommendation, or 1-5 for index of alternative) "))
        #else:
        #    response = 0
        current_word = words[response]
        current_v = vectors[response]

        # input any value if the guess was correct
        done = bool(input("Success? (<Enter> for no, anything for yes) "))


if __name__ == "__main__":
    main()
