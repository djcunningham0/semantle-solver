# Semantle solver

Solver for the [Semantle](https://semantle.com) word game, where the player guesses a word based on semantic similarity to previous guesses.
The solver uses cosine similarity of word2vec embeddings to triangulate towards the most likely solution.

I haven't run a thorough simulation, but with a small sample size the solver usually gets the right answer in three guesses, sometimes four, and rarely two.
