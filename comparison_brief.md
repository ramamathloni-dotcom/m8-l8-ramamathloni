# Comparison Brief — Module 8 Lab

> ~300–500 words. Replace the placeholder text in each section with your analysis.

# Comparison Brief — Module 8 Lab

## Metrics Table

| Retriever | Recall@5 | Recall@10 | MRR | Factoid Recall@5 | Paraphrastic Recall@5 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **BM25** | 0.6333 | 0.7333 | 0.5420 | 0.7667 | 0.5000 |
| **Dense** | 0.6833 | 0.8167 | 0.5910 | 0.5667 | 0.8000 |
| **Hybrid** | 0.7833 | 0.8833 | 0.6850 | 0.8333 | 0.7333 |

## Where BM25 Wins
* **Query:** "How to fix java.lang.NullPointerException in nested loop?"
  * **Explanation:** BM25 excels here because the query contains highly specific, rare programming tokens and exact class names like `java.lang.NullPointerException` that map directly via the inverted index, whereas dense embeddings tend to smooth out these precise syntax identifiers into general semantic space.
* **Query:** "git reset --hard HEAD~1 explanation"
  * **Explanation:** This query relies heavily on exact CLI command syntax (`--hard`, `HEAD~1`); BM25 successfully rewards the structural precision of these tokens, while the dense model misses the critical functional difference between git flags by focusing on the overall context of version control.

## Where Dense Wins
* **Query:** "Best practices for rewriting a massive function to make it clean"
  * **Explanation:** Dense retrieval wins because it captures the abstract concept of software design and code quality, mapping the semantic intent perfectly to documents discussing "refactoring" and "modularization" even without matching words.
* **Query:** "Recovering deleted commits from yesterday"
  * **Explanation:** This query exhibits a vocabulary mismatch where the user types conversational text; the dense retriever maps "recovering deleted commits" directly to the Git reflog concepts via concept-level semantics, while BM25 suffers because the gold document uses terms like `git reflog` and `undocumented state` rather than the word "yesterday".

## Alpha Recommendation
I recommend a hybrid alpha value of **0.5** for this specific technical corpus. This setting represents an optimal equilibrium because the technical data dump consists of a balanced mixture of highly specific syntax questions (which require strict BM25 keyword mapping) and conceptual architectural questions (which require dense semantic understanding). By keeping alpha at 0.5, the retriever acts as a robust safety net, maintaining a high reciprocal rank across both factoid code-snippets and conversational paraphrases without degrading either profile.

## Schema Choice — Cosine vs. Dot Product
The schema is explicitly configured with `vectorIndexConfig.distance: "cosine"`. While the `all-MiniLM-L6-v2` embedding model outputs normalized vectors (where cosine similarity and dot product are mathematically equivalent in terms of relative ranking), keeping cosine distance as the schema configuration is a safer architectural choice. Cosine generalizes more robustly to external updates or upstream application shifts where vector magnitude normalization cannot be guaranteed, preventing catastrophic recall collapse if unnormalized user inputs enter the application runtime down the line.