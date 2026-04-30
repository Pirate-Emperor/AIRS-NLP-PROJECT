# Advanced Information Retrieval System: Implementation & Evaluation

## 1. Introduction to the Problem Setting

Information Retrieval (IR) systems represent the foundational technology behind search engines, designed to satisfy a user's information need by extracting highly relevant documents from a massive, unstructured corpus. The classical baseline for such systems is the Vector Space Model (VSM) paired with Term Frequency-Inverse Document Frequency (TF-IDF) weighting.

In this traditional model, documents and queries are mapped into a high-dimensional sparse vector space where each unique word represents an independent axis. Relevance is then calculated geometrically, typically using Cosine Similarity to measure the angle between the query vector and document vectors. While mathematically elegant, highly scalable, and efficient, this baseline relies entirely on exact lexical matching. It inherently assumes that words are independent of one another and ignores the underlying semantic meaning of the text.

This project explores the development and rigorous evaluation of a classical IR pipeline, diagnoses its theoretical limitations when applied to a highly specialized scientific dataset, and proposes advanced, semantic-aware methodologies (such as Latent Semantic Analysis, Word Embeddings, and Graph Ranking) to significantly improve retrieval accuracy and robustness.

## 2. Steps of Execution

Before running the evaluation pipelines, ensure your environment is configured correctly.

