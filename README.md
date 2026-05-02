# Advanced Information Retrieval System: Implementation & Evaluation

## 1. Introduction to the Problem Setting

Information Retrieval (IR) systems represent the foundational technology behind search engines, designed to satisfy a user's information need by extracting highly relevant documents from a massive, unstructured corpus. The classical baseline for such systems is the Vector Space Model (VSM) paired with Term Frequency-Inverse Document Frequency (TF-IDF) weighting.

In this traditional model, documents and queries are mapped into a high-dimensional sparse vector space where each unique word represents an independent axis. Relevance is then calculated geometrically, typically using Cosine Similarity to measure the angle between the query vector and document vectors. While mathematically elegant, highly scalable, and efficient, this baseline relies entirely on exact lexical matching. It inherently assumes that words are independent of one another and ignores the underlying semantic meaning of the text.

This project explores the development and rigorous evaluation of a classical IR pipeline, diagnoses its theoretical limitations when applied to a highly specialized scientific dataset, and proposes advanced, semantic-aware methodologies (such as Latent Semantic Analysis, Word Embeddings, and Graph Ranking) to significantly improve retrieval accuracy and robustness.

## 2. Steps of Execution

Before running the evaluation pipelines, ensure your environment is configured correctly.

**1. Install Required Libraries and NLP Models:**
Execute the following commands to install the necessary Python packages and download the required NLTK/spaCy background models:

```bash
pip install nltk matplotlib spacy scikit-learn numpy scipy
python -m nltk.downloader punkt_tab
python -m nltk.downloader punkt
python -m nltk.downloader stopwords
python -m nltk.downloader wordnet
python -m spacy download en_core_web_sm
```

**2. Set Matplotlib Environment Variable:**
To ensure the automated evaluation scripts do not pause execution by attempting to open interactive GUI windows for plots (which can cause `_tkinter.TclError` in headless environments), enforce a non-interactive backend:

* **Windows (PowerShell):** `$env:MPLBACKEND="Agg"`
* **Linux/macOS:** `export MPLBACKEND="Agg"`

**3. Running the LSA Pipeline:**
We have implemented a robust execution pipeline for the Latent Semantic Analysis (LSA) approach that supports both single-run and batch-run modes.

* **Command Mode (Single Run):**
  Run a single configuration by specifying the number of SVD components (e.g., 150):
  ```bash
  python main_lsa.py -mode command -n_components 150 -dataset cranfield/ -out_folder output/
  ```

* **Batch Mode (Automated Hyperparameter Sweep):**
  Run a sequence of tests defined in a batch configuration file:
  ```bash
  python main_lsa.py -mode batch -batch_file test/batch_tests_lsa.txt
  ```

* **Outputs:** Both modes will automatically print an ASCII table of results to the terminal and append the metrics to `output/lsa_metrics_log.txt` and `output/lsa_metrics_log.json`.

**4. Running the ESA Pipeline:**
We have implemented a highly optimized execution pipeline for the Explicit Semantic Analysis (ESA) approach, featuring integrated OOV spell-checking and semantic query auto-completion.

* **Command Mode (Single Run):**
  Run a single configuration specifying the number of explicit concepts and enabling spell-check:
  ```bash
  python main_esa.py -mode command -n_concepts 300 -spellcheck -seed 42 -dataset cranfield/ -out_folder output/
  ```

* **Batch Mode (Automated Hyperparameter Sweep):**
  Run a sequence of tests defined in a batch configuration file:
  ```bash
  python main_esa.py -mode batch -batch_file test/batch_tests_esa.txt
  ```

* **Semantic Auto-Completion Demo:**
  Compare traditional lexical prefix matching against ESA concept-based semantic suggestions:
  ```bash
  python main_esa.py -mode autocomplete -prefix "aero" -n_concepts 300 -seed 42
  ```

**5. Generating the External Knowledge Base (For Wiki-ESA):**

Before running the Wikipedia-ESA approach, generate the knowledge base artifacts.

* **Generate a Synthetic Knowledge base for quick testing**
```bash
python generate_wiki_kb.py -terms 10000 -concepts 2000 -out wiki_kb/
```

* **Or, process a massive Wikipedia Dump (streams the first 5000 articles)**
```bash
python generate_wiki_kb.py -input enwiki-latest-pages-articles.xml.bz2 -limit 5000 -min_df 5 -out wiki_kb/
```

**6. Running the Wikipedia-Based ESA Pipeline:**

* **Command Mode**
```bash
python main_esa_wiki.py -mode command -wiki_path wiki_kb/ -spellcheck -dataset cranfield/ -out_folder output/
```

* **Batch Mode**
```bash
python main_esa_wiki.py -mode batch -batch_file test/batch_tests_esa_wiki.txt
```

* **External Semantic Auto-Completion Demo**
```bash 
python main_esa_wiki.py -mode autocomplete -prefix "mach" -wiki_path wiki_kb/
```

## 3. Limitations of the Basic Vector Space Model (VSM)

Through rigorous baseline testing, several critical theoretical limitations of the basic TF-IDF Vector Space Model were identified. These limitations stem from its inability to understand context, meaning, or structural word relationships.

| Limitation | Description | Cranfield Dataset Example | 
| :--- | :--- | :--- | 
| **Bag-of-Words Assumption (Loss of Syntax)** | VSM treats documents as unordered sets of words, stripping away phrasing, syntax, and word order. | The phrases *"boundary layer"* (a crucial aerodynamic concept) and *"layer boundary"* are treated as mathematically identical, losing their specific physical meaning. | 
| **Inability to Handle Synonymy** | VSM relies exclusively on exact token matching. If a query uses a word, but a relevant document uses a synonym, it registers zero similarity. | A user queries *"airflow speed"*. A highly relevant document (e.g., Doc ID 1) exclusively uses the words *"stream"* and *"velocity"*. The VSM fails to link these identical concepts. | 
| **Inability to Handle Polysemy** | VSM conflates different meanings of the exact same word into a single dimensional axis, ignoring context. | The word *"pitch"* is treated identically whether a document is discussing an aircraft's nose-up/down aerodynamic rotation or the acoustic frequency of a sound. | 
| **The Zero-Result (OOV) Problem** | When a query contains an Out-of-Vocabulary (OOV) term, the system fails to map it to the vector space, resulting in ignored terms or zero results. | If a user queries *"UFO saucer flight trajectory"*, the system silently drops the OOV terms (*"UFO"*, *"saucer"*) and returns irrelevant documents generally related to aircraft *"flight trajectory"*. | 

## 4. Proposed Approaches & Architecture

To address the shortcomings of the exact-match VSM, we propose, implement, and rigorously evaluate the following advanced IR methodologies.

### Execution Modes & Global Logging Architecture

To ensure rigorous methodology and reproducible research, all proposed approaches are built on top of a standardized execution pipeline supporting two primary modes:

1. **Command Mode:** Single-execution mode where hyperparameters (e.g., dimensions, thresholds) are passed directly via command-line arguments for quick testing and debugging.
2. **Batch Mode:** Automated hyperparameter sweeping. The system reads a `.txt` file containing lists of configurations, systematically executes them, and aggregates the results.

* **Automated Logging:** Regardless of the execution mode, all metrics (P@k, R@k, F0.5@k, MAP, nDCG, MRR) and runtime benchmarks (Preprocessing, Indexing, Ranking times) are automatically formatted into an ASCII table in the terminal and appended to both `.txt` and `.json` log files for safe tracking.

### Methodologies

#### 1. Latent Semantic Analysis (LSA)
* **Approach:** Applies Singular Value Decomposition (SVD) to the sparse TF-IDF matrix. This compresses the high-dimensional space into a dense, lower-dimensional latent space. 
* **Benefits:** By projecting words that frequently co-occur into the same dimensions, LSA successfully overcomes **synonymy** and matrix sparsity, allowing conceptual matching even without exact keyword overlap.
* **Implementation Improvements:** * *Memory Efficiency:* The underlying TF-IDF vectorization was completely rewritten to utilize `scipy.sparse.lil_matrix` and `csr_matrix`. This completely prevents the catastrophic RAM overflow that occurs when attempting to allocate dense matrices for thousands of vocabulary words across thousands of documents.
  * *Deterministic Reproducibility:* To guarantee the scientific rigor of our hyperparameter testing, the SVD solver is seeded (`random_state=42`), ensuring that metric evaluation is perfectly reproducible across identical batch runs despite the randomized nature of fast SVD algorithms.

#### 2. Explicit Semantic Analysis (ESA)
* **Approach:** Maps terms and documents to a high-dimensional space of explicit, human-readable concepts. In this implementation, a deterministically seeded subset of the Cranfield corpus itself serves as the external "Explicit Concept" knowledge base, projecting queries and documents into a conceptual semantic space ($X_{ESA} = X_{TFIDF} \cdot T_{KB}$).
* **Benefits:** Bridges the lexical gap by grounding queries in explicit domain knowledge. Instead of matching exact words, it matches the overlapping *concepts* discussed in both the query and the document (e.g., automatically linking "Mach" to "Velocity" if they frequently share concept documents).
* **Implementation Improvements:**
  * *Robustness to Spelling Errors:* Features an integrated Out-Of-Vocabulary (OOV) interception layer. If a query term is missing from the index, the system uses Levenshtein edit distance to automatically correct it to the closest, most frequent domain term (optimized to restrict candidate length differences to $\le 2$) prior to ESA vectorization.
  * *Semantic Query Auto-Completion:* Introduces a real-time auto-completion engine that contrasts traditional frequency-based lexical prefix matching against ESA-driven semantic suggestions. Typing a prefix not only retrieves lexical matches but also retrieves terms sharing the highest conceptual cosine similarity in the knowledge base.
  * *Computational Efficiency:* Dense matrix projections across thousands of concepts are computationally expensive; to maintain fast ranking speeds, the pipeline heavily utilizes optimized sparse representations (`csr_matrix`) up until the final vector dot product.

*(Additional approaches such as Word Embeddings and Graph-Based Ranking will be detailed here as they are integrated.)*


## 5. Dataset Description

Experimentation and evaluation are conducted on the **Cranfield Dataset**, a standard IR benchmark collection.

* **Domain:** Aerodynamics and Aeronautical Engineering.
* **Documents:** 1,400 scientific abstracts (`cran_docs.json`).
* **Queries:** 225 standard test queries (`cran_queries.json`).
* **Relevance Judgments:** Expert-annotated ground-truth mappings (`cran_qrels.json`) indicating which documents are relevant to which queries (on a scale of 1 to 4).

## 6. Results & Comparative Study

### 6.1 Baseline: Classical Vector Space Model (TF-IDF)
The initial baseline system was evaluated across all queries using exact-match TF-IDF Cosine Similarity. The results at a cutoff of $k=10$ and globally are as follows:

| Metric | Value @ k=10 | Global Value |
| :--- | :--- | :--- |
| **Precision** | 0.2769 | -- |
| **Recall** | 0.3933 | -- |
| **F0.5-score** | 0.2816 | -- |
| **MAP** | 0.3232 | **0.3675** |
| **nDCG** | 0.4555 | -- |
| **MRR** | 0.7288 | **0.7327** |

### 6.2 Proposed Approach: Latent Semantic Analysis (LSA)
To find the optimal latent dimensionality, a comprehensive batch sweep was executed from 10 to 1,000 SVD components to observe how dimensionality impacts retrieval.

