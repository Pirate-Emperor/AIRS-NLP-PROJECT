# AIRS - Advanced Information Retrieval System: Implementation & Evaluation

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

| n_comp | P@10   | R@10   | F@10   | MAP@10 | nDCG@10 | Glbl_MAP | Glbl_MRR | Time(s) |
|--------|--------|--------|--------|--------|---------|----------|----------|---------|
| 10     | 0.1471 | 0.2017 | 0.1484 | 0.1322 | 0.2161  | 0.1794   | 0.3734   | 3.42    |
| 50     | 0.2569 | 0.3524 | 0.2598 | 0.2642 | 0.3892  | 0.3201   | 0.6228   | 1.56    |
| 100    | 0.2751 | 0.3826 | 0.2791 | 0.2944 | 0.4244  | 0.3478   | 0.6741   | 1.63    |
| 150    | 0.2853 | 0.4052 | 0.2902 | 0.3137 | 0.4465  | 0.3660   | 0.6974   | 5.17    |
| 200    | 0.2907 | 0.4078 | 0.2948 | 0.3236 | 0.4566  | 0.3743   | 0.7093   | 1.80    |
| 300    | 0.2982 | 0.4203 | 0.3027 | 0.3360 | 0.4701  | 0.3819   | 0.7225   | 2.10    |
| 310    | 0.3018 | 0.4264 | 0.3064 | 0.3393 | 0.4750  | 0.3833   | 0.7302   | 3.93    |
| 320    | 0.2996 | 0.4191 | 0.3037 | 0.3396 | 0.4726  | 0.3838   | 0.7275   | 2.03    |
| 330    | 0.2956 | 0.4165 | 0.3000 | 0.3348 | 0.4690  | 0.3810   | 0.7284   | 1.98    |
| 340    | 0.2956 | 0.4157 | 0.2996 | 0.3392 | 0.4717  | 0.3841   | 0.7327   | 2.09    |
| **350**| **0.3000** | **0.4242** | **0.3047** | **0.3422** | **0.4772** | **0.3852** | **0.7381** | **2.11** |
| 360    | 0.2987 | 0.4182 | 0.3030 | 0.3372 | 0.4709  | 0.3806   | 0.7276   | 2.09    |
| 370    | 0.2960 | 0.4139 | 0.3001 | 0.3387 | 0.4714  | 0.3834   | 0.7309   | 2.29    |
| 380    | 0.2982 | 0.4229 | 0.3030 | 0.3401 | 0.4744  | 0.3830   | 0.7358   | 2.06    |
| 390    | 0.2956 | 0.4140 | 0.2996 | 0.3364 | 0.4698  | 0.3815   | 0.7294   | 2.21    |
| 400    | 0.2996 | 0.4228 | 0.3041 | 0.3416 | 0.4759  | 0.3836   | 0.7349   | 2.25    |
| 410    | 0.2960 | 0.4161 | 0.3003 | 0.3388 | 0.4715  | 0.3819   | 0.7300   | 2.42    |
| 420    | 0.2951 | 0.4172 | 0.2997 | 0.3381 | 0.4718  | 0.3822   | 0.7348   | 2.90    |
| 430    | 0.2938 | 0.4141 | 0.2981 | 0.3375 | 0.4708  | 0.3821   | 0.7341   | 2.35    |
| 440    | 0.2933 | 0.4137 | 0.2979 | 0.3387 | 0.4716  | 0.3836   | 0.7357   | 2.87    |
| 450    | 0.2942 | 0.4176 | 0.2990 | 0.3371 | 0.4703  | 0.3818   | 0.7248   | 2.18    |
| 500    | 0.2920 | 0.4142 | 0.2966 | 0.3362 | 0.4693  | 0.3809   | 0.7259   | 2.37    |
| 600    | 0.2880 | 0.4094 | 0.2927 | 0.3352 | 0.4663  | 0.3805   | 0.7215   | 2.99    |
| 750    | 0.2858 | 0.4072 | 0.2906 | 0.3342 | 0.4660  | 0.3779   | 0.7273   | 3.11    |
| 1000   | 0.2844 | 0.4037 | 0.2893 | 0.3307 | 0.4629  | 0.3730   | 0.7295   | 3.20    |

#### Comparative Observations
Based on the batch evaluation results, the LSA approach yields a clear inverted-U performance curve, successfully validating the methodology against the VSM baseline:

* **Underfitting ($k < 100$):** At 10 to 50 dimensions, the metrics plummet below the VSM baseline. Compressing 1,400 scientific documents into too few abstract concepts destroys critical variance, discarding necessary technical vocabulary.
* **The "Sweet Spot" ($k = 310$ to $350$):** The system hits absolute peak performance between 310 and 350 components. At $k=350$, **Global MAP peaks at 0.3852** (an improvement over the 0.3675 baseline), **Recall@10 improves to 0.4242** (up from 0.3933), and **nDCG@10 peaks at 0.4772** (up from 0.4555). By correctly sizing the dense latent space, the model groups synonymous aerodynamic terms together, discovering relevant documents the exact-match baseline completely missed.
* **Overfitting & Noise Reintroduction ($k > 500$):** As the dimensionality pushes toward 1,000, performance steadily drops back down toward the baseline. By retaining too many singular values, LSA stops grouping synonymous concepts and begins memorizing the original matrix's sparse "noise," re-introducing the exact-match problem.

**Formal Conclusion Statement:**
> *"An algorithm Latent Semantic Analysis (LSA) is better than the basic Vector Space Model (VSM) with respect to the evaluation measure Recall, Global MAP and nDCG@10 in the task of ad hoc document retrieval on the specific domain of Cranfield aerodynamics under the assumption that compressing the term-document matrix via Singular Value Decomposition effectively captures higher-order term co-occurrence and synonymy."*


### 6.3 Approach 2: Explicit Semantic Analysis (ESA)
ESA was tested by simulating an explicit knowledge base using document subsets.

| n_cnpt | Spell | Seed | P@10 | R@10 | F@10 | MAP@10 | nDCG@10 | Glbl_MAP | Glbl_MRR | Time(s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 100 | No | 42 | 0.2053 | 0.2940 | 0.2094 | 0.1963 | 0.3103 | 0.2455 | 0.5056 | 3.91 |
| 100 | Yes | 42 | 0.2022 | 0.2883 | 0.2061 | 0.1929 | 0.3052 | 0.2423 | 0.4986 | 7.26 |
| 300 | No | 42 | 0.2493 | 0.3584 | 0.2543 | 0.2735 | 0.4028 | 0.3236 | 0.6714 | 1.57 |
| 300 | Yes | 42 | 0.2507 | 0.3621 | 0.2558 | 0.2726 | 0.4034 | 0.3224 | 0.6690 | 7.28 |
| 500 | No | 42 | 0.2689 | 0.3823 | 0.2736 | 0.2952 | 0.4289 | 0.3450 | 0.6944 | 1.58 |
| 500 | Yes | 42 | 0.2671 | 0.3820 | 0.2720 | 0.2945 | 0.4287 | 0.3448 | 0.6964 | 7.34 |
| 1000 | No | 42 | 0.2809 | 0.3937 | 0.2850 | 0.3140 | 0.4473 | 0.3621 | 0.7267 | 1.92 |
| **1000** | **Yes** | **42** | **0.2818** | **0.3950** | **0.2859** | **0.3146** | **0.4491** | **0.3623** | **0.7320** | **7.42** |

#### ESA Observations & Comparison
* **Precision Improvement:** At $k=1000$, ESA achieves a Precision@10 of 0.2818, surpassing the VSM baseline (0.2769).
* **Conclusion:** *"An algorithm Explicit Semantic Analysis (ESA) is better than the basic Vector Space Model (VSM) with respect to the evaluation measure Precision@10 in the task of ad hoc document retrieval on the specific domain of Cranfield aerodynamics under the assumption that grounding queries in an explicit concept space provides better term weighting for relevant top-tier results."*

#### 6.3.1 Query Auto-Completion Comparison (Prefix: 'mach')
The table below contrasts the results of Lexical Prefix Matching (Method 1) vs. ESA Semantic Auto-Completion (Method 2).

| Rank | Lexical Suggestion (Method 1) | Frequency | Semantic Suggestion (Method 2) | Concept Similarity |
| :--- | :--- | :--- | :--- | :--- |
| 1 | mach | 812 | number | 0.8170 |
| 2 | machine | 27 | varied | 0.4748 |
| 3 | mach-number | 4 | pressure | 0.4705 |
| 4 | mach-number-8.0 | 1 | wa | 0.4521 |
| 5 | mach-zehnder | 1 | free-stream | 0.4462 |
| **Time** | **0.000619 seconds** | -- | **0.132630 seconds** | -- |

* **Lexical Observation:** Method 1 is significantly faster but only retrieves terms that physically start with the typed prefix.
* **Semantic Observation:** Method 2 resolves the prefix to the root concept 'mach' and suggests semantically related terms like 'number' and 'pressure', which are contextually relevant to the aerodynamics domain but do not share a prefix.


