import json
import os
import argparse
import numpy as np
from scipy.sparse import lil_matrix, save_npz
import math
import time
import bz2
import xml.etree.ElementTree as ET
import re
import sys

def print_progress(iteration, total, start_time, prefix='Progress:', length=40):
    """
    Call in a loop to create a terminal progress bar with time estimation.
    """
    if total == 0: return
    percent = ("{0:.1f}").format(100 * (iteration / float(total)))
    filled_length = int(length * iteration // total)
    bar = '█' * filled_length + '-' * (length - filled_length)
    
    elapsed = time.time() - start_time
    est_total = (elapsed / iteration) * total if iteration > 0 else 0
    remaining = est_total - elapsed
    
    elapsed_m, elapsed_s = divmod(int(elapsed), 60)
    rem_m, rem_s = divmod(int(remaining), 60)
    
    sys.stdout.write(f'\r{prefix} |{bar}| {percent}% [{elapsed_m:02d}:{elapsed_s:02d}<{rem_m:02d}:{rem_s:02d}]')
    sys.stdout.flush()
    if iteration >= total:
        print()

def clean_text(text):
    """Simple regex to remove some wikicode and non-alphanumeric chars."""
    text = re.sub(r'\{\{.*?\}\}', '', text, flags=re.DOTALL) 
    text = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]+)\]\]', r'\1', text) 
    text = re.sub(r'[^a-zA-Z\s]', '', text) 
    return text.lower()

def generate_synthetic_data(num_terms=10000, num_concepts=2000):
    """
    Generates a large-scale synthetic knowledge base for ESA testing.
    """
    print(f"[INFO] Generating Synthetic KB: {num_terms} terms, {num_concepts} concepts...")
    
    vocab = {f"word_{i}": i for i in range(num_terms)}
    matrix = lil_matrix((num_terms, num_concepts), dtype=np.float32)
    
    start_synth = time.time()
    for c in range(num_concepts):
        num_words_in_concept = np.random.randint(20, 51)
        word_indices = np.random.choice(num_terms, num_words_in_concept, replace=False)
        for w_idx in word_indices:
            matrix[w_idx, c] = np.random.uniform(0.1, 1.0)
        print_progress(c + 1, num_concepts, start_synth, prefix='Generating Concepts:')
            
    return vocab, matrix.tocsr()

def process_wikipedia_dump(file_path, limit=5000, min_df=5):
    """
    Streams a 23GB+ .xml.bz2 Wikipedia dump and extracts concepts.
    Uses a two-pass approach to build the TF-IDF matrix without RAM crashes.
    """
    print(f"[INFO] Streaming Wikipedia dump: {file_path} (Limit: {limit} articles)...")
    
    term_counts = {} 
    vocab = {}
    article_data = [] 

    
    count = 0
    start_pass1 = time.time()
    with bz2.BZ2File(file_path, 'rb') as xml_file:
        context = ET.iterparse(xml_file, events=('end',))
        for event, elem in context:
            if elem.tag.endswith('page'):
                
                ns = elem.tag.split('}')[0] + '}' if '}' in elem.tag else ''
                text_elem = elem.find(f'.//{ns}text')
                
                if text_elem is not None and text_elem.text:
                    text = clean_text(text_elem.text)
                    tokens = text.split()
                    
                    if len(tokens) > 50: 
                        tf = {}
                        for t in tokens:
                            tf[t] = tf.get(t, 0) + 1
                        
                        article_data.append(tf)
                        for t in tf:
                            term_counts[t] = term_counts.get(t, 0) + 1
                        
                        count += 1
                        print_progress(count, limit, start_pass1, prefix='Pass 1/2 (Parsing XML):')
                
                elem.clear() 
                if count >= limit: break
                
    
    if count < limit:
        print_progress(count, count, start_pass1, prefix='Pass 1/2 (Parsing XML):')

    print(f"[INFO] Pass 1 complete. Pruning vocabulary (min_df={min_df})...")
    
    filtered_vocab = {}
    current_idx = 0
    for term, df in term_counts.items():
        if df >= min_df:
            filtered_vocab[term] = current_idx
            current_idx += 1
            
    num_terms = len(filtered_vocab)
    num_concepts = len(article_data)

    
    print(f"[INFO] Pass 2: Building {num_terms}x{num_concepts} sparse matrix...")
    matrix = lil_matrix((num_terms, num_concepts), dtype=np.float32)
    
    start_pass2 = time.time()
    for c, tf in enumerate(article_data):
        for term, count_val in tf.items():
            if term in filtered_vocab:
                t_idx = filtered_vocab[term]
                idf = math.log10(num_concepts / term_counts[term])
                matrix[t_idx, c] = count_val * idf
        print_progress(c + 1, num_concepts, start_pass2, prefix='Pass 2/2 (Matrix Build):')

    return filtered_vocab, matrix.tocsr()

def process_real_text(file_path):
    """Legacy support for one-article-per-line text files."""
    print(f"[INFO] Processing text file: {file_path}...")
    with open(file_path, 'r', encoding='utf-8') as f:
        articles = [line.strip() for line in f if line.strip()]

    num_concepts = len(articles)
    vocab = {}
    term_counts = {}
    article_tfs = []

    start_text1 = time.time()
    for c, art in enumerate(articles):
        tokens = art.lower().split()
        tf = {}
        for t in tokens: tf[t] = tf.get(t, 0) + 1
        article_tfs.append(tf)
        for t in tf:
            term_counts[t] = term_counts.get(t, 0) + 1
            if t not in vocab: vocab[t] = len(vocab)
        print_progress(c + 1, num_concepts, start_text1, prefix='Pass 1/2 (Tokenizing):')
    
    matrix = lil_matrix((len(vocab), num_concepts), dtype=np.float32)
    start_text2 = time.time()
    for c, tf in enumerate(article_tfs):
        for term, count in tf.items():
            matrix[vocab[term], c] = count * math.log10(num_concepts / term_counts[term])
        print_progress(c + 1, num_concepts, start_text2, prefix='Pass 2/2 (Matrix Build):')

    return vocab, matrix.tocsr()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate ESA Wikipedia Knowledge Base')
    parser.add_argument('-out', default='wiki_kb/', help='Output folder')
    parser.add_argument('-input', default=None, help='Path to text or .xml.bz2 file')
    parser.add_argument('-limit', type=int, default=5000, help='Max articles to process from XML dump')
    parser.add_argument('-min_df', type=int, default=5, help='Min doc frequency to keep a term')
    parser.add_argument('-terms', type=int, default=10000, help='Synthetic terms')
    parser.add_argument('-concepts', type=int, default=2000, help='Synthetic concepts')
    
    args = parser.parse_args()
    if not os.path.exists(args.out): os.makedirs(args.out)

    start_time = time.time()

    if args.input:
        if args.input.endswith('.bz2'):
            vocab, matrix = process_wikipedia_dump(args.input, limit=args.limit, min_df=args.min_df)
        else:
            vocab, matrix = process_real_text(args.input)
    else:
        vocab, matrix = generate_synthetic_data(args.terms, args.concepts)

    print(f"[INFO] Saving artifacts to {args.out}...")
    
    
    limit_suffix = str(args.limit)
    vocab_filename = f"wiki_vocab_{limit_suffix}.json"
    matrix_filename = f"wiki_matrix_{limit_suffix}.npz"
    
    with open(os.path.join(args.out, vocab_filename), "w") as f:
        json.dump(vocab, f)
    save_npz(os.path.join(args.out, matrix_filename), matrix)

    elapsed = time.time() - start_time
    print(f"\n[SUCCESS] KB Generated in {elapsed:.2f} seconds.")
    print(f"  - Vocabulary Size: {len(vocab)}")
    print(f"  - Concept Count: {matrix.shape[1]}")
    print(f"  - Matrix Sparsity: {(matrix.nnz / (matrix.shape[0] * matrix.shape[1])) * 100:.4f}%")

