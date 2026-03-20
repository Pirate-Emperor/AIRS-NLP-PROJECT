from util import *
import math
import numpy as np
import json
import os
import time
import zipfile
import io
from scipy.sparse import lil_matrix, csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
import nltk

try:
	from gensim.models import Word2Vec, FastText
except ImportError:
	print("[WARN] Gensim not installed. Run: pip install gensim")

try:
	from sentence_transformers import SentenceTransformer
except ImportError:
	print("[WARN] Sentence-Transformers not installed. Run: pip install sentence-transformers")

PIPELINE_START_TIME = time.time()

class InformationRetrievalWE():

	def __init__(self, embed_type='word2vec', vector_size=100, use_spellcheck=False, top_k_retrieve=100, glove_path=None):
		self.embed_type = embed_type.lower()
		self.vector_size = vector_size
		self.use_spellcheck = use_spellcheck
		self.top_k_retrieve = top_k_retrieve 
		self.glove_path = glove_path 
		
		self.vocab = {}
		self.term_freqs = {}
		self.idf = {}
		self.docIDs = None
		self.raw_docs = [] 
		
		
		self.X_tfidf = None
		
		
		self.w2v_model = None
		self.wv = None
		self.bert_model = None
		self.doc_vectors_static = None

	def autocomplete_semantic(self, prefix, top_k=5):
		"""
		Word Embedding Auto-Completion.
		For FastText, this highlights its superpower: it can generate vectors 
		and find similarities even for out-of-vocabulary prefixes using n-grams!
		For BERT, it dynamically encodes the target word and compares it across the vocab space.
		"""
		prefix = prefix.lower()
		candidates = [word for word in self.vocab.keys() if word.startswith(prefix)]
		
		if not candidates and self.embed_type != 'fasttext':
			return None, []
			
		target_word = candidates[0] if candidates else prefix
		
		if self.embed_type in ['word2vec', 'fasttext', 'glove']:
			try:
				
				similar = self.wv.most_similar(target_word, topn=top_k)
				return target_word, similar
			except KeyError:
				return target_word, []
		
		elif self.embed_type == 'bert':
			
			if not getattr(self, 'bert_model', None):
				local_hf_dir = os.path.join(os.getcwd(), 'local_cache', 'hf_models')
				os.makedirs(local_hf_dir, exist_ok=True)
				self.bert_model = SentenceTransformer('all-MiniLM-L6-v2', cache_folder=local_hf_dir)
			
			
			target_emb = self.bert_model.encode([target_word], convert_to_tensor=False)
			vocab_words = list(self.vocab.keys())
			
			
			vocab_embs = self.bert_model.encode(vocab_words, convert_to_tensor=False, show_progress_bar=False)
			sims = cosine_similarity(target_emb, vocab_embs)[0]
			
			
			top_indices = sims.argsort()[-(top_k+1):][::-1]
			results = []
			for idx in top_indices:
				word = vocab_words[idx]
				if word != target_word and len(results) < top_k:
					results.append((word, sims[idx]))
			return target_word, results

		else:
			return prefix, [("Autocomplete requires Word2Vec, FastText, GloVe, or BERT", 0.0)]

	def spell_correct(self, token):
		"""
		Levenshtein-based spell correction.
		Note: We skip this for FastText to demonstrate its native sub-word OOV handling.
		"""
		if token in self.vocab: return token
		if self.embed_type == 'fasttext': return token 
		
		candidates = [w for w in self.vocab.keys() if abs(len(w) - len(token)) <= 2]
		if not candidates: return token
		best_match = min(candidates, key=lambda w: (nltk.edit_distance(token, w), -self.term_freqs.get(w, 0)))
		if nltk.edit_distance(token, best_match) <= 2: return best_match
		return token

	def _build_tfidf(self, docs):
		"""Builds underlying TF-IDF used for static weighting and BERT hybrid retrieval."""
		N = len(docs)
		df = {}
		doc_term_freqs = []
		for doc in docs:
			tf = {}
			flat_doc = []
			for sentence in doc:
				for token in sentence:
					tf[token] = tf.get(token, 0) + 1
					self.term_freqs[token] = self.term_freqs.get(token, 0) + 1
					flat_doc.append(token)
			doc_term_freqs.append(tf)
			self.raw_docs.append(" ".join(flat_doc)) 
			for term in tf: df[term] = df.get(term, 0) + 1 

		for term, count in df.items():
			self.idf[term] = math.log10(float(N) / float(count))
			self.vocab[term] = len(self.vocab)

		matrix = lil_matrix((N, len(self.vocab)), dtype=np.float32)
		for i, tf in enumerate(doc_term_freqs):
			for term, count in tf.items():
				matrix[i, self.vocab[term]] = float(count) * self.idf[term]
		self.X_tfidf = matrix.tocsr()

	def buildIndex(self, docs, docIDs):
		"""
		Builds the dense document embeddings index.
		Uses TF-IDF weighted averaging for Word2Vec/FastText/GloVe to prevent topic drift.
		Loads SentenceTransformer for BERT without pre-embedding all docs to save compute.
		"""
		self.docIDs = docIDs
		self._build_tfidf(docs)

		flat_sentences = [[token for sentence in doc for token in sentence] for doc in docs]

		if self.embed_type == 'word2vec':
			print(f"[INFO] Training Word2Vec (Size: {self.vector_size})...")
			self.w2v_model = Word2Vec(sentences=flat_sentences, vector_size=self.vector_size, window=5, min_count=1, workers=4)
			self.wv = self.w2v_model.wv
		
		elif self.embed_type == 'fasttext':
			print(f"[INFO] Training FastText (Sub-word n-grams, Size: {self.vector_size})...")
			self.w2v_model = FastText(sentences=flat_sentences, vector_size=self.vector_size, window=5, min_count=1, workers=4)
			self.wv = self.w2v_model.wv

		elif self.embed_type == 'glove':
			from gensim.models import KeyedVectors
			
			
			if self.glove_path and os.path.exists(self.glove_path):
				load_path = self.glove_path
				
				if self.glove_path.endswith('.zip'):
					txt_path = self.glove_path[:-4] + '.txt' 
					
					if not os.path.exists(txt_path):
						print(f"[INFO] Zip file detected. Extracting Custom GloVe from {self.glove_path} (Only needed once)...")
						with zipfile.ZipFile(self.glove_path, 'r') as z:
							txt_files = [f for f in z.namelist() if f.endswith('.txt')]
							if not txt_files:
								raise ValueError(f"No .txt file found inside the zip archive {self.glove_path}.")
							
							txt_filename = txt_files[0]
							
							extract_dir = os.path.dirname(self.glove_path) or '.'
							extracted_path = z.extract(txt_filename, path=extract_dir)
							
							
							if os.path.abspath(extracted_path) != os.path.abspath(txt_path):
								os.rename(extracted_path, txt_path)
					
					load_path = txt_path
					
				print(f"[INFO] Loading Custom High-Billion Token GloVe from: {load_path}...")
				self.w2v_model = KeyedVectors.load_word2vec_format(load_path, no_header=True)
				
				self.wv = self.w2v_model
				self.vector_size = self.wv.vector_size 
				
			else:
				
				local_gensim_dir = os.path.join(os.getcwd(), 'local_cache', 'gensim-data')
				os.makedirs(local_gensim_dir, exist_ok=True)
				os.environ['GENSIM_DATA_DIR'] = local_gensim_dir
				
				import gensim.downloader as api
				valid_sizes = [50, 100, 200, 300]
				if self.vector_size not in valid_sizes:
					print(f"[WARN] GloVe size {self.vector_size} invalid for default Gensim. Defaulting to 100.")
					self.vector_size = 100
				model_name = f"glove-wiki-gigaword-{self.vector_size}"
				print(f"[INFO] Loading default pre-trained GloVe ({model_name}) from local cache ({local_gensim_dir})...")
				self.w2v_model = api.load(model_name)
				self.wv = self.w2v_model
		
		elif self.embed_type == 'bert':
			local_hf_dir = os.path.join(os.getcwd(), 'local_cache', 'hf_models')
			os.makedirs(local_hf_dir, exist_ok=True)
			print(f"[INFO] Loading BERT (all-MiniLM-L6-v2) from local disk cache ({local_hf_dir})...")
			self.bert_model = SentenceTransformer('all-MiniLM-L6-v2', cache_folder=local_hf_dir)
			return 

		
		if self.embed_type in ['word2vec', 'fasttext', 'glove']:
			self.doc_vectors_static = np.zeros((len(docs), self.vector_size), dtype=np.float32)
			for i, doc in enumerate(flat_sentences):
				vec = np.zeros(self.vector_size, dtype=np.float32)
				weight_sum = 0.0
				for token in doc:
					
					if token in self.wv:
						weight = self.idf.get(token, 1.0) 
						vec += self.wv[token] * weight
						weight_sum += weight
				if weight_sum > 0:
					self.doc_vectors_static[i] = vec / weight_sum

	def rank(self, queries):
		"""
		Ranks documents. For BERT, employs a high-efficiency Two-Stage Hybrid Pipeline 
		(BM25/TF-IDF first, deep transformer second).
		"""
		Q = len(queries)
		doc_IDs_ordered = []

		if self.embed_type in ['word2vec', 'fasttext', 'glove']:
			
			query_vectors = np.zeros((Q, self.vector_size), dtype=np.float32)
			for i, query in enumerate(queries):
				weight_sum = 0.0
				for sentence in query:
					for token in sentence:
						t = self.spell_correct(token) if self.use_spellcheck else token
						if t in self.wv:
							weight = self.idf.get(t, 1.0)
							query_vectors[i] += self.wv[t] * weight
							weight_sum += weight
				if weight_sum > 0: query_vectors[i] /= weight_sum
			
			sim_matrix = cosine_similarity(query_vectors, self.doc_vectors_static)
			for i in range(Q):
				scores = sim_matrix[i]
				scored_docs = list(zip(scores, self.docIDs))
				scored_docs.sort(key=lambda x: x[0], reverse=True)
				doc_IDs_ordered.append([docID for score, docID in scored_docs])

		elif self.embed_type == 'bert':
			
			
			query_matrix = lil_matrix((Q, len(self.vocab)), dtype=np.float32)
			flat_queries = []
			for i, query in enumerate(queries):
				tf = {}
				flat_q = []
				for sentence in query:
					for token in sentence:
						t = self.spell_correct(token) if self.use_spellcheck else token
						tf[t] = tf.get(t, 0) + 1
						flat_q.append(t)
				flat_queries.append(" ".join(flat_q))
				for term, count in tf.items():
					if term in self.vocab: query_matrix[i, self.vocab[term]] = float(count) * self.idf[term]
			
			Q_tfidf = query_matrix.tocsr()
			stage1_sim = cosine_similarity(Q_tfidf, self.X_tfidf)

			
			for i in range(Q):
				
				scores_vsm = stage1_sim[i]
				top_k_indices = scores_vsm.argsort()[-self.top_k_retrieve:][::-1]
				
				
				candidate_texts = [self.raw_docs[idx] for idx in top_k_indices]
				query_text = flat_queries[i]
				
				
				query_emb = self.bert_model.encode(query_text, convert_to_tensor=False)
				doc_embs = self.bert_model.encode(candidate_texts, convert_to_tensor=False)
				
				
				bert_scores = cosine_similarity([query_emb], doc_embs)[0]
				
				
				scored_candidates = list(zip(bert_scores, [self.docIDs[idx] for idx in top_k_indices]))
				scored_candidates.sort(key=lambda x: x[0], reverse=True)
				
				final_doc_list = [docID for score, docID in scored_candidates]
				
				
				remaining_indices = set(range(len(self.docIDs))) - set(top_k_indices)
				remaining_docs = [(scores_vsm[idx], self.docIDs[idx]) for idx in remaining_indices]
				remaining_docs.sort(key=lambda x: x[0], reverse=True)
				final_doc_list.extend([docID for score, docID in remaining_docs])
				
				doc_IDs_ordered.append(final_doc_list)

		global PIPELINE_START_TIME
		if PIPELINE_START_TIME is not None:
			elapsed = time.time() - PIPELINE_START_TIME
			print(f"\n{'='*70}\n TOTAL SYSTEM RUN TIME (Embeddings Pipeline): {elapsed:.4f} seconds\n{'='*70}\n")
			PIPELINE_START_TIME = None

		return doc_IDs_ordered

