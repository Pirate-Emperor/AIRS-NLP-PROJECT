from util import *
import math
import numpy as np
import json
import os
from scipy.sparse import lil_matrix, csr_matrix, load_npz
from sklearn.metrics.pairwise import cosine_similarity
import nltk

class InformationRetrievalESAWiki():

	def __init__(self, use_spellcheck=False, seed=42, wiki_path="wiki_kb/", wiki_limit=5000):
		"""
		Initialize the Wikipedia-based ESA system.
		"""
		self.use_spellcheck = use_spellcheck
		self.seed = seed
		self.wiki_path = wiki_path
		self.wiki_limit = wiki_limit
		
		self.vocab = {} 
		self.idx_to_vocab = {}
		self.term_freqs = {} 
		self.idf = {}
		self.docIDs = None
		
		
		self.wiki_vocab = {}
		self.wiki_concept_matrix = None 
		
		
		self.alignment_matrix = None 
		self.doc_vectors_esa = None

	def load_external_kb(self):
		"""
		Loads the Wikipedia Knowledge Base.
		Expects 'wiki_vocab_{limit}.json' and 'wiki_matrix_{limit}.npz' in the wiki_path.
		If not found, generates a seeded synthetic KB for testing purposes.
		"""
		vocab_path = os.path.join(self.wiki_path, f"wiki_vocab_{self.wiki_limit}.json")
		matrix_path = os.path.join(self.wiki_path, f"wiki_matrix_{self.wiki_limit}.npz")

		if os.path.exists(vocab_path) and os.path.exists(matrix_path):
			with open(vocab_path, 'r') as f:
				self.wiki_vocab = json.load(f)
			self.wiki_concept_matrix = load_npz(matrix_path)
			print(f"[INFO] Loaded External Wikipedia KB (Limit: {self.wiki_limit}): {self.wiki_concept_matrix.shape[1]} concepts.")
		else:
			print(f"[WARN] Wikipedia KB not found at {self.wiki_path}. Generating Synthetic KB for testing...")
			
			np.random.seed(self.seed)
			num_wiki_terms = 5000
			num_wiki_concepts = 1000
			self.wiki_vocab = {f"word_{i}": i for i in range(num_wiki_terms)}
			synth_matrix = lil_matrix((num_wiki_terms, num_wiki_concepts), dtype=np.float32)
			for i in range(num_wiki_terms):
				synth_matrix[i, np.random.randint(0, num_wiki_concepts)] = np.random.uniform(0.1, 1.0)
			self.wiki_concept_matrix = synth_matrix.tocsr()

	def autocomplete_prefix(self, prefix, top_k=5):
		"""
		Method 1: Standard Lexical Query Auto-Completion.
		Returns top_k words starting with the given prefix, sorted by local corpus frequency.
		"""
		prefix = prefix.lower()
		candidates = [word for word in self.vocab.keys() if word.startswith(prefix)]
		candidates.sort(key=lambda w: self.term_freqs.get(w, 0), reverse=True)
		return candidates[:top_k]

	def autocomplete_semantic(self, prefix, top_k=5):
		"""
		Method 2: External Wikipedia Semantic Auto-Completion.
		Resolves local prefix -> projects into Wikipedia -> returns globally related concepts.
		"""
		prefix = prefix.lower()
		
		
		candidates = [word for word in self.vocab.keys() if word.startswith(prefix)]
		if not candidates:
			return None, []
		candidates.sort(key=lambda w: self.term_freqs.get(w, 0), reverse=True)
		target_word = candidates[0]

		
		if target_word not in self.wiki_vocab:
			return target_word, [] 

		target_idx = self.wiki_vocab[target_word]
		target_vector = self.wiki_concept_matrix[target_idx, :]

		
		sims = cosine_similarity(target_vector, self.wiki_concept_matrix)[0]

		
		top_indices = sims.argsort()[-(top_k+1):][::-1]
		idx_to_wiki = {v: k for k, v in self.wiki_vocab.items()}
		
		results = []
		for idx in top_indices:
			word = idx_to_wiki[idx]
			if word != target_word and len(results) < top_k:
				results.append((word, sims[idx]))
				
		return target_word, results

	def spell_correct(self, token):
		if token in self.vocab:
			return token
		candidates = [w for w in self.vocab.keys() if abs(len(w) - len(token)) <= 2]
		if not candidates:
			return token
		best_match = min(candidates, key=lambda w: (nltk.edit_distance(token, w), -self.term_freqs.get(w, 0)))
		dist = nltk.edit_distance(token, best_match)
		if dist <= 2:
			return best_match
		return token

	def buildIndex(self, docs, docIDs):
		"""
		Builds local index, loads Wiki KB, creates Alignment Matrix, and projects documents.
		"""
		self.docIDs = docIDs
		self.vocab = {}
		self.idx_to_vocab = {}
		self.term_freqs = {}
		self.idf = {}
		
		N = len(docs)
		df = {}
		doc_term_freqs = []
		
		for doc in docs:
			tf = {}
			for sentence in doc:
				for token in sentence: 
					tf[token] = tf.get(token, 0) + 1
					self.term_freqs[token] = self.term_freqs.get(token, 0) + 1
			doc_term_freqs.append(tf)
			for term in tf: df[term] = df.get(term, 0) + 1 
				
		for term, count in df.items():
			self.idf[term] = math.log10(float(N) / float(count))
			idx = len(self.vocab)
			self.vocab[term] = idx
			self.idx_to_vocab[idx] = term
			
		matrix = lil_matrix((N, len(self.vocab)), dtype=np.float32)
		for i, tf in enumerate(doc_term_freqs):
			for term, count in tf.items():
				matrix[i, self.vocab[term]] = float(count) * self.idf[term]
				
		X_tfidf = matrix.tocsr()

		
		self.load_external_kb()

		
		
		print("[INFO] Constructing Cross-Space Vocabulary Alignment Matrix...")
		alignment = lil_matrix((len(self.vocab), len(self.wiki_vocab)), dtype=np.float32)
		overlap_count = 0
		
		for local_term, local_idx in self.vocab.items():
			if local_term in self.wiki_vocab:
				wiki_idx = self.wiki_vocab[local_term]
				alignment[local_idx, wiki_idx] = 1.0
				overlap_count += 1
				
		self.alignment_matrix = alignment.tocsr()
		print(f"[INFO] Vocabulary Overlap: {overlap_count} local terms found in Wikipedia KB.")

		
		
		print("[INFO] Projecting Local Documents into External Wikipedia Concept Space...")
		aligned_tfidf = X_tfidf.dot(self.alignment_matrix)
		self.doc_vectors_esa = aligned_tfidf.dot(self.wiki_concept_matrix)

	def rank(self, queries):
		doc_IDs_ordered = []
		if len(queries) == 0: return doc_IDs_ordered

		Q = len(queries)
		query_matrix = lil_matrix((Q, len(self.vocab)), dtype=np.float32)

		for i, query in enumerate(queries):
			tf = {}
			for sentence in query:
				for token in sentence: 
					processed_token = self.spell_correct(token) if self.use_spellcheck else token
					tf[processed_token] = tf.get(processed_token, 0) + 1 
					
			for term, count in tf.items():
				if term in self.vocab:
					query_matrix[i, self.vocab[term]] = float(count) * self.idf[term]

		Q_tfidf = query_matrix.tocsr()
		
		
		aligned_queries = Q_tfidf.dot(self.alignment_matrix)
		query_vectors_esa = aligned_queries.dot(self.wiki_concept_matrix)
		
		
		sim_matrix = cosine_similarity(query_vectors_esa, self.doc_vectors_esa)

		for i in range(Q):
			scores = sim_matrix[i]
			scored_docs = list(zip(scores, self.docIDs))
			scored_docs.sort(key=lambda x: x[0], reverse=True)
			doc_IDs_ordered.append([docID for score, docID in scored_docs])

		return doc_IDs_ordered

