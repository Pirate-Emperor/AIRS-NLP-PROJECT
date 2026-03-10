from util import *
import math
import numpy as np
from scipy.sparse import lil_matrix, csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
import nltk

class InformationRetrievalESA():

	def __init__(self, n_concepts=100, use_spellcheck=False, seed=42):
		self.n_concepts = n_concepts
		self.use_spellcheck = use_spellcheck
		self.seed = seed
		self.vocab = {} 
		self.idx_to_vocab = {} 
		self.term_freqs = {} 
		self.idf = {}
		self.docIDs = None
		self.concept_matrix = None 
		self.doc_vectors_esa = None

	def autocomplete_prefix(self, prefix, top_k=5):
		"""
		Method 1: Standard Lexical Query Auto-Completion.
		Returns top_k words starting with the given prefix, sorted by corpus frequency.
		"""
		prefix = prefix.lower()
		candidates = [word for word in self.vocab.keys() if word.startswith(prefix)]
		candidates.sort(key=lambda w: self.term_freqs.get(w, 0), reverse=True)
		return candidates[:top_k]

	def autocomplete_semantic(self, prefix, top_k=5):
		"""
		Method 2: ESA Semantic Auto-Completion / Suggestion.
		Resolves the prefix to the most likely word, projects it into the explicit 
		concept space, and returns words with the highest conceptual cosine similarity.
		"""
		prefix = prefix.lower()
		
		
		candidates = [word for word in self.vocab.keys() if word.startswith(prefix)]
		if not candidates:
			return None, []
		candidates.sort(key=lambda w: self.term_freqs.get(w, 0), reverse=True)
		target_word = candidates[0]
		target_idx = self.vocab[target_word]

		
		
		target_vector = self.concept_matrix[target_idx, :]

		
		sims = cosine_similarity(target_vector, self.concept_matrix)[0]

		
		top_indices = sims.argsort()[-(top_k+1):][::-1]
		
		results = []
		for idx in top_indices:
			word = self.idx_to_vocab[idx]
			if word != target_word and len(results) < top_k:
				results.append((word, sims[idx]))
				
		return target_word, results

	def spell_correct(self, token):
		"""
		Robustness to spelling errors.
		Uses Levenshtein edit distance to find the closest vocabulary word for OOV terms.
		Optimized by restricting candidates to length differences <= 2.
		"""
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
		Builds the document index, TF-IDF matrix, and the explicit concept matrix.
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
			for term in tf: 
				df[term] = df.get(term, 0) + 1 
				
		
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

		
		actual_concepts = min(self.n_concepts, N)
		
		
		np.random.seed(self.seed)
		concept_indices = np.random.choice(N, actual_concepts, replace=False)
		
		
		self.concept_matrix = X_tfidf[concept_indices, :].transpose()

		
		
		self.doc_vectors_esa = X_tfidf.dot(self.concept_matrix)

	def rank(self, queries):
		"""
		Vectorizes queries, corrects spelling, projects into ESA space, and ranks documents.
		"""
		doc_IDs_ordered = []
		if len(queries) == 0:
			return doc_IDs_ordered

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
		query_vectors_esa = Q_tfidf.dot(self.concept_matrix)
		sim_matrix = cosine_similarity(query_vectors_esa, self.doc_vectors_esa)

		for i in range(Q):
			scores = sim_matrix[i]
			scored_docs = list(zip(scores, self.docIDs))
			scored_docs.sort(key=lambda x: x[0], reverse=True)
			doc_IDs_ordered.append([docID for score, docID in scored_docs])

		return doc_IDs_ordered

