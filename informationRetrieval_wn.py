from util import *
import math
import numpy as np
import time
from scipy.sparse import lil_matrix, csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import wordnet as wn

PIPELINE_START_TIME = time.time()

class InformationRetrievalWN():

	def __init__(self, use_spellcheck=False, expand_weight=0.2, top_synsets=1):
		"""
		Initialize the WordNet Query Expansion system.
		expand_weight: Multiplier to down-weight injected synonyms so they don't overpower original terms.
		top_synsets: Limits expansion to the top N meanings of a word to limit polysemy noise.
		"""
		self.use_spellcheck = use_spellcheck
		self.expand_weight = expand_weight
		self.top_synsets = top_synsets
		
		self.vocab = {}
		self.term_freqs = {}
		self.idf = {}
		self.docIDs = None
		self.doc_lengths = None
		self.X_tfidf = None

	def demonstrate_expansion(self, word):
		"""
		Demonstrates exactly what WordNet is injecting into the query, 
		highlighting the danger of polysemy/topic drift.
		"""
		word = word.lower()
		synsets = wn.synsets(word)
		
		if not synsets:
			return word, []

		results = []
		for i, syn in enumerate(synsets[:self.top_synsets]):
			lemmas = [lemma.name().lower().replace('_', ' ') for lemma in syn.lemmas() if lemma.name().lower() != word]
			definition = syn.definition()
			results.append((syn.name(), definition, list(set(lemmas))))
			
		return word, results

	def spell_correct(self, token):
		"""Levenshtein-based spell correction for robustness."""
		if token in self.vocab: return token
		candidates = [w for w in self.vocab.keys() if abs(len(w) - len(token)) <= 2]
		if not candidates: return token
		best_match = min(candidates, key=lambda w: (nltk.edit_distance(token, w), -self.term_freqs.get(w, 0)))
		if nltk.edit_distance(token, best_match) <= 2: return best_match
		return token

	def buildIndex(self, docs, docIDs):
		"""
		Builds the standard VSM index (TF-IDF). 
		WordNet expansion modifies the query side, not the document index.
		"""
		self.docIDs = docIDs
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
			self.vocab[term] = len(self.vocab)

		
		matrix = lil_matrix((N, len(self.vocab)), dtype=np.float32)
		self.doc_lengths = np.zeros(N, dtype=np.float32)
		
		for i, tf in enumerate(doc_term_freqs):
			length_sq = 0.0
			for term, count in tf.items():
				tfidf = float(count) * self.idf[term]
				matrix[i, self.vocab[term]] = tfidf
				length_sq += tfidf * tfidf
			self.doc_lengths[i] = math.sqrt(length_sq)
			
		self.X_tfidf = matrix.tocsr()

	def rank(self, queries):
		"""
		Ranks documents by expanding queries with WordNet synonyms, 
		down-weighting them, and computing standard cosine similarity.
		"""
		Q = len(queries)
		query_matrix = lil_matrix((Q, len(self.vocab)), dtype=np.float32)

		for i, query in enumerate(queries):
			orig_tf = {}
			exp_tf = {}
			
			
			for sentence in query:
				for token in sentence:
					t = self.spell_correct(token) if self.use_spellcheck else token
					orig_tf[t] = orig_tf.get(t, 0) + 1
					
					
					if self.expand_weight > 0:
						synsets = wn.synsets(t)
						for syn in synsets[:self.top_synsets]:
							for lemma in syn.lemmas():
								exp_term = lemma.name().lower()
								if exp_term != t: 
									exp_tf[exp_term] = exp_tf.get(exp_term, 0) + 1
			
			
			for term, count in orig_tf.items():
				if term in self.vocab:
					query_matrix[i, self.vocab[term]] += float(count) * self.idf[term]
					
			for term, count in exp_tf.items():
				if term in self.vocab: 
					
					query_matrix[i, self.vocab[term]] += float(count) * self.idf[term] * self.expand_weight

		Q_tfidf = query_matrix.tocsr()
		
		
		sim_matrix = cosine_similarity(Q_tfidf, self.X_tfidf)

		doc_IDs_ordered = []
		for i in range(Q):
			scores = sim_matrix[i]
			scored_docs = list(zip(scores, self.docIDs))
			scored_docs.sort(key=lambda x: x[0], reverse=True)
			doc_IDs_ordered.append([docID for score, docID in scored_docs])

		global PIPELINE_START_TIME
		if PIPELINE_START_TIME is not None:
			elapsed = time.time() - PIPELINE_START_TIME
			print(f"\n{'='*70}\n TOTAL SYSTEM RUN TIME (WordNet Pipeline): {elapsed:.4f} seconds\n{'='*70}\n")
			PIPELINE_START_TIME = None

		return doc_IDs_ordered

