from util import *
import math
import numpy as np
from scipy.sparse import lil_matrix, csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

class InformationRetrievalLSA():

	def __init__(self, n_components=100):
		self.n_components = n_components
		self.vocab = {}
		self.idf = {}
		self.docIDs = None
		self.svd = None
		self.doc_vectors_lsa = None

	def buildIndex(self, docs, docIDs):
		"""
		Builds the document index, constructs the sparse TF-IDF matrix, 
		and applies Singular Value Decomposition (SVD) for LSA.
		"""
		self.docIDs = docIDs
		self.vocab = {}
		self.idf = {}
		
		N = len(docs)
		df = {}
		doc_term_freqs = []
		
		
		for doc in docs:
			tf = {}
			for sentence in doc:
				for token in sentence: 
					tf[token] = tf.get(token, 0) + 1
			doc_term_freqs.append(tf)
			for term in tf: 
				df[term] = df.get(term, 0) + 1 
				
		
		for term, count in df.items():
			self.idf[term] = math.log10(float(N) / float(count))
			self.vocab[term] = len(self.vocab) 
			
		
		
		matrix = lil_matrix((N, len(self.vocab)), dtype=np.float32)
		for i, tf in enumerate(doc_term_freqs):
			for term, count in tf.items():
				matrix[i, self.vocab[term]] = float(count) * self.idf[term]
				
		X_tfidf = matrix.tocsr() 

		
		
		actual_components = min(self.n_components, X_tfidf.shape[0] - 1, X_tfidf.shape[1] - 1)
		self.svd = TruncatedSVD(n_components=actual_components, random_state=42)
		
		
		self.doc_vectors_lsa = self.svd.fit_transform(X_tfidf)

	def rank(self, queries):
		"""
		Vectorizes the queries into the TF-IDF space, projects them into the 
		LSA latent space, and ranks documents via Cosine Similarity.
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
					tf[token] = tf.get(token, 0) + 1 
					
			for term, count in tf.items():
				if term in self.vocab:
					query_matrix[i, self.vocab[term]] = float(count) * self.idf[term]

		Q_tfidf = query_matrix.tocsr()

		
		query_vectors_lsa = self.svd.transform(Q_tfidf)
		
		
		
		sim_matrix = cosine_similarity(query_vectors_lsa, self.doc_vectors_lsa)

		
		for i in range(Q):
			scores = sim_matrix[i]
			scored_docs = list(zip(scores, self.docIDs))
			scored_docs.sort(key=lambda x: x[0], reverse=True)
			doc_IDs_ordered.append([docID for score, docID in scored_docs])

		return doc_IDs_ordered

