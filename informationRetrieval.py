from util import *
import math
import time
# Add your import statements here
import json
import os

START_TIME = time.time()

# (since modifying main.py is not allowed) This sets the backend to 'Agg' before main.py imports matplotlib.pyplot
import matplotlib
matplotlib.use('Agg')

class InformationRetrieval():

	def __init__(self):
		self.index = None
		self.idf = None
		self.docIDs = None
		self.doc_lengths = None
		self.doc_term_freqs = None

	def buildIndex(self, docs, docIDs):
		"""
		Builds the document index in terms of the document
		IDs and stores it in the 'index' class variable

		Parameters
		----------
		arg1 : list
			A list of lists of lists where each sub-list is
			a document and each sub-sub-list is a sentence of the document
		arg2 : list
			A list of integers denoting IDs of the documents
		Returns
		-------
		None
		"""
		self.docIDs = docIDs
		self.index = {}
		self.idf = {}
		self.doc_lengths = {}
		self.doc_term_freqs = {}

		N = len(docs)
		df = {}
		
		# to calculate term frequency (tf) for each document
		for idx, doc in enumerate(docs):
			docID = docIDs[idx]
			term_freqs = {}
			for sentence in doc:
				for token in sentence: term_freqs[token] = term_freqs.get(token, 0) + 1
			
			self.doc_term_freqs[docID] = term_freqs
			for term in term_freqs: df[term] = df.get(term, 0) + 1 # document frequency
				
		for term, count in df.items():
			self.idf[term] = math.log10(float(N) / float(count)) # inverse document frequency (idf)
			
		for docID, term_freqs in self.doc_term_freqs.items():
			length_sq = 0.0
			for term, count in term_freqs.items():
				tfidf = float(count) * self.idf[term] # to calculate tf-idf
				length_sq += tfidf * tfidf # to find lengths for Cosine Similarity normalization
			self.doc_lengths[docID] = math.sqrt(length_sq)
			
		# This is for storing the index dictionary
		self.index = {
			"idf": self.idf,
			"doc_term_freqs": self.doc_term_freqs,
			"doc_lengths": self.doc_lengths
		}

		# saving TF-IDF representation in a json file
		try:
			out_dir = "output"
			if not os.path.exists(out_dir): os.makedirs(out_dir)
			
			tf_idf_representation = {}
			for docID, term_freqs in self.doc_term_freqs.items():
				doc_tfidf = {}
				for term, count in term_freqs.items():
					doc_tfidf[term] = round(float(count) * self.idf[term], 4)
				tf_idf_representation[docID] = doc_tfidf
			
			with open(os.path.join(out_dir, "tf_idf_vectors.json"), "w") as f: json.dump(tf_idf_representation, f, indent=4)
		except Exception as e: print(e)

	def rank(self, queries):
		"""
		Rank the documents according to relevance for each query

		Parameters
		----------
		arg1 : list
			A list of lists of lists where each sub-list is a query and
			each sub-sub-list is a sentence of the query
		

		Returns
		-------
		list
			A list of lists of integers where the ith sub-list is a list of IDs
			of documents in their predicted order of relevance to the ith query
		"""

		doc_IDs_ordered = []

		for query in queries:
			query_term_freqs = {}
			for sentence in query:
				for token in sentence: query_term_freqs[token] = query_term_freqs.get(token, 0) + 1 # tf for query
					
			# to find tf-idf (and its length) for query
			query_length_sq = 0.0
			query_tfidf = {}
			for term, count in query_term_freqs.items():
				if term in self.idf:
					w = float(count) * self.idf[term]
					query_tfidf[term] = w
					query_length_sq += w * w
			query_length = math.sqrt(query_length_sq)
			
			scores = []
			
			# to find cosine similarity between query and each doc
			if query_length > 0:
				for docID in self.docIDs:
					score = 0.0
					doc_tf = self.doc_term_freqs[docID]
					
					# this is a slight optimization - only iterate over terms present in the query
					for term, qw in query_tfidf.items():
						if term in doc_tf:
							dw = float(doc_tf[term]) * self.idf[term]
							score += qw * dw
					
					if self.doc_lengths[docID] > 0:
						score /= (query_length * self.doc_lengths[docID]) # normalized cosine sim
					scores.append((score, docID))
			else:
				for docID in self.docIDs: scores.append((0.0, docID))
			scores.sort(key=lambda x: x[0], reverse=True)
			doc_IDs_ordered.append([docID for score, docID in scores])
		
		global START_TIME
		if START_TIME is not None:
			elapsed = time.time() - START_TIME
			print("\n" + "="*70)
			print(f"TOTAL SYSTEM RUN TIME (Init + Preprocess + Index + Rank): {elapsed:.4f} seconds")
			print("="*70 + "\n")
			START_TIME = None

		return doc_IDs_ordered

