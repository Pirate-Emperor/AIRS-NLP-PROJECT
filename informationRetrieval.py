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

