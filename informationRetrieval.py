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

