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

