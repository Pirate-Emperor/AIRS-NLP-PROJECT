from util import *

import re
import nltk
from nltk.tokenize import TreebankWordTokenizer
import spacy


class Tokenization():

	def __init__(self):
		self.treebank_tokenizer = TreebankWordTokenizer()
		try:
			self.nlp = spacy.load("en_core_web_sm")
		except OSError:
			self.nlp = None

	def naive(self, text):
		"""
		Tokenization using a Naive Approach

