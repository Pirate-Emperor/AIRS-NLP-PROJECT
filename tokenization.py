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

		Parameters
		----------
		arg1 : list
			A list of strings where each string is a single sentence

		Returns
		-------
		list
			A list of lists where each sub-list is a sequence of tokens
		"""

		tokenizedText = []
		for sentence in text:
			# Simplistic top-down approach: Split text based on whitespace
			tokens = sentence.split()
			tokenizedText.append(tokens)

		return tokenizedText

	def pennTreeBank(self, text):
		"""
		Tokenization using the Penn Tree Bank Tokenizer

		Parameters
		----------
		arg1 : list
			A list of strings where each string is a single sentence

		Returns
		-------
		list
			A list of lists where each sub-list is a sequence of tokens
		"""

		tokenizedText = []
		for sentence in text:
			tokens = self.treebank_tokenizer.tokenize(sentence)
			tokenizedText.append(tokens)

		return tokenizedText

	def spacyTokenizer(self, text):
		"""
		Tokenization using spaCy

		Parameters
		----------
		arg1 : list
			A list of strings where each string is a single sentence

		Returns
		-------
		list
			A list of lists where each sub-list is a sequence of tokens
		"""

		tokenizedText = []
		if self.nlp:
			for sentence in text:
				doc = self.nlp(sentence)
				tokens = [token.text for token in doc]
				tokenizedText.append(tokens)

		return tokenizedText

