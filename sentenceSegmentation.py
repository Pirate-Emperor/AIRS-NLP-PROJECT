from util import *

import re
import nltk
import spacy
from nltk.tokenize import sent_tokenize


class SentenceSegmentation():

	def __init__(self):
		# Load spaCy model
		try:
			self.nlp = spacy.load("en_core_web_sm")
		except OSError:
			self.nlp = None

	def naive(self, text):
		"""
		Sentence Segmentation using a Naive Approach

		Parameters
		----------
		arg1 : str
			A string (a bunch of sentences)

		Returns
		-------
		list
			A list of strings where each string is a single sentence
		"""
		
		# Simplistic rule-based approach: Split text at ., ?, or ! followed by one or more spaces
		sentences = re.split(r'(?<=[.!?])\s+', text)
		segmentedText = [s.strip() for s in sentences if s.strip()]

		return segmentedText


	def punkt(self, text):
		"""
		Sentence Segmentation using the Punkt Tokenizer

		Parameters
		----------
		arg1 : str
			A string (a bunch of sentences)

		Returns
		-------
		list
			A list of strings where each string is a single sentence
		"""

		segmentedText = sent_tokenize(text)

		return segmentedText


	def spacySegmenter(self, text):
		"""
		Sentence Segmentation using spaCy

		Parameters
		----------
		arg1 : str
			A string (a bunch of sentences)

		Returns
		-------
		list
			A list of strings where each string is a single sentence
		"""
		
		segmentedText = []
		if self.nlp:
			doc = self.nlp(text)
			segmentedText = [sent.text.strip() for sent in doc.sents if sent.text.strip()]

		return segmentedText

