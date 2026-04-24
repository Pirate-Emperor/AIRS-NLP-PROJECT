from util import *

import nltk
from nltk.corpus import stopwords
from collections import defaultdict
import string

MODE = 1  # 0 means punctuation marks are not removed (not included in stopwords list) while 1 means it gets included in stopword list
class StopwordRemoval():

	def __init__(self):
		self.custom_stopwords = set() # To be used for storing stopwords obtained from custom method 
		try:
			if (MODE==0):
				self.stop_words = set(stopwords.words('english'))
			else:
				self.stop_words = set(stopwords.words('english')).union(set(string.punctuation))
		except LookupError:
			nltk.download('stopwords')
			if (MODE==0):
				self.stop_words = set(stopwords.words('english'))
			else:
				self.stop_words = set(stopwords.words('english')).union(set(string.punctuation))
		
	def fromList(self, text):
		"""
		Stopword removal using NLTK corpus

		Parameters
		----------
		arg1 : list
			A list of lists where each sub-list is a sequence of tokens
			representing a sentence

		Returns
		-------
		list
			A list of lists where each sub-list is a sequence of tokens
			representing a sentence with stopwords removed
		"""

		stopwordRemovedText = []
		for sentence in text: stopwordRemovedText.append([word for word in sentence if word.lower() not in self.stop_words]) # Remove words that are found in the NLTK english stopword list
		return stopwordRemovedText

