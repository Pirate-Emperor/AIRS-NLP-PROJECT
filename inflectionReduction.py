from util import *

from nltk.stem import PorterStemmer
from nltk.stem import WordNetLemmatizer


class InflectionReduction:

	def __init__(self):
		self.porter_stemmer = PorterStemmer()
		self.wordnet_lemmatizer = WordNetLemmatizer()

	def porterStemmer(self, text):
		"""
		Inflection Reduction using Porter Stemmer

		Parameters
		----------
		arg1 : list
			A list of lists where each sub-list is a sequence of tokens
			representing a sentence

		Returns
		-------
		list
			A list of lists where each sub-list is a sequence of
			stemmed tokens representing a sentence
		"""

		reducedText = []
		for sentence in text:
			reducedText.append([self.porter_stemmer.stem(word) for word in sentence])

		return reducedText

	def wordnetLemmatizer(self, text):
		"""
		Inflection Reduction using WordNet Lemmatizer

		Parameters
		----------
		arg1 : list
			A list of lists where each sub-list is a sequence of tokens
			representing a sentence

		Returns
		-------
		list
			A list of lists where each sub-list is a sequence of
			lemmatized tokens representing a sentence
		"""

		reducedText = []
		for sentence in text:
			reducedText.append([self.wordnet_lemmatizer.lemmatize(word) for word in sentence])

		return reducedText

	def reduce(self, text, type="lemmatizer"): # type is for selecting which mode (lemmatization or stemming) of inflection reduction
		"""
		Wrapper function for inflection reduction.
		Students may choose which method to call
		or extend this function to support both options.
		"""

		
		if type=="lemmatizer": reducedText = self.wordnetLemmatizer(text)
		elif type=="stemmer": reducedText = self.porterStemmer(text)
		else:
			# Using WordNet Lemmatizer as the default approach for better semantic preservation
			reducedText = self.wordnetLemmatizer(text)

		return reducedText

