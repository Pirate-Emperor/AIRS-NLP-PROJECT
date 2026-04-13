from util import *
import math
# Add your import statements here


class Evaluation():

	def __init__(self):
		self._qrels_cache = None
		self._printed_globals = False

	# this is a helper metric to parse and cache ground truth relationships.
	def _get_qrels_dict(self, qrels):
		if self._qrels_cache is None:
			self._qrels_cache = {}
			for item in qrels:
				qid = str(item['query_num'])
				did = str(item['id'])
				score = int(item.get('position', 1))
				# doc with a score (relavance) of 1 to 4 is considered as relevant
				if 1 <= score <= 4:
					if qid not in self._qrels_cache:
						self._qrels_cache[qid] = set()
					self._qrels_cache[qid].add(did)
		return self._qrels_cache
	
	def queryPrecision(self, query_doc_IDs_ordered, query_id, true_doc_IDs, k):
		"""
		Computation of precision of the Information Retrieval System
		at a given value of k for a single query

		Parameters
		----------
		arg1 : list
			A list of integers denoting the IDs of documents in
			their predicted order of relevance to a query
		arg2 : int
			The ID of the query in question
		arg3 : list
			The list of IDs of documents relevant to the query (ground truth)
		arg4 : int
			The k value

		Returns
		-------
		float
			The precision value as a number between 0 and 1
		"""

		precision = -1

