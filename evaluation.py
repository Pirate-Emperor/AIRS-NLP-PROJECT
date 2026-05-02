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

		true_set = set(str(x) for x in true_doc_IDs)
		if len(true_set) == 0 or k == 0: return 0.0
		top_k = [str(x) for x in query_doc_IDs_ordered[:k]]
		relevant_retrieved = sum(1 for doc_id in top_k if doc_id in true_set)
		precision = float(relevant_retrieved) / float(k)

		return precision


	def meanPrecision(self, doc_IDs_ordered, query_ids, qrels, k):
		"""
		Computation of precision of the Information Retrieval System
		at a given value of k, averaged over all the queries
		"""
		meanPrecision = -1

		qrels_dict = self._get_qrels_dict(qrels)
		total_prec = 0.0
		valid_queries = 0
		for i, qid in enumerate(query_ids):
			true_docs = qrels_dict.get(str(qid), set())
			if len(true_docs) > 0:
				total_prec += self.queryPrecision(doc_IDs_ordered[i], qid, true_docs, k)
				valid_queries += 1
		meanPrecision = float(total_prec) / valid_queries if valid_queries > 0 else 0.0
		return meanPrecision

	
	def queryRecall(self, query_doc_IDs_ordered, query_id, true_doc_IDs, k):
		"""
		Computation of recall of the Information Retrieval System
		at a given value of k for a single query
		"""
		recall = -1
		true_set = set(str(x) for x in true_doc_IDs)
		if len(true_set) == 0: return 0.0
		top_k = [str(x) for x in query_doc_IDs_ordered[:k]]
		relevant_retrieved = sum(1 for doc_id in top_k if doc_id in true_set)
		recall = float(relevant_retrieved) / float(len(true_set))

		return recall


	def meanRecall(self, doc_IDs_ordered, query_ids, qrels, k):
		"""
		Computation of recall of the Information Retrieval System
		at a given value of k, averaged over all the queries
		"""
		meanRecall = -1

		qrels_dict = self._get_qrels_dict(qrels)
		total_rec = 0.0
		valid_queries = 0
		for i, qid in enumerate(query_ids):
			true_docs = qrels_dict.get(str(qid), set())
			if len(true_docs) > 0:
				total_rec += self.queryRecall(doc_IDs_ordered[i], qid, true_docs, k)
				valid_queries += 1
		meanRecall = float(total_rec) / valid_queries if valid_queries > 0 else 0.0
		
		return meanRecall


	def queryFscore(self, query_doc_IDs_ordered, query_id, true_doc_IDs, k):
		"""
		Computation of fscore of the Information Retrieval System
		at a given value of k for a single query
		"""
		fscore = -1

		P = self.queryPrecision(query_doc_IDs_ordered, query_id, true_doc_IDs, k)
		R = self.queryRecall(query_doc_IDs_ordered, query_id, true_doc_IDs, k)
		beta = 0.5
		if P == 0 and R == 0: return 0.0
		fscore = ((1 + beta**2) * P * R) / ((beta**2 * P) + R)
		return fscore


	def meanFscore(self, doc_IDs_ordered, query_ids, qrels, k):
		"""
		Computation of fscore of the Information Retrieval System
		at a given value of k, averaged over all the queries
		"""
		meanFscore = -1
		qrels_dict = self._get_qrels_dict(qrels)
		total_fscore = 0.0
		valid_queries = 0
		for i, qid in enumerate(query_ids):
			true_docs = qrels_dict.get(str(qid), set())
			if len(true_docs) > 0:
				total_fscore += self.queryFscore(doc_IDs_ordered[i], qid, true_docs, k)
				valid_queries += 1
		meanFscore = float(total_fscore) / valid_queries if valid_queries > 0 else 0.0
		return meanFscore
	

	def queryNDCG(self, query_doc_IDs_ordered, query_id, true_doc_IDs, k):
		"""
		Computation of nDCG of the Information Retrieval System
		at given value of k for a single query
		"""
		nDCG = -1

		true_set = set(str(x) for x in true_doc_IDs)
		if len(true_set) == 0: return 0.0
		top_k = [str(x) for x in query_doc_IDs_ordered[:k]]
		
		dcg = 0.0
		for i, doc_id in enumerate(top_k):
			if doc_id in true_set:
				# log2(rank + 1) where rank is (i + 1), so log2(i + 2)
				dcg += 1.0 / (math.log(i + 2) / math.log(2))
				
		idcg = 0.0
		max_rel = min(k, len(true_set))
		for i in range(max_rel): idcg += 1.0 / (math.log(i + 2) / math.log(2))
		nDCG = dcg / idcg if idcg > 0 else 0.0
		return nDCG


	def meanNDCG(self, doc_IDs_ordered, query_ids, qrels, k):
		"""
		Computation of nDCG of the Information Retrieval System
		at a given value of k, averaged over all the queries
		"""
		meanNDCG = -1

		qrels_dict = self._get_qrels_dict(qrels)
		total_ndcg = 0.0
		valid_queries = 0
		for i, qid in enumerate(query_ids):
			true_docs = qrels_dict.get(str(qid), set())
			if len(true_docs) > 0:
				total_ndcg += self.queryNDCG(doc_IDs_ordered[i], qid, true_docs, k)
				valid_queries += 1
		meanNDCG = float(total_ndcg) / valid_queries if valid_queries > 0 else 0.0
		return meanNDCG


	def queryAveragePrecision(self, query_doc_IDs_ordered, query_id, true_doc_IDs, k):
		"""
		Computation of average precision of the Information Retrieval System
		at a given value of k for a single query (the average of precision@i
		values for i such that the ith document is truly relevant)
		"""
		avgPrecision = -1

		true_set = set(str(x) for x in true_doc_IDs)
		if len(true_set) == 0: return 0.0
		top_k = [str(x) for x in query_doc_IDs_ordered[:k]]
		
		rel_count = 0
		sum_prec = 0.0
		for i, doc_id in enumerate(top_k):
			if doc_id in true_set:
				rel_count += 1
				sum_prec += float(rel_count) / float(i + 1.0)		
		avgPrecision = sum_prec / float(min(k, len(true_set)))
		return avgPrecision


	def meanAveragePrecision(self, doc_IDs_ordered, query_ids, q_rels, k):
		"""
		Computation of MAP of the Information Retrieval System
		at given value of k, averaged over all the queries
		"""
		meanAveragePrecision = -1

		qrels_dict = self._get_qrels_dict(q_rels)
		total_ap = 0.0
		valid_queries = 0
		for i, qid in enumerate(query_ids):
			true_docs = qrels_dict.get(str(qid), set())
			if len(true_docs) > 0:
				total_ap += self.queryAveragePrecision(doc_IDs_ordered[i], qid, true_docs, k)
				valid_queries += 1
		meanAveragePrecision = float(total_ap) / valid_queries if valid_queries > 0 else 0.0
		return meanAveragePrecision

	def queryReciprocalRank(self, query_doc_IDs_ordered, query_id, true_doc_IDs, k):
		"""
		Computation of reciprocal rank for a single query

		Parameters
		----------
		arg1 : list
			Ranked list of document IDs
		arg2 : int
			Query ID
		arg3 : list
			List of relevant document IDs
		arg4 : int
			The k value

		Returns
		-------
		float
			Reciprocal rank value
		"""

		reciprocalRank = -1

		true_set = set(str(x) for x in true_doc_IDs)
		if len(true_set) == 0: return 0.0
		top_k = [str(x) for x in query_doc_IDs_ordered[:k]]
		
		for i, doc_id in enumerate(top_k):
			if doc_id in true_set: return 1.0 / float(i + 1.0)
		reciprocalRank = 0.0
		return reciprocalRank


	def meanReciprocalRank(self, doc_IDs_ordered, query_ids, qrels, k):
		"""
		Computation of Mean Reciprocal Rank (MRR)
		averaged over all queries

		Parameters
		----------
		arg1 : list
			List of ranked document lists
		arg2 : list
			Query IDs
		arg3 : list
			Relevance judgments
		arg4 : int
			The k value

		Returns
		-------
		float
			MRR value
		"""

		meanReciprocalRank = -1

		qrels_dict = self._get_qrels_dict(qrels)
		total_rr = 0.0
		valid_queries = 0
		for i, qid in enumerate(query_ids):
			true_docs = qrels_dict.get(str(qid), set())
			if len(true_docs) > 0:
				total_rr += self.queryReciprocalRank(doc_IDs_ordered[i], qid, true_docs, k)
				valid_queries += 1

		meanReciprocalRank = float(total_rr) / valid_queries if valid_queries > 0 else 0.0
		
		# (Since main.py is not allowed to modify and the given main.py is faulty) 
		# So, printing missing assignment metrics exactly once when k=10
		if k == 10 and not self._printed_globals:
			self._printed_globals = True
			
			p10 = self.meanPrecision(doc_IDs_ordered, query_ids, qrels, 10)
			r10 = self.meanRecall(doc_IDs_ordered, query_ids, qrels, 10)
			f10 = self.meanFscore(doc_IDs_ordered, query_ids, qrels, 10)
			ap10 = self.meanAveragePrecision(doc_IDs_ordered, query_ids, qrels, 10)
			ndcg10 = self.meanNDCG(doc_IDs_ordered, query_ids, qrels, 10)
			mrr10 = meanReciprocalRank

			# Compute global metrics (k = infinity)
			inf_k = 999999
			global_map = self.meanAveragePrecision(doc_IDs_ordered, query_ids, qrels, inf_k)
			
			# Compute global MRR manually here to avoid recursion loop
			total_global_rr = 0.0
			for i, qid in enumerate(query_ids):
				true_docs = qrels_dict.get(str(qid), set())
				if len(true_docs) > 0:
					total_global_rr += self.queryReciprocalRank(doc_IDs_ordered[i], qid, true_docs, inf_k)
			global_mrr = float(total_global_rr) / valid_queries if valid_queries > 0 else 0.0

			print("\n" + "="*70)
			print("ASSIGNMENT REPORT METRICS (since main.py is not allowed to modify and main.py is faulty)")
			print("="*70)
			print(f"{'Metric':<30} | {'Value @ k=10':<15} | {'Global Value':<15}")
			print("-" * 70)
			print(f"{'Precision':<30} | {p10:<15.4f} | {'-':<15}")
			print(f"{'Recall':<30} | {r10:<15.4f} | {'-':<15}")
			print(f"{'F0.5-score':<30} | {f10:<15.4f} | {'-':<15}")
			print(f"{'Mean Average Precision (MAP)':<30} | {ap10:<15.4f} | {global_map:<15.4f}")
			print(f"{'nDCG':<30} | {ndcg10:<15.4f} | {'-':<15}")
			print(f"{'Reciprocal Rank (MRR)':<30} | {mrr10:<15.4f} | {global_mrr:<15.4f}")
			print("="*70 + "\n")
			
		return meanReciprocalRank


