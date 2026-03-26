from sentenceSegmentation import SentenceSegmentation
from tokenization import Tokenization
from inflectionReduction import InflectionReduction
from stopwordRemoval import StopwordRemoval
from informationRetrieval_wn import InformationRetrievalWN
from evaluation import Evaluation

import argparse
import json
import os
import time
import shlex
from datetime import datetime

class SearchEngineWN:
	def __init__(self, args):
		self.args = args
		self.tokenizer = Tokenization()
		self.sentenceSegmenter = SentenceSegmentation()
		self.inflectionReducer = InflectionReduction()
		self.stopwordRemover = StopwordRemoval()
		self.informationRetriever = InformationRetrievalWN(
			use_spellcheck=args.spellcheck,
			expand_weight=args.expand_weight,
			top_synsets=args.top_synsets
		)
		self.evaluator = Evaluation()

		if not os.path.exists(self.args.out_folder):
			os.makedirs(self.args.out_folder)

	def segmentSentences(self, text):
		if self.args.segmenter == "naive": return self.sentenceSegmenter.naive(text)
		elif self.args.segmenter == "punkt": return self.sentenceSegmenter.punkt(text)
		elif self.args.segmenter == "spacySeg": return self.sentenceSegmenter.spacySegmenter(text)

	def tokenize(self, text):
		if self.args.tokenizer == "naive": return self.tokenizer.naive(text)
		elif self.args.tokenizer == "ptb": return self.tokenizer.pennTreeBank(text)
		elif self.args.tokenizer == "spacyTok": return self.tokenizer.spacyTokenizer(text)

	def reduceInflection(self, text):
		return self.inflectionReducer.reduce(text, type=self.args.reducer)

	def removeStopwords(self, text):
		return self.stopwordRemover.fromList(text)

	def preprocessQueries(self, queries):
		return [self.removeStopwords(self.reduceInflection(self.tokenize(self.segmentSentences(q)))) for q in queries]

	def preprocessDocs(self, docs):
		return [self.removeStopwords(self.reduceInflection(self.tokenize(self.segmentSentences(d)))) for d in docs]

def get_parser():
	parser = argparse.ArgumentParser(description='WordNet Query Expansion IR System')
	parser.add_argument('-mode', default='command', choices=['command', 'batch', 'autocomplete'])
	parser.add_argument('-batch_file', default='test/batch_tests_wn.txt')
	parser.add_argument('-dataset', default='cranfield/')
	parser.add_argument('-out_folder', default='output/')
	parser.add_argument('-segmenter', default='punkt')
	parser.add_argument('-tokenizer', default='ptb')
	parser.add_argument('-reducer', default='lemmatizer')
	parser.add_argument('-stopword', default='nltk')
	
	
	parser.add_argument('-expand_weight', type=float, default=0.2, help="Multiplier for injected synonym weights")
	parser.add_argument('-top_synsets', type=int, default=1, help="Number of meanings to extract synonyms from")
	parser.add_argument('-spellcheck', action='store_true', help="Enable Levenshtein OOV fallback")
	parser.add_argument('-word', type=str, default="pitch", help="Word for expansion demo (autocomplete mode)")
	return parser

def run_pipeline(args):
	engine = SearchEngineWN(args)
	t_start = time.time()

	docs_json = json.load(open(os.path.join(args.dataset, "cran_docs.json"), 'r'))[:]
	doc_ids = [item["id"] for item in docs_json]
	docs = [item["body"] for item in docs_json]
	
	queries_json = json.load(open(os.path.join(args.dataset, "cran_queries.json"), 'r'))[:]
	query_ids = [item["query number"] for item in queries_json]
	queries = [item["query"] for item in queries_json]
	
	qrels = json.load(open(os.path.join(args.dataset, "cran_qrels.json"), 'r'))[:]

	pDocs = engine.preprocessDocs(docs)
	pQueries = engine.preprocessQueries(queries)
	t_prep = time.time()

	engine.informationRetriever.buildIndex(pDocs, doc_ids)
	t_index = time.time()

	doc_IDs_ordered = engine.informationRetriever.rank(pQueries)
	t_rank = time.time()

	engine.evaluator._printed_globals = True
	k = 10
	P = engine.evaluator.meanPrecision(doc_IDs_ordered, query_ids, qrels, k)
	R = engine.evaluator.meanRecall(doc_IDs_ordered, query_ids, qrels, k)
	F = engine.evaluator.meanFscore(doc_IDs_ordered, query_ids, qrels, k)
	MAP_10 = engine.evaluator.meanAveragePrecision(doc_IDs_ordered, query_ids, qrels, k)
	nDCG_10 = engine.evaluator.meanNDCG(doc_IDs_ordered, query_ids, qrels, k)
	
	Global_MAP = engine.evaluator.meanAveragePrecision(doc_IDs_ordered, query_ids, qrels, 9999)
	qrels_dict = engine.evaluator._get_qrels_dict(qrels)
	total_rr = sum(engine.evaluator.queryReciprocalRank(doc_IDs_ordered[i], qid, qrels_dict.get(str(qid), set()), 9999) for i, qid in enumerate(query_ids) if len(qrels_dict.get(str(qid), set())) > 0)
	valid_queries = sum(1 for qid in query_ids if len(qrels_dict.get(str(qid), set())) > 0)
	Global_MRR = total_rr / valid_queries if valid_queries > 0 else 0

	metrics = {
		"P@10": round(P, 4), "R@10": round(R, 4), "F0.5@10": round(F, 4),
		"MAP@10": round(MAP_10, 4), "nDCG@10": round(nDCG_10, 4), 
		"Global_MAP": round(Global_MAP, 4), "Global_MRR": round(Global_MRR, 4),
		"Time_Prep": round(t_prep - t_start, 2),
		"Time_Index": round(t_index - t_prep, 2),
		"Time_Rank": round(t_rank - t_index, 2),
		"Time_Total": round(t_rank - t_start, 2)
	}
	return metrics

def run_expansion_demo(args):
	engine = SearchEngineWN(args)
	
	txt_output = []
	txt_output.append(f"\n=======================================================")
	txt_output.append(f" WORDNET QUERY EXPANSION DEMO (Target Word: '{args.word}')")
	txt_output.append(f" Expand Weight: {args.expand_weight} | Top Synsets Evaluated: {args.top_synsets}")
	txt_output.append(f"=======================================================\n")
	
	t0 = time.time()
	target_word, expansions = engine.informationRetriever.demonstrate_expansion(args.word)
	t1 = time.time()
	
	json_expansions = []
	
	if not expansions:
		txt_output.append("   No WordNet synsets found for this word.")
	else:
		for syn_name, definition, lemmas in expansions:
			txt_output.append(f" * Sense: {syn_name} (Def: {definition})")
			if not lemmas:
				txt_output.append("   -> No distinct synonyms to inject.")
			else:
				txt_output.append(f"   -> INJECTING SYNONYMS: {', '.join(lemmas)}")
			txt_output.append("")
			json_expansions.append({
				"synset": syn_name,
				"definition": definition,
				"injected_lemmas": lemmas
			})
			
	exec_time = t1 - t0
	txt_output.append(f" [Execution Time: {exec_time:.6f}s]\n")
	
	final_txt = "\n".join(txt_output)
	print(final_txt)
	
	log_entry = {
		"demo_type": "wordnet_expansion",
		"target_word": args.word,
		"expand_weight": args.expand_weight,
		"top_synsets": args.top_synsets,
		"execution_time_sec": round(exec_time, 6),
		"expansions": json_expansions
	}
	
	return final_txt, log_entry

def print_table_header():
	header = f"| {'W_Weight':<8} | {'Synsets':<7} | {'Spell':<5} | {'P@10':<6} | {'R@10':<6} | {'MAP@10':<6} | {'nDCG@10':<7} | {'G_MAP':<8} | {'G_MRR':<8} | {'Time(s)':<7} |"
	print("-" * len(header))
	print(header)
	print("-" * len(header))
	return header

def format_table_row(args, m):
	spell_val = "Yes" if args.spellcheck else "No"
	return f"| {args.expand_weight:<8.2f} | {args.top_synsets:<7} | {spell_val:<5} | {m['P@10']:<6.4f} | {m['R@10']:<6.4f} | {m['MAP@10']:<6.4f} | {m['nDCG@10']:<7.4f} | {m['Global_MAP']:<8.4f} | {m['Global_MRR']:<8.4f} | {m['Time_Total']:<7.2f} |"

if __name__ == "__main__":
	parser = get_parser()
	args = parser.parse_args()

	log_data = []
	table_lines = []
	demo_lines = []

	if args.mode == 'autocomplete':
		print(f"\n[COMMAND MODE] Running WordNet Expansion Demo")
		txt_log, json_log = run_expansion_demo(args)
		demo_lines.append(txt_log)
		log_data.append({"args": vars(args), "demo_results": json_log})

	elif args.mode == 'command':
		print(f"\n[COMMAND MODE] Running WordNet Expansion")
		header = print_table_header()
		table_lines.append(header)
		m = run_pipeline(args)
		row = format_table_row(args, m)
		print(row)
		table_lines.append(row)
		log_data.append({"args": vars(args), "metrics": m})

	elif args.mode == 'batch':
		print(f"\n[BATCH MODE] Reading tests from {args.batch_file}")
		header_printed = False

		with open(args.batch_file, 'r') as f:
			lines = f.readlines()
		
		for line in lines:
			line = line.strip()
			if not line or line.startswith('#'): continue
			b_args = parser.parse_args(shlex.split(line))
			
			if b_args.mode == 'autocomplete':
				txt_log, json_log = run_expansion_demo(b_args)
				demo_lines.append(txt_log)
				log_data.append({"args": vars(b_args), "demo_results": json_log})
			else:
				if not header_printed:
					header = print_table_header()
					table_lines.append(header)
					header_printed = True

				metrics = run_pipeline(b_args)
				row = format_table_row(b_args, metrics)
				print(row)
				table_lines.append(row)
				log_data.append({"args": vars(b_args), "metrics": metrics})

	
	os.makedirs(args.out_folder, exist_ok=True)

	
	if table_lines or demo_lines:
		txt_path = os.path.join(args.out_folder, "wn_metrics_log.txt")
		with open(txt_path, 'a') as f:
			f.write(f"\n--- Run Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ---\n")
			if table_lines:
				f.write("\n".join(table_lines) + "\n")
				f.write("-" * len(table_lines[0]) + "\n")
			if demo_lines:
				f.write("\n".join(demo_lines) + "\n")
		
		
		json_path = os.path.join(args.out_folder, "wn_metrics_log.json")
		if os.path.exists(json_path):
			try:
				with open(json_path, 'r') as f: existing_data = json.load(f)
			except: existing_data = []
		else: existing_data = []
		
		existing_data.extend(log_data)
		with open(json_path, 'w') as f: json.dump(existing_data, f, indent=4)
		print(f"\n[SUCCESS] Results appended to logs in {args.out_folder}\n")

