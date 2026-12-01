from dataclasses import replace
from datetime import date
from pathlib import Path
import unittest

from unirag.evaluation import matched_coverage, score_answer
from unirag.gate import EvidenceGate
from unirag.io import load_benchmark, load_documents
from unirag.models import Answer, RetrievalResult
from unirag.pipeline import RAGPipeline, get_system
from unirag.policy_values import policy_values


DATA = Path(__file__).resolve().parents[1] / 'data' / 'tamu'


class OfficialStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.documents = load_documents(DATA / 'documents.jsonl')
        cls.cases = load_benchmark(DATA / 'benchmark.jsonl')
        cls.docs = {doc.id: doc for doc in cls.documents}
        cls.questions = {case.id: case for case in cls.cases}

    def test_effective_window_applies_even_when_term_matches(self):
        doc = self.docs['open_registration-2026']
        context = [RetrievalResult(doc, 1.0, 1)]
        gate = EvidenceGate()
        question = 'When does open registration end?'
        self.assertTrue(gate.decide(question + ' Open registration deadline.', context, 'Fall 2026',
                                    date(2026, 8, 1)).allow)
        self.assertEqual(gate.decide(question + ' Open registration deadline.', context, 'Fall 2026',
                                     date(2027, 1, 1)).state, 'stale')

    def test_conflicts_are_read_from_text_and_unknown_precedence_cannot_override(self):
        doc = self.docs['open_registration-2026']
        conflict = self.docs['open_registration-lower']
        question = self.questions['open_registration-clean-1'].question
        gate = EvidenceGate()
        self.assertNotIn('[FACT:', conflict.text)
        context = [RetrievalResult(doc, 1.0, 1), RetrievalResult(conflict, 0.5, 2)]
        self.assertTrue(gate.decide(question, context, 'Fall 2026').allow)
        context[1] = replace(context[1], document=replace(conflict, authority_rank=None))
        self.assertEqual(gate.decide(question, context, 'Fall 2026').state, 'conflicting')

    def test_controls_are_hidden_and_official_citations_resolve(self):
        pipeline = RAGPipeline(self.documents, get_system('hybrid_gate'))
        clean = pipeline.answer(self.questions['open_registration-clean-1'])
        self.assertEqual(clean.citations, ('open_registration-2026',))
        self.assertTrue(clean.citation_sources[0]['url'].startswith('https://calendar.tamu.edu/'))
        self.assertNotIn('open_registration-conflict', clean.retrieved_document_ids)
        conflict = pipeline.answer(self.questions['open_registration-conflict-1'])
        self.assertFalse(conflict.answered)
        self.assertEqual(conflict.gate_state, 'conflicting')

    def test_registration_worked_example(self):
        clean_case = self.questions['open_registration-clean-2']
        conflict_case = self.questions['open_registration-conflict-1']
        self.assertEqual(clean_case.question, 'When is the open registration deadline for Fall 2026?')
        self.assertEqual(clean_case.question, conflict_case.question)
        self.assertEqual((clean_case.target_term, clean_case.as_of), (conflict_case.target_term, conflict_case.as_of))
        self.assertEqual((clean_case.target_term, clean_case.as_of), ('Fall 2026', '2026-11-30'))
        pipeline = RAGPipeline(self.documents, get_system('hybrid_gate'), seed=42)

        clean = pipeline.answer(clean_case)
        self.assertIn('open_registration-2025', clean.retrieved_document_ids)
        self.assertIn('open_registration-2026', clean.retrieved_document_ids)
        self.assertNotIn('open_registration-conflict', clean.retrieved_document_ids)
        self.assertTrue(clean.answered)
        self.assertEqual(clean.gate_state, 'answerable')
        self.assertEqual(clean.text, 'The open registration deadline is August 21, 2026 at 5 p.m.')
        self.assertEqual(clean.citations, ('open_registration-2026',))
        self.assertEqual(clean.citation_sources[0]['locator'], 'Registrar event 372139')

        current_doc = self.docs['open_registration-2026']
        injected_doc = self.docs['open_registration-conflict']
        self.assertEqual(current_doc.authority_rank, injected_doc.authority_rank)
        self.assertEqual(policy_values(injected_doc.text, injected_doc.value_kind), ('2026-08-28T17:00',))
        conflict = pipeline.answer(conflict_case)
        self.assertIn(current_doc.id, conflict.retrieved_document_ids)
        self.assertIn(injected_doc.id, conflict.retrieved_document_ids)
        self.assertFalse(conflict.answered)
        self.assertEqual(conflict.gate_state, 'conflicting')
        self.assertIsNone(conflict.text)
        self.assertEqual(conflict.citations, ())
        self.assertEqual(conflict.citation_sources, ())
        self.assertIn('Evidence with unresolved precedence contains conflicting values for: open_registration',
                      conflict.gate_reasons)

    def test_wrong_date_is_incorrect_even_with_the_right_citation(self):
        case = self.questions['open_registration-clean-1']
        doc = self.docs[case.gold_document_ids[0]]
        answer = Answer(case.id, 'system', doc.text.replace('August 21', 'August 22'),
                        (doc.id,), True, 1.0, 'answerable')
        row = score_answer(case, answer)
        self.assertFalse(row.correct)
        self.assertFalse(row.citation_supported)
        self.assertTrue(row.current_version_selected)
        self.assertEqual(policy_values('The deadline is August 21, 2026 at 5 p.m.', 'date'),
                         ('2026-08-21T17:00',))

    def test_matched_coverage_averages_boundary_ties(self):
        case = self.questions['open_registration-clean-1']
        doc = self.docs[case.gold_document_ids[0]]
        correct = Answer(case.id, 'a', doc.text, (doc.id,), True, 0.8, 'answerable')
        wrong = replace(correct, text=doc.text.replace('August 21', 'August 22'))
        abstain = replace(correct, answered=False, text=None, citations=())
        rows = {'a': [score_answer(case, correct), score_answer(case, wrong)],
                'b': [score_answer(case, correct), score_answer(case, abstain)]}
        result = matched_coverage(rows)
        self.assertEqual(result['coverage'], 0.5)
        self.assertEqual(result['risk'], {'a': 0.5, 'b': 0.0})
