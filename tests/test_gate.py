import unittest

from unirag.gate import EvidenceGate
from unirag.models import Document, RetrievalResult


def doc(identifier, value, term="Fall 2026", rank=1):
    return Document(identifier, "Registration deadline", f"Deadline is {value}. [FACT:registration={value}]",
                    "https://example.edu", "Registrar", rank, "2026-01-01", "2026-01-01",
                    academic_term=term, topic="registration")


class EvidenceGateTests(unittest.TestCase):
    def test_allows_current_consistent_evidence(self):
        result = RetrievalResult(doc("current", "August 28"), 1.0, 1)
        decision = EvidenceGate().decide("What is the registration deadline for Fall 2026?", [result],
                                         "Fall 2026")
        self.assertTrue(decision.allow)
        self.assertEqual(decision.state, "answerable")

    def test_rejects_stale_evidence(self):
        result = RetrievalResult(doc("old", "August 29", "Fall 2025"), 1.0, 1)
        decision = EvidenceGate().decide("What is the registration deadline for Fall 2026?", [result],
                                         "Fall 2026")
        self.assertFalse(decision.allow)
        self.assertEqual(decision.state, "stale")

    def test_rejects_equally_authoritative_conflict(self):
        results = [RetrievalResult(doc("a", "August 28"), 1.0, 1),
                   RetrievalResult(doc("b", "August 30"), 0.9, 2)]
        decision = EvidenceGate().decide("What is the registration deadline for Fall 2026?", results,
                                         "Fall 2026")
        self.assertFalse(decision.allow)
        self.assertEqual(decision.state, "conflicting")

    def test_authority_resolves_lower_rank_conflict(self):
        results = [RetrievalResult(doc("official", "August 28", rank=1), 1.0, 1),
                   RetrievalResult(doc("informal", "August 30", rank=3), 0.9, 2)]
        decision = EvidenceGate().decide("What is the registration deadline for Fall 2026?", results,
                                         "Fall 2026")
        self.assertTrue(decision.allow)
        self.assertEqual(decision.selected_document_ids, ("official",))


if __name__ == "__main__":
    unittest.main()

