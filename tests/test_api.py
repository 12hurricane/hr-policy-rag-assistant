"""API tests (need fastapi + httpx). Skipped automatically if not installed."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    from fastapi.testclient import TestClient
    from app.main import app
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


@unittest.skipUnless(HAS_FASTAPI, "fastapi not installed")
class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_health(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertGreaterEqual(r.json()["documents_indexed"], 4)

    def test_ask_returns_citations(self):
        r = self.client.post("/ask", json={"question": "How many sick leave days do I get?"})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertTrue(body["grounded"])
        self.assertIn("10 days", body["answer"])
        self.assertTrue(body["citations"])

    def test_add_then_withdraw_document(self):
        r = self.client.post("/documents", json={
            "title": "Parking Policy",
            "content": "# Parking Policy\n\n## Permits\nParking permits cost PKR 1,000 per month."})
        self.assertEqual(r.status_code, 201)
        doc_id = r.json()["id"]
        self.assertEqual(r.json()["reindex_job"]["status"], "done")
        r = self.client.post("/ask", json={"question": "How much is a parking permit?"})
        self.assertIn("1,000", r.json()["answer"])
        self.client.post(f"/documents/{doc_id}/withdraw")
        r = self.client.post("/ask", json={"question": "How much is a parking permit?"})
        self.assertNotIn("1,000", r.json()["answer"])

    def test_role_access_and_query_logs(self):
        q = {"question": "What is the employee annual bonus percentage?"}
        r = self.client.post("/ask", json={**q, "role": "contractor"})
        self.assertFalse(r.json()["grounded"])
        r = self.client.post("/ask", json={**q, "role": "employee"})
        self.assertTrue(r.json()["grounded"])
        self.assertEqual(r.json()["citations"][0]["version"], 1)
        logs = self.client.get("/query-logs").json()
        self.assertTrue(any(not e["grounded"] and e["role"] == "contractor"
                            for e in logs))
        self.assertTrue(any(e["sources"] and
                            e["sources"][0]["document_title"] == "Bonus Policy"
                            for e in logs))


if __name__ == "__main__":
    unittest.main()
