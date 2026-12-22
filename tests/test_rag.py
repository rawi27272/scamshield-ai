import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch,MagicMock
from scamshield import rag
from evaluate_rag import evaluate

class RAGTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.index=rag.build_index(str(Path(cls.tmp.name)/"knowledge.sqlite"),str(rag.KB_PATH))
    @classmethod
    def tearDownClass(cls):
        rag.build_index.cache_clear()
        cls.tmp.cleanup()
    def test_source_corpus(self):
        docs,digest,_,_=self.index
        self.assertEqual(len(docs),13)
        self.assertEqual(len(digest),64)
        self.assertTrue(all(d["url"].startswith("https://") for d in docs))
    def test_retrieve_multilingual(self):
        for question,lang,id in [("OTP bhejo bank call","Hinglish","otp"),("क्यूआर कोड रिफंड","Hindi","upi_qr"),("remote technical support wants screen access","English","remote_support")]:
            r=rag.retrieve(question,lang,index=self.index)
            self.assertIn(id,[h["id"] for h in r["hits"]])
    def test_abstain(self):
        self.assertEqual(rag.retrieve("Cake recipe please",index=self.index)["hits"],[])
    def test_urgent(self):
        r=rag.retrieve("Mere account se paise kat gaye",index=self.index)
        self.assertTrue(r["urgent"])
        self.assertEqual({h["id"] for h in r["hits"][:2]},{"report","bank_report"})
    def test_redaction(self):
        text=rag.sanitize_query("OTP is 123456, phone +91 9876543210, email a@example.com, https://example.com/secret and call 1930")
        for data in ("123456","9876543210","a@example.com","example.com/secret"):
            self.assertNotIn(data,text)
        self.assertIn("1930",text)
    def test_invalid_query(self):
        for text in ("",None,"x"*1000):
            with self.assertRaises(ValueError):rag.sanitize_query(text)
    def test_answer_validation(self):
        answer=json.dumps({"claims":[{"text":"Do not enter your UPI PIN to receive cashback.","source_ids":["upi_qr"]}]})
        self.assertEqual(rag.validate_answer(answer,{"upi_qr"})[0]["source_ids"],["upi_qr"])
        for bad in ["bad JSON",json.dumps({"claims":[{"text":"Claim","source_ids":["fake"]}]}),json.dumps({"claims":[{"text":"Call 1234","source_ids":["upi_qr"]}]}),json.dumps({"claims":[{"text":"Visit https://example.com","source_ids":["upi_qr"]}]})]:
            with self.assertRaises(ValueError):rag.validate_answer(bad,{"upi_qr"})
    def test_generation_disabled(self):
        with patch.dict(os.environ,{"SCAMSHIELD_ENABLE_LOCAL_LLM":"0"}):
            with self.assertRaises(RuntimeError):rag.generate_local({"hits":[]})
    def test_local_contract_and_missing_model(self):
        r=rag.retrieve("Should I scan a QR to receive cashback?",index=self.index)
        response=MagicMock(status_code=200);response.json.return_value={"done":True,"message":{"content":json.dumps({"claims":[{"text":"Review the payment direction.","source_ids":["upi_qr"]}]})}}
        tags=MagicMock(status_code=200);tags.json.return_value={"models":[{"name":rag.MODEL}]}
        session=MagicMock();session.__enter__.return_value=session;session.__exit__.return_value=False
        session.get.return_value=tags;session.post.return_value=response
        with patch.dict(os.environ,{"SCAMSHIELD_ENABLE_LOCAL_LLM":"1"}),patch("requests.Session",return_value=session):
            out=rag.generate_local(r)
            self.assertEqual(out["claims"][0]["source_ids"],["upi_qr"])
            self.assertFalse(session.trust_env)
            self.assertEqual(session.post.call_args.args[0],"http://127.0.0.1:11434/api/chat")
            self.assertFalse(session.post.call_args.kwargs["allow_redirects"])
            self.assertEqual(session.post.call_args.kwargs["json"]["model"],rag.MODEL)
            tags.json.return_value={"models":[]};session.post.reset_mock()
            with self.assertRaises(RuntimeError):rag.generate_local(r)
            session.post.assert_not_called()
    def test_database_no_queries(self):
        import sqlite3
        rag.retrieve("Private fictional question about bank OTP 654321",index=self.index)
        path=Path(self.tmp.name)/"knowledge.sqlite"
        with sqlite3.connect(path) as conn:
            self.assertEqual({r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")},{"knowledge","metadata"})
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM knowledge").fetchone()[0],13)
            self.assertNotIn("654321",str(list(conn.execute("SELECT * FROM knowledge"))))
    def test_authored_eval(self):
        result=evaluate()
        self.assertEqual(result["overall"]["questions"],33)
        self.assertGreaterEqual(result["overall"]["hit_rate_at_3"],.85)
        self.assertGreaterEqual(result["overall"]["out_of_scope_abstention"],.8)
if __name__=="__main__":unittest.main()
