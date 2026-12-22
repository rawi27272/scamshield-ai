import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from scamshield.model import load_data,train_models,score_message,clean
from scamshield.signals import analyze_message,inspect_url
from scamshield import storage

class ModelTests(unittest.TestCase):
    def test_dataset(self):
        x,y,d=load_data()
        self.assertGreater(len(x),4500)
        self.assertEqual(len(x),len(set(x)))
        self.assertEqual(len(x),len(y))
        self.assertEqual(set(y),{0,1})
    def test_metrics(self):
        r=train_models()
        self.assertEqual(len(r["metrics"]),3)
        for metrics in r["metrics"].values():
            for k in ["accuracy","precision","recall","f1","average_precision"]:
                self.assertTrue(0<=metrics[k]<=1)
            self.assertEqual(sum(map(sum,metrics["confusion_matrix"])),r["dataset"]["test_rows"])
    def test_model_result(self):
        spam=score_message("WIN a free prize! Claim your cash reward now.")
        ham=score_message("I'll pick up dinner and meet you at the station.")
        self.assertGreater(spam["score"],ham["score"])
        self.assertTrue(0<=spam["score"]<=1)
        self.assertTrue(spam["coverage"]>0)
    def test_empty(self):
        with self.assertRaises(ValueError): score_message(" ")
        with self.assertRaises(ValueError): score_message("a"*10001)
    def test_language(self):
        self.assertEqual(analyze_message("Aapka OTP bhejo jaldi")["level"],"Review manually")
        self.assertEqual(analyze_message("आपको इनाम मिला है")["level"],"Review manually")
    def test_clean(self):
        text=clean("Mail me at sample@example.com or call 1234567890. Visit https://example.com.")
        self.assertIn("emailtoken",text)
        self.assertIn("longnumber",text)
        self.assertIn("urltoken",text)
        self.assertNotIn("sample@example.com",text)

class LinkTests(unittest.TestCase):
    def test_suspicious(self):
        r=inspect_url("http://123.45.67.89/verify")
        self.assertIn("Uses an IP address instead of a domain",r["signals"])
        self.assertIn("Uses unencrypted HTTP",r["signals"])
    def test_normal(self):
        self.assertEqual(inspect_url("https://example.com")["signals"],[])
    def test_invalid(self):
        for u in ["", "javascript:alert(1)", "https://", "https://bad domain.com"]:
            with self.assertRaises(ValueError): inspect_url(u)

class StorageTests(unittest.TestCase):
    def test_opt_in(self):
        with tempfile.TemporaryDirectory() as td, patch.object(storage,"DB_PATH",Path(td)/"test.sqlite"),patch.object(storage,"DATABASE_URL",""):
            args=dict(content_type="message",score=.9,risk_label="High concern",signal_count=2,language="English",user_label="spam",length=90)
            with self.assertRaises(ValueError): storage.insert_feedback(consent=False,**args)
            self.assertEqual(storage.stats()["total"],0)
            storage.insert_feedback(consent=True,**args)
            self.assertEqual(storage.stats()["total"],1)
            with storage.connect() as conn:
                cols=[r[1] for r in conn.execute("PRAGMA table_info(feedback)")]
            self.assertFalse(set(cols)&{"message","url","email","phone","text","user_id"})

if __name__=="__main__": unittest.main()
