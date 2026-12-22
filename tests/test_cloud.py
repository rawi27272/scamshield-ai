"""Hosted entrypoint smoke checks; no cloud network downloads required."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from scamshield import storage

ROOT = Path(__file__).resolve().parents[1]

class HostedTests(unittest.TestCase):
    def test_hosted_public_demo(self):
        with patch.dict(os.environ, {"SCAMSHIELD_ENABLE_LOCAL_LLM":"1","SCAMSHIELD_COLLECT":"true"}), patch.object(storage,"DATABASE_URL",""):
            a = AppTest.from_file(str(ROOT/"cloud_app.py"),default_timeout=90).run()
            self.assertFalse(a.exception)
            self.assertTrue(any("Public research demo" in x.value for x in a.info))
            for page in ("Message scanner","Image & PDF scanner","Audio & video scanner","Link checker","Research lab","Phishing research","Multilingual AI","AI safety assistant","Data & privacy","Safety guide","About"):
                a.sidebar.radio[0].set_value(page).run()
                self.assertFalse(a.exception,page)
            a.sidebar.radio[0].set_value("Message scanner").run()
            a.text_area[0].set_value("Congratulations! Pay a fee to claim your fictional prize.")
            next(x for x in a.button if x.label=="Analyze message").click().run()
            self.assertFalse(a.exception)
            self.assertFalse(any(x.label=="Submit feedback" for x in a.button))
            a.sidebar.radio[0].set_value("AI safety assistant").run()
            self.assertTrue(next(x for x in a.checkbox if "Generate a local AI" in x.label).disabled)
            next(x for x in a.selectbox if x.label=="Try a fictional scenario").set_value("UPI refund").run()
            next(x for x in a.button if x.label=="Get safety guidance").click().run()
            self.assertFalse(a.exception)
            self.assertTrue(any("Retrieved official guidance" in x.value for x in a.subheader))
            a.sidebar.radio[0].set_value("Multilingual AI").run()
            self.assertTrue(next(x for x in a.button if x.label=="Compare AI models").disabled)
            a.sidebar.radio[0].set_value("Data & privacy").run()
            self.assertTrue(any(x.label=="Feedback collection" and x.value=="Off" for x in a.metric))

if __name__=="__main__":
    unittest.main()
