"""Integration smoke tests using Streamlit's AppTest runtime."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from scamshield import storage

class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.dbpatch=patch.object(storage,"DB_PATH",Path(cls.tmp.name)/"app.sqlite")
        cls.dbpatch.start()
        cls.at=AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"),default_timeout=90)
        cls.at.run()

    @classmethod
    def tearDownClass(cls):
        cls.dbpatch.stop()
        cls.tmp.cleanup()

    def test_pages_and_scan_flows(self):
        a=self.at
        self.assertEqual(len(a.exception),0)
        for page in ["Message scanner","Image & PDF scanner","Audio & video scanner","Link checker","Research lab","Phishing research","Multilingual AI","AI safety assistant","Data & privacy","Safety guide","About","Overview"]:
            a.sidebar.radio[0].set_value(page).run()
            self.assertEqual(len(a.exception),0,page)
        a.sidebar.radio[0].set_value("Message scanner").run()
        a.text_area[0].set_value("Congratulations! You won a cash prize. Pay a registration fee to claim your reward.")
        next(button for button in a.button if button.label=="Analyze message").click().run()
        self.assertEqual(len(a.exception),0)
        self.assertTrue(any(m.label=="English spam-model score" for m in a.metric))
        next(button for button in a.button if button.label=="Submit feedback").click().run()
        self.assertTrue(any("consent" in w.value.lower() for w in a.warning))
        a.checkbox[0].check()
        next(button for button in a.button if button.label=="Submit feedback").click().run()
        self.assertTrue(any("recorded" in m.value.lower() for m in a.success))
        a.sidebar.radio[0].set_value("Link checker").run()
        a.text_input[0].set_value("http://123.45.67.89/verify")
        next(button for button in a.button if button.label=="Inspect URL").click().run()
        self.assertEqual(len(a.exception),0)
        self.assertTrue(any(m.label=="URL warning signs" for m in a.metric))
        a.sidebar.radio[0].set_value("Overview").run()
        self.assertTrue(any(m.label=="Your session scans" and m.value=="2" for m in a.metric))
        a.sidebar.radio[0].set_value("Data & privacy").run()
        self.assertTrue(any(m.label=="Opt-in feedback records" and m.value=="1" for m in a.metric))

    def test_multilingual_page_mock_model(self):
        from scamshield import multilingual
        # Model files are optional in CI. Test the prepared state with synthetic metrics.
        metric={"accuracy":.8,"precision":.8,"recall":.8,"f1":.8,"roc_auc":.9,"confusion_matrix":[[8,2],[2,8]]}
        meta={"dataset":{"train_rows":20},"metrics":{"MiniLM + Logistic Regression":{"test":metric},"TF-IDF + Logistic Regression":{"test":metric}}}
        a=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=90)
        with patch.object(multilingual,"study",return_value=meta),patch.object(multilingual,"encoder_ready",return_value=True),patch.object(multilingual,"predict_message",return_value=.85):
            a.run()
            a.sidebar.radio[0].set_value("Multilingual AI").run()
            self.assertEqual(len(a.exception),0)
            next(b for b in a.button if b.label=="Compare AI models").click().run()
            self.assertEqual(len(a.exception),0)
            self.assertTrue(any(m.label=="Multilingual model spam score" and m.value=="85.0%" for m in a.metric))

    def test_rag_retrieval_page(self):
        a=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=90)
        with patch.dict(os.environ,{"SCAMSHIELD_ENABLE_LOCAL_LLM":"0"}):
            a.run()
            a.sidebar.radio[0].set_value("AI safety assistant").run()
            self.assertEqual(len(a.exception),0)
            next(x for x in a.selectbox if x.label=="Try a fictional scenario").set_value("UPI refund").run()
            next(x for x in a.button if x.label=="Get safety guidance").click().run()
            self.assertEqual(len(a.exception),0)
            self.assertTrue(any("Retrieved official guidance" in x.value for x in a.subheader))
            next(x for x in a.button if x.label=="Evaluate lexical retrieval").click().run()
            self.assertEqual(len(a.exception),0)
            self.assertTrue(any(m.label=="Hit rate @3" for m in a.metric))

if __name__=="__main__": unittest.main()
