import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from scamshield.url_ml import feature_row,FEATURES,predict_url
from train_url_model import load_data,split_groups,threshold_on_validation,metrics

class URLResearchTests(unittest.TestCase):
    def test_features(self):
        f,group,_=feature_row("https://mail.shop.example.co.uk/account?x=2")
        self.assertEqual(len(f),len(FEATURES))
        self.assertEqual(group,"example.co.uk")
        self.assertEqual(f[FEATURES.index("https")],1)
        self.assertEqual(f[FEATURES.index("keyword_count")],1)
        self.assertTrue(np.isfinite(f).all())
    def test_invalid(self):
        with self.assertRaises(ValueError):feature_row("javascript://domain.example/hi")
    def test_label_mapping_and_deduplication(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"data.csv"
            pd.DataFrame({"URL":["https://example.com","https://example.com","http://fake.example.net","http://fake.example.net","http://other.example.org"],
                          "label":[1,1,0,1,0]}).to_csv(p,index=False)
            x,y,g,summary=load_data(p)
            self.assertEqual(summary["usable_rows"],2)
            self.assertEqual(y.tolist(),[0,1])
    def test_group_split(self):
        g=np.repeat([f"domain{i}.example" for i in range(100)],2)
        y=np.tile([0,1],100)
        tr,va,te=split_groups(y,g)
        for a,b in [(tr,va),(tr,te),(va,te)]:self.assertFalse(set(g[a])&set(g[b]))
        self.assertEqual(len(tr)+len(va)+len(te),len(g))
    def test_threshold_calculation(self):
        y=np.array([0,0,1,1]);s=np.array([.1,.2,.8,.9])
        threshold=threshold_on_validation(y,s)
        self.assertEqual(metrics(y,s,threshold)["f1"],1.0)
    def test_model_absent(self):
        with patch("scamshield.url_ml.study_metrics",return_value=None):
            self.assertIsNone(predict_url("https://example.com"))
if __name__=="__main__":unittest.main()
