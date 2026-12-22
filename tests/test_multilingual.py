import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scamshield import multilingual as m
from train_multilingual import splits,measure,cached_embeddings

class MultilingualTests(unittest.TestCase):
    def test_pool_padding(self):
        vec=np.array([[[3.,4.],[100.,200.]]],dtype=np.float32)
        np.testing.assert_allclose(m.pool(vec,np.array([[1,0]])),[[.6,.8]],rtol=1e-6)
    def test_attention_padding(self):
        q=np.zeros((1,2,2),dtype=np.float32)
        v=np.array([[[3.,4.],[90.,80.]]],dtype=np.float32)
        result=m.attention(q,q,v,np.array([[1,0]]),heads=1)
        np.testing.assert_allclose(result,[[[3.,4.],[3.,4.]]])
    def test_layer_norm(self):
        z=m.layer_norm(np.array([[1.,2.,3.]],dtype=np.float32),np.ones(3),np.zeros(3))
        np.testing.assert_allclose(z.mean(),0.,atol=1e-6)
        np.testing.assert_allclose(z.var(),1.,atol=1e-6)
    def test_probability(self):
        meta={"weights":[0.]*384,"intercept":0.}
        self.assertEqual(m.predict_embedding(np.zeros(384),meta),.5)
        meta["intercept"]=2.
        self.assertGreater(m.predict_embedding(np.zeros(384),meta),.8)
    def test_invalid_empty(self):
        for text in (""," ",None,"a"*10001):
            with self.assertRaises(ValueError):m.predict_message(text)
    def test_unprepared(self):
        with patch.object(m,"study",return_value=None):
            self.assertIsNone(m.predict_message("नमस्ते"))
    def test_splits(self):
        labels=np.array([0,1]*100)
        a,b,c=map(set,splits(labels))
        self.assertFalse(a&b or b&c or a&c)
        self.assertEqual(a|b|c,set(range(len(labels))))
    def test_metrics(self):
        result=measure([0,1],[.01,.99])
        self.assertEqual(result["f1"],1.)
        self.assertEqual(result["confusion_matrix"],[[1,0],[0,1]])
    def test_cache_resume(self):
        texts=[str(i) for i in range(250)]
        def fake(batch):return np.array([[float(x)]*384 for x in batch],dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            with patch("train_multilingual.classifier_dir",return_value=Path(tmp)),patch("train_multilingual.embed",side_effect=[fake(sorted(texts,key=len)[:120]),RuntimeError("interrupted")]):
                with self.assertRaises(RuntimeError):cached_embeddings(texts)
            with patch("train_multilingual.classifier_dir",return_value=Path(tmp)),patch("train_multilingual.embed",side_effect=fake) as encoder:
                out=cached_embeddings(texts)
                np.testing.assert_array_equal(out[:,0],np.arange(250))
                self.assertEqual(encoder.call_count,2)
                del out
    def test_semantic_encoder_if_available(self):
        if not m.encoder_ready():self.skipTest("Optional local encoder not prepared")
        x=m.embed(["I will meet you at the station.","I will meet you at the station.","कल स्टेशन पर मिलते हैं।","Buy a luxury watch now."])
        self.assertEqual(x.shape,(4,384))
        np.testing.assert_allclose(np.linalg.norm(x,axis=1),1.,atol=1e-5)
        np.testing.assert_allclose(x[0],x[1],atol=1e-5)
        self.assertGreater(float(x[0]@x[2]),float(x[0]@x[3]))
    def test_local_inference_if_available(self):
        if not m.encoder_ready() or not m.study():self.skipTest("Optional local model not prepared")
        for sample in ("Please verify your account","कल मिलते हैं","Mujhe phone karo"):
            score=m.predict_message(sample)
            self.assertGreaterEqual(score,0)
            self.assertLessEqual(score,1)
if __name__=="__main__":unittest.main()
