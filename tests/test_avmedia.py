import unittest
from unittest.mock import patch
from io import BytesIO
from types import SimpleNamespace
import wave
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scamshield.avmedia import decode_audio,transcribe_clip,screen_evidence,Evidence,sample_video_text,waveform,check_upload

def tone_wav(seconds=1):
    t=np.arange(16000*seconds)/16000
    data=(np.sin(2*np.pi*500*t)*10000).astype("<i2")
    out=BytesIO()
    with wave.open(out,"wb") as w:
        w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(data.tobytes())
    return out.getvalue()

def text_video():
    import av
    im=Image.new("RGB",(960,240),"white")
    d=ImageDraw.Draw(im);font=ImageFont.load_default(size=40)
    d.text((30,65),"Pay a registration fee now.",fill="black",font=font)
    out=BytesIO()
    with av.open(out,mode="w",format="mp4") as container:
        stream=container.add_stream("mpeg4",rate=1)
        stream.width=960;stream.height=240;stream.pix_fmt="yuv420p"
        frame=av.VideoFrame.from_image(im)
        for packet in stream.encode(frame):container.mux(packet)
        for packet in stream.encode():container.mux(packet)
    return out.getvalue()

class AudioVideoTests(unittest.TestCase):
    def test_audio_decode(self):
        clip=decode_audio(tone_wav())
        self.assertTrue(clip.audio_present)
        self.assertAlmostEqual(clip.audio_seconds,1.0,places=2)
        self.assertTrue(waveform(clip))
    def test_speech_pipeline_with_stub(self):
        clip=decode_audio(tone_wav())
        mock=SimpleNamespace(transcribe=lambda *a,**k: (
            iter([SimpleNamespace(start=0,end=.9,text="Pay a registration fee now.")]),
            SimpleNamespace(language="en",language_probability=.9)))
        with patch("scamshield.avmedia._speech_engine",return_value=mock):
            items,lang,prob=transcribe_clip(clip)
        self.assertEqual(lang,"en")
        r,_,_=screen_evidence(items)
        self.assertIn("Payment or advance fee",r["signals"])
        self.assertEqual(r["level"],"Review manually")
    def test_video_frame_ocr(self):
        video=text_video()
        clip=decode_audio(video)
        self.assertFalse(clip.audio_present)
        items=sample_video_text(video)
        self.assertEqual(len(items),1)
        self.assertIn("registration",items[0].text.lower())
    def test_unknown_no_evidence(self):
        r,length,_=screen_evidence([])
        self.assertIsNone(r["score"])
        self.assertEqual(length,0)
        self.assertEqual(r["level"],"Review manually")
    def test_invalid(self):
        with self.assertRaises(ValueError):check_upload(b"")
        with self.assertRaises(ValueError):decode_audio(b"invalid")

if __name__=="__main__": unittest.main()
