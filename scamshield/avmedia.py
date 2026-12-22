"""Bounded local speech and sampled-frame screening (not media authentication)."""
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import Lock
import os
import numpy as np
from .media import _read_ocr, MAX_IMAGE_PIXELS, MAX_OCR_EDGE
from .signals import analyze_message, detect_signals
from .model import MAX_LENGTH

MAX_MEDIA_BYTES=25*1024*1024
MAX_AUDIO_SECONDS=60
SAMPLE_RATE=16000
FRAME_TIMES=(0,5,10)
MODEL_REPO="Systran/faster-whisper-tiny"
MODEL_FILES=("config.json","model.bin","tokenizer.json","vocabulary.txt")
_ROOT=Path(__file__).resolve().parents[1]
_LOCK=Lock()

@dataclass
class Clip:
    audio: np.ndarray
    audio_seconds: float
    audio_truncated: bool
    audio_present: bool

@dataclass
class Evidence:
    source: str
    start: float
    end: float
    text: str
    signals: list[str]

def model_dir():
    requested=os.environ.get("SCAMSHIELD_WHISPER_DIR")
    if requested:
        return Path(requested).expanduser()
    drive=Path("D:/ScamShield_Research/models")
    if os.name=="nt" and drive.is_dir():
        return drive/"whisper-tiny"
    return _ROOT/"runtime"/"whisper-tiny"

def model_ready():
    root=model_dir()
    return all((root/f).is_file() and (root/f).stat().st_size>0 for f in MODEL_FILES)

def check_upload(data):
    if not data: raise ValueError("Choose a non-empty audio or video file.")
    if len(data)>MAX_MEDIA_BYTES: raise ValueError("Media must be 25 MB or smaller.")

def decode_audio(data):
    check_upload(data)
    try:
        import av
    except (ImportError,OSError):
        raise RuntimeError("Install the audio/video requirements first.") from None
    pieces=[]; samples=0; limit=MAX_AUDIO_SECONDS*SAMPLE_RATE
    truncated=False
    try:
        with av.open(BytesIO(data),mode="r") as container:
            if not container.streams.audio:
                return Clip(np.array([],np.float32),0.0,False,False)
            stream=container.streams.audio[0]
            resampler=av.AudioResampler(format="fltp",layout="mono",rate=SAMPLE_RATE)
            for frame in container.decode(stream):
                for converted in resampler.resample(frame):
                    arr=np.asarray(converted.to_ndarray(),dtype=np.float32).reshape(-1)
                    n=min(arr.size, limit-samples)
                    if n:
                        pieces.append(arr[:n].copy());samples+=n
                    if samples>=limit:
                        truncated=True;break
                if truncated: break
            if not truncated:
                for converted in resampler.resample(None):
                    arr=np.asarray(converted.to_ndarray(),dtype=np.float32).reshape(-1)
                    n=min(arr.size,limit-samples)
                    if n: pieces.append(arr[:n].copy());samples+=n
                    if len(arr)>n: truncated=True
    except Exception:
        raise ValueError("Unable to decode this media file. Try a short WAV, MP3, MP4 or WebM sample.") from None
    audio=np.concatenate(pieces) if pieces else np.array([],np.float32)
    return Clip(audio,samples/SAMPLE_RATE,truncated,True)

@lru_cache(maxsize=1)
def _speech_engine():
    if not model_ready():
        raise RuntimeError("Speech model is not installed. Run prepare_whisper.py once, then restart the app.")
    try:
        from faster_whisper import WhisperModel
        return WhisperModel(str(model_dir()),device="cpu",compute_type="int8",
                            cpu_threads=2,num_workers=1,local_files_only=True)
    except (ImportError,OSError):
        raise RuntimeError("Speech runtime cannot load; please check the installed dependencies or application-control policy.") from None

def transcribe_clip(clip):
    if not clip.audio_present or clip.audio_seconds<0.3:
        return [],"Not detected",None
    if float(np.max(np.abs(clip.audio)))<1e-4:
        return [],"No speech detected",None
    with _LOCK:
        engine=_speech_engine()
        segments,info=engine.transcribe(clip.audio,beam_size=1,temperature=0,
                                        vad_filter=True,condition_on_previous_text=False)
        out=[]
        for seg in segments:
            text=str(seg.text).strip()
            if text:
                out.append(Evidence("Speech",float(seg.start),float(seg.end),text,detect_signals(text)))
            if len(out)>=120: break
        return out,str(info.language),float(info.language_probability)

def sample_video_text(data):
    """OCR three early sample frames; not full video analysis or deepfake detection."""
    check_upload(data)
    try:
        import av
    except (ImportError,OSError):
        raise RuntimeError("Install the video dependencies first.") from None
    out=[]
    try:
        with av.open(BytesIO(data),mode="r") as container:
            if not container.streams.video:
                raise ValueError("No video stream was detected.")
            stream=container.streams.video[0]
            if stream.codec_context.width * stream.codec_context.height > MAX_IMAGE_PIXELS:
                raise ValueError("Video dimensions are too large; resize the file.")
            target=0
            origin=None
            for i,frame in enumerate(container.decode(stream)):
                if i>=450 or target>=len(FRAME_TIMES): break
                if frame.time is None:
                    # No timestamp: first frame only; do not invent timing.
                    if i>0: break
                    t=0.0
                else:
                    if origin is None:origin=float(frame.time)
                    t=max(0.0,float(frame.time)-origin)
                if t>15: break
                if t+0.05<FRAME_TIMES[target]: continue
                factor=min(1.0,MAX_OCR_EDGE/max(frame.width,frame.height))
                resized=frame.reformat(width=max(1,int(frame.width*factor)),
                                       height=max(1,int(frame.height*factor)),format="rgb24")
                text,conf=_read_ocr(resized.to_image())
                # Keep even blank sampled frames to honestly report sample count.
                out.append(Evidence("Video frame",t,t,text,detect_signals(text)))
                target+=1
    except ValueError:
        raise
    except Exception:
        raise ValueError("Unable to read video frames. Try a smaller MP4 or WebM file.") from None
    return out

def screen_evidence(evidence):
    text="\n".join(e.text for e in evidence if e.text.strip())
    if not text.strip():
        return {"level":"Review manually","signals":[],"score":None,"language":"Unknown","coverage":0},0,False
    result=analyze_message(text[:MAX_LENGTH])
    # Add signals occurring after the truncation cutoff as bounded evidence categories.
    result["signals"]=sorted(set(result["signals"])|{s for e in evidence for s in e.signals})
    result["level"]="Review manually"
    return result,len(text[:MAX_LENGTH]),len(text)>MAX_LENGTH

def waveform(clip,buckets=180):
    if not clip.audio.size: return []
    return [{"Time (s)":float(i*clip.audio_seconds/min(buckets,clip.audio.size)),
             "Peak amplitude":float(np.max(np.abs(chunk)))}
            for i,chunk in enumerate(np.array_split(clip.audio,min(buckets,clip.audio.size)))]

def analyze_av(data,kind,scan_frames=True):
    if kind not in ("audio","video"): raise ValueError("Choose an audio or video file.")
    clip=decode_audio(data)
    if kind=="audio" and not clip.audio_present: raise ValueError("No audio stream was detected.")
    speech,language,prob=transcribe_clip(clip)
    frames=sample_video_text(data) if kind=="video" and scan_frames else []
    evidence=speech+frames
    result,length,truncated=screen_evidence(evidence)
    return {"evidence":evidence,"result":result,"text_length":length,"text_truncated":truncated,
            "duration":clip.audio_seconds,"audio_present":clip.audio_present,
            "audio_truncated":clip.audio_truncated,"language":language,"language_probability":prob,
            "waveform":waveform(clip),"frames_sampled":len(frames)}
