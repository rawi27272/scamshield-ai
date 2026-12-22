# ScamShield AI 1.2 — Audio and video screening

New: local Whisper Tiny (multilingual) speech transcription using faster-whisper (CPU INT8), audio waveform envelope, timestamped transcripts, and OCR on sampled video frames. Existing image/PDF/URL/text modules remain. Text-based scam warning patterns and English SMS-model scores are exploratory; this is not a synthetic-voice or deepfake detector.

## Setup
Install project requirements. Run `python prepare_whisper.py` once to download the model (~78 MB). The official source is https://huggingface.co/Systran/faster-whisper-tiny ; the model binary is SHA-256 verified. No API key is needed. If the Windows folder D:/ScamShield_Research/models exists, it is used for model files. Otherwise models are under runtime/whisper-tiny. Override with SCAMSHIELD_WHISPER_DIR if required. Files are never automatically sent to a speech API. Restart the app after model download.

The application limits uploads to 25 MB, decodes at most the first 60 seconds of audio, and samples up to 3 early frames within 15 seconds (bounded decoding). Audio is converted to 16 kHz mono. Only recognized speech and readable frame text are screened, never raw media manipulation.

## Verification
`python -m unittest discover -s tests -v` validates previous features plus audio decoding, evidence logic, video frame OCR, and invalid inputs. The speech-pipeline unit test uses a stub, so model download and actual inference must be tested separately. No audio/video fraud accuracy is claimed. The speech model is pretrained, not trained in this project.

## Limitations
Low-quality speech, unfamiliar languages, transcription hallucinations, sampling gaps, hidden details and media beyond limits can be missed. Always require independent review. No user raw content is written to the database. The hosted app receives uploaded files in memory. Don't upload sensitive or unauthorized media. Do not disable application-control security if a runtime library is blocked.

## Future research
Collect licensed labeled scam/non-scam transcripts and paired OCR data; evaluate transcription quality, per-modality classification, fusion and cross-domain generalization. Separate spoof/deepfake detection from scam intent.
