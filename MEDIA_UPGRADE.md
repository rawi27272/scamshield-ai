# ScamShield AI 1.1 — image and PDF screening

This incremental phase adds English-oriented OCR using the bundled ONNX CPU OCR engine RapidOCR and pypdf document text and embedded-image processing. It extracts text from JPEG/PNG/WebP screenshots, text PDFs and scanned PDFs, and analyzes it with the existing SMS baseline and transparent warning patterns. No paid API, GPU training or model download separate from the dependencies is needed. RapidOCR 1.4.4 is the older bundled Python package; its newer maintained successor can be evaluated later.

- Upload limit: 15 MB. Images limited to 20 million pixels and resized for OCR. PDF first 5 pages maximum, embedded text and OCR of up to 10 extractable raster images; no full page rendering or OCR of vector-only content.
- Model scores are exploratory and not validated on PDFs or screenshots; all results are marked for manual review. A screenshot's logo, image manipulation or PDF authenticity is NOT verified.
- Session results are temporary in-app; voluntarily submitted feedback includes only structured fields, never raw files or extracted text.
- OCR and PDF dependencies are in requirements-media.txt and included by requirements.txt.
- Model comparisons and dataset are unchanged from v1.0. No new large dataset has been used in this increment.
- Windows update instructions: extract the update ZIP; from the existing project root run the provided apply_media_update.py using the project's virtual-environment Python, then install requirements and run tests. The updater backs up replaced files to runtime/update_backups. It does not modify .venv, profile.toml, data/SMSSpamCollection, secrets or existing database rows.

Windows compatibility repair: replaced the PDFium native DLL dependency with pure-Python pypdf and reused the already-working OCR engine. Some scanned PDFs do not expose extractable raster images; upload screenshots of those pages for OCR. Keep Windows Application Control enabled.
