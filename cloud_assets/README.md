# Public deployment assets

Run `python prepare_cloud.py` on the developer's machine after training the URL and
multilingual research models. The script exports only the developer's own trusted
URL model and manifest, aggregate multilingual benchmark results, and optional
aggregate lexical retrieval report. The trained model's training source is PhiUSIIL
(CC BY 4.0); see URL_RESEARCH.md. Do not add user feedback, raw URL datasets, full
pretrained weights, private inputs, databases, virtual environments or credentials.

The multilingual encoder and live local Qwen RAG model are intentionally not
included in the public app. Public speech-model downloads are optional at runtime
and checked against known sizes and SHA-256 hashes.
