from pathlib import Path
import json
import os
import tomllib
from datetime import datetime, timezone
import html

import pandas as pd
import plotly.express as px
import streamlit as st

from scamshield import __version__
from scamshield.model import train_models, MAX_LENGTH
from scamshield.signals import analyze_message, inspect_url
from scamshield import storage
from scamshield.media import extract_image, extract_pdf, analyze_extraction, MAX_UPLOAD_BYTES, MAX_PDF_PAGES
from scamshield.avmedia import analyze_av, model_ready, model_dir
from scamshield.url_ml import predict_url, study_metrics, directories
from scamshield import multilingual, rag

ROOT = Path(__file__).resolve().parent
HOSTED = os.environ.get("SCAMSHIELD_HOSTED") == "1"
PROFILE = tomllib.loads((ROOT/"profile.toml").read_text())["developer"]

# Streamlit secrets are optional; never committed to source.
try:
    if "DATABASE_URL" in st.secrets:
        storage.DATABASE_URL = str(st.secrets["DATABASE_URL"])
except Exception:
    pass
COLLECTION_ENABLED = os.environ.get("SCAMSHIELD_COLLECT", "true").lower() == "true"
try:
    if "SCAMSHIELD_COLLECT" in st.secrets:
        COLLECTION_ENABLED = str(st.secrets["SCAMSHIELD_COLLECT"]).lower() == "true"
except Exception:
    pass
if HOSTED:
    COLLECTION_ENABLED = False
    storage.DATABASE_URL = ""
st.set_page_config(page_title="ScamShield AI",page_icon="🛡️",layout="wide",initial_sidebar_state="expanded")

st.markdown("""
<style>
html, body, [class*="css"], .stApp {font-family:Manrope,system-ui,sans-serif;}
:root {--navy:#17263c;--teal:#0c8877}
.block-container {max-width:1240px;padding:2.3rem 2.4rem 3rem;}
[data-testid="stSidebar"] {background:#122439;}
[data-testid="stSidebar"] div, [data-testid="stSidebar"] p, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] label {color:#E6ECF4;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:.55rem .4rem;border-radius:8px;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#263A50;}
[data-testid="stSidebar"] a {color:#65D4C4;}
[data-testid="stSidebar"] small {color:#B6C7D8;}
[data-testid="stMetric"] {background:#fff;border:1px solid #E0E8F1;border-radius:14px;padding:16px 18px;box-shadow:0 2px 7px #15284608;}
[data-testid="stMetricValue"] {color:#17263C;font-weight:800;}
[data-testid="stMetricLabel"] {color:#63738A;font-weight:600;}
[data-testid="stBaseButton-primary"] {background:#0C8877;border-color:#0C8877;color:white;font-weight:700;border-radius:9px;}
[data-testid="stBaseButton-secondary"] {border-radius:9px;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:14px;border-color:#DDE6EF;background:#fff;}
h1,h2,h3 {color:#17263C;letter-spacing:-.035em;font-weight:800;}
.hero {background:linear-gradient(115deg,#132E45 3%,#174F57 100%);color:#fff;border-radius:18px;padding:30px 34px;margin-bottom:22px;box-shadow:0 8px 24px #18334718;position:relative;overflow:hidden}
.hero h1 {color:white;font-size:2.2rem;line-height:1.14;letter-spacing:-.045em;margin:8px 0 10px;padding:0;}
.hero p {color:#D6E9EC;font-size:1rem;max-width:700px;margin:0;}
.hero .eyebrow {color:#8BF1D9;font-size:.78rem;letter-spacing:.07em;font-weight:800;text-transform:uppercase;}
.brand {font-size:1.35rem;font-weight:800;letter-spacing:-.04em;margin:8px 0;color:#fff;}
.brand span {color:#57D7C3;}
.sub-brand {font-size:.78rem;color:#B6C7D8!important;margin-bottom:26px;}
.section-title {font-weight:800;font-size:1.22rem;margin-bottom:.3rem;color:#17263c;}
.soft {color:#63738A;font-size:.9rem;margin:0 0 10px;}
.tip {padding:14px 18px;border-left:4px solid #0c8877;background:#E9F6F3;color:#183E40;border-radius:8px;margin:12px 0;font-size:.94rem;}
.score-card {padding:18px 20px;border-radius:12px;border:1px solid #DDE6EF;background:#fff;margin-bottom:10px;}
.score-card small{color:#63738A;font-size:.82rem;}
.score-card strong{font-size:1.55rem;display:block;color:#17263c;margin:.3rem 0;}
.risk-banner {padding:18px 20px;border-radius:12px;margin:10px 0 18px;font-weight:700;}
.progress-track{height:9px;background:#E3EAF1;border-radius:99px;margin:8px 0;overflow:hidden;}
.progress-fill{height:100%;border-radius:99px;}
@media(max-width:640px){.block-container{padding:1rem .9rem 2rem}.hero{padding:24px 20px}.hero h1{font-size:1.75rem}}
</style>
""",unsafe_allow_html=True)

@st.cache_resource(show_spinner="Training models on the UCI SMS benchmark…")
def bundle():
    return train_models()

def header(eyebrow,title,subtitle):
    st.markdown(f'<section class="hero"><div class="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{subtitle}</p></section>',unsafe_allow_html=True)

def chart_layout(fig):
    fig.update_layout(font_family="Manrope, sans-serif",plot_bgcolor="white",paper_bgcolor="white",margin=dict(l=10,r=10,t=15,b=10),legend_title_text="",font_color="#17263c")
    return fig

def fmt(x): return f"{100*x:.1f}%"

def feedback_ui(kind,result,length,key):
    with st.expander("Voluntary research feedback"):
        if not COLLECTION_ENABLED:
            st.info("Research submissions are disabled.")
            return
        st.write("Help evaluate the prototype by labeling this result. Only structured information (risk label, rounded score, number of flags, language hint, length band, and your label) is stored. No message text, document contents, images, audio, video, transcripts, URL, name, contact information or user ID is placed in the research database.")
        with st.form(f"feedback_{key}",clear_on_submit=True):
            user_label=st.radio("What do you believe this content is?",["Unsure","Spam or scam","Legitimate"],horizontal=True)
            consent=st.checkbox("I consent to storing these structured, non-text research fields.")
            submit=st.form_submit_button("Submit feedback",type="primary")
        if submit:
            if not consent:
                st.warning("Please consent before submitting.")
            else:
                try:
                    storage.insert_feedback(consent=True,content_type=kind,score=result.get("score",result.get("phishing_score")),risk_label=result["level"],signal_count=len(result["signals"]),language=result.get("language","not applicable"),user_label={"Unsure":"unsure","Spam or scam":"spam","Legitimate":"legitimate"}[user_label],length=length)
                    st.success("Thank you. Your structured feedback has been recorded.")
                except Exception:
                    st.error("The database is unavailable. Your feedback was not saved.")

def report_download(result,kind):
    # Exclude original inputs, domains, and message-specific feature tokens.
    payload={
       "application":"ScamShield AI","version":__version__,"screening_type":kind,
       "generated_utc":datetime.now(timezone.utc).isoformat(),"screening_label":result["level"],
       "spam_model_score":round(result["score"],4) if result.get("score") is not None else None,
       "phishing_model_score":round(result["phishing_score"],4) if result.get("phishing_score") is not None else None,
       "signal_labels":result["signals"],"language_hint":result.get("language"),
       "limitations":"Screening only. Not a confirmation of safety, fraud or current website reputation."
    }
    st.download_button("Download screening report",json.dumps(payload,indent=2),"scamshield-report.json",mime="application/json")

with st.sidebar:
    st.markdown('<div class="brand">Scam<span>Shield</span> AI</div><div class="sub-brand">Digital safety research platform</div>',unsafe_allow_html=True)
    page=st.radio("Navigate",["Overview","Message scanner","Image & PDF scanner","Audio & video scanner","Link checker","Research lab","Phishing research","Multilingual AI","AI safety assistant","Data & privacy","Safety guide","About"],label_visibility="collapsed")
    st.divider()
    st.caption("M.Tech AI & Data Science")
    st.caption("Version " + __version__ + " • Research prototype")
    st.caption("No paid AI API • No live URL requests")

if HOSTED:
    st.info("Public research demo • Use fictional or non-sensitive samples only. Feedback storage is disabled. Full Transformer inference and live Qwen generation remain available on the developer’s local installation.")

if "session_scans" not in st.session_state:
    st.session_state.session_scans=[]

if page=="Overview":
    header("Digital safety • AI research","Know the warning signs before you act.","Screen suspicious messages, screenshots, PDFs, audio, video and web addresses, understand model evidence, and review research results and safety guidance.")
    info=bundle()
    m=info["metrics"]["Logistic regression"]
    d=info["dataset"]
    cols=st.columns(4)
    cols[0].metric("Benchmark SMS",f'{d["original_rows"]:,}')
    cols[1].metric("Held-out samples",f'{d["test_rows"]:,}')
    cols[2].metric("Test F1-score",fmt(m["f1"]))
    cols[3].metric("Your session scans",len(st.session_state.session_scans))
    st.caption("Benchmark metrics: English UCI SMS spam classification; they do not represent real-world scam detection accuracy.")
    a,b=st.columns([1.15,1],gap="large")
    with a:
        with st.container(border=True):
            st.subheader("Protect yourself")
            st.markdown("**01 · Scan a message**\n\nPaste suspicious SMS, chat text or emails to see an English spam-model score and warning signs.\n\n**02 · Scan images and PDFs**\n\nExtract and examine written content from a non-sensitive screenshot or PDF.\n\n**03 · Scan audio and video**\n\nTranscribe short clips and examine sampled video frames.\n\n**04 · Inspect a link**\n\nCheck visible URL characteristics without opening the website.\n\n**05 · Understand the result**\n\nReview influential model terms and practical verification steps.")
            st.info("Choose a scanner in the sidebar to begin.")
    with b:
        with st.container(border=True):
            st.subheader("Benchmark distribution")
            df=pd.DataFrame({"Label":["Legitimate (ham)","Spam"],"Count":[d["ham"],d["spam"]]})
            fig=px.pie(df,values="Count",names="Label",hole=.73,color="Label",color_discrete_map={"Legitimate (ham)":"#0D9C89","Spam":"#F59E0B"})
            fig.update_traces(textinfo="percent",textposition="inside")
            fig.update_layout(height=260,legend=dict(orientation="h",y=-.06))
            st.plotly_chart(chart_layout(fig),width="stretch")
            st.caption("After normalized duplicate and conflicting-label removal.")
    st.subheader("Recent scans — this session only")
    if st.session_state.session_scans:
        st.dataframe(pd.DataFrame(st.session_state.session_scans[-10:][::-1]),hide_index=True,width="stretch")
        if st.button("Clear session scan summaries"): 
            st.session_state.session_scans=[]
            st.rerun()
    else:
        st.info("No scans yet. Your recent screening summaries will appear here.")

elif page=="Message scanner":
    header("Message screening","Analyze a suspicious message","Machine learning for English SMS spam, supported by transparent warning-sign checks. Never share OTPs, passwords, bank details or other private information here.")
    st.caption("Content is processed by the app server for this scan. Raw text is not stored in the research database.")
    example_list={"Choose an example":"", "Example: reward scam":"Congratulations! You won a cash prize. Pay a registration fee to claim your reward.", "Example: legitimate message":"I will reach the station around six. Can you pick me up?", "Example: Hinglish":"Aapka account block ho gaya hai. Jaldi OTP bhejo."}
    selection=st.selectbox("Try a synthetic example",list(example_list),key="example_selection")
    if "previous_example" not in st.session_state or selection!=st.session_state.previous_example:
        st.session_state.msg=example_list[selection]
        st.session_state.previous_example=selection
    with st.form("message_scan"):
        message=st.text_area("Message to analyze",placeholder="Paste your suspicious message here…",height=170,max_chars=MAX_LENGTH,key="msg")
        run=st.form_submit_button("Analyze message",type="primary",width="stretch")
    if run:
        try:
            r=analyze_message(message)
            st.session_state.last_message_result=(r,len(message))
            st.session_state.session_scans.append({"Time (UTC)":datetime.now(timezone.utc).strftime("%H:%M:%S"),"Type":"Message","Result":r["level"],"Score":fmt(r["score"])})
        except ValueError as e:
            st.error(str(e))
            st.session_state.pop("last_message_result",None)
    if "last_message_result" in st.session_state:
        r,length=st.session_state.last_message_result
        st.caption("Results from your most recent completed message scan.")
        c1,c2=st.columns([1,1.4],gap="large")
        with c1:
            with st.container(border=True):
                st.subheader("Screening result")
                color,back={"High concern":("#B42318","#FEEDEA"),"Needs review":("#9A5807","#FFF6E3"),"Lower concern":("#057A65","#E9F6F3"),"Review manually":("#52647B","#E9EFF6")}[r["level"]]
                st.markdown(f'<div class="risk-banner" style="color:{color};background:{back}">{r["level"]}</div>',unsafe_allow_html=True)
                st.metric("English spam-model score",fmt(r["score"]))
                st.markdown(f'<div class="progress-track"><div class="progress-fill" style="width:{r["score"]*100:.2f}%;background:{color}"></div></div>',unsafe_allow_html=True)
                st.caption("Model score is not a calibrated fraud probability.")
                if r["limited_language"]: st.warning("Low feature coverage or non-English/code-mixed text detected. The English score is unreliable here; review manually.")
                st.write("**Language hint:** " + r["language"])
                st.caption(f'{r["coverage"]} recognized TF-IDF features.')
        with c2:
            with st.container(border=True):
                st.subheader("Warning signs")
                if r["signals"]:
                    for reason in r["signals"]: st.write("• "+reason)
                else: st.write("No configured warning patterns found. This does not establish safety.")
                st.subheader("Model explanation")
                st.caption("Local contributions to logistic-regression log-odds: positive favors spam; negative favors ham.")
                if r["terms"]:
                    df=pd.DataFrame(r["terms"],columns=["Feature","Contribution"])
                    df["Direction"]=df.Contribution.map(lambda v:"Spam" if v>0 else "Ham")
                    fig=px.bar(df.sort_values("Contribution"),x="Contribution",y="Feature",color="Direction",orientation="h",color_discrete_map={"Spam":"#DC6A52","Ham":"#0C9C8A"},height=270)
                    st.plotly_chart(chart_layout(fig),width="stretch")
                else: st.caption("No recognized terms to explain.")
        st.info("Verify independently through the official organization. Do not click message links or pay an advance fee based solely on a message.")
        report_download(r,"message")
        feedback_ui("message",r,length,"message")

elif page=="Image & PDF scanner":
    header("Multimodal screening","Analyze images and PDFs","Extract written content from a screenshot or document without visiting any embedded link; then screen the extracted words for familiar warning signs.")
    st.warning("Experimental OCR screening, not a trained image/document fraud model. SMS scores do not measure document authenticity. English OCR is supported; other scripts, handwriting, small print and low-quality scans may be missed.")
    st.caption("Use only non-sensitive samples you are authorized to upload. Files are processed in memory and are not written to the feedback database. A hosted app receives your upload on its server.")
    upload=st.file_uploader("Upload PNG, JPG, WebP or PDF (up to 15 MB)",type=["png","jpg","jpeg","webp","pdf"],key="media_upload")
    mode=st.checkbox("Also OCR embedded images on PDF pages (slower)",value=False)
    st.caption(f"At most {MAX_PDF_PAGES} PDF pages and 10 embedded images are processed. Scanned pages with embedded raster images are OCR'd automatically. Full-page graphics are not rendered.")
    if st.button("Extract and analyze",type="primary",width="stretch"):
        st.session_state.pop("last_media_result",None)
        if upload is None:
            st.warning("Choose a file first.")
        else:
            media_kind="pdf" if upload.name.lower().endswith(".pdf") else "image"
            try:
                with st.spinner("Extracting readable text and screening signals…"):
                    b=upload.getvalue()
                    extraction=extract_pdf(b,mode) if media_kind=="pdf" else extract_image(b)
                    r=analyze_extraction(extraction)
                st.session_state.last_media_result=(media_kind,extraction,r)
                st.session_state.session_scans.append({"Time (UTC)":datetime.now(timezone.utc).strftime("%H:%M:%S"),"Type":media_kind.upper(),"Result":"Review manually","Score":fmt(r["score"]) if r["score"] is not None else "Not available"})
            except (ValueError,RuntimeError) as e:
                st.error(str(e))
            except Exception:
                st.error("File inspection failed. Try a smaller, readable sample and ensure OCR dependencies are installed.")
    if "last_media_result" in st.session_state:
        kind,extraction,r=st.session_state.last_media_result
        st.caption("Latest completed image/document scan.")
        if st.button("Clear extracted text and result"):
            st.session_state.pop("last_media_result",None)
            st.rerun()
        a,b,c=st.columns(3)
        a.metric("Pages / images processed",f"{extraction.pages_processed}/{extraction.pages_total}")
        b.metric("Characters extracted",f"{len(extraction.text):,}")
        c.metric("Warning signs",len(r["signals"]))
        if extraction.truncated:
            st.warning("Only a limited portion of this file was analyzed; review unprocessed pages or text independently.")
        if extraction.ocr_mean_confidence is not None:
            st.caption(f"Mean text-line OCR confidence: {extraction.ocr_mean_confidence:.1%}. This reflects recognition only, not fraud risk.")
        if extraction.sources:
            st.write("**Extraction methods:** " + "; ".join(extraction.sources))
        st.subheader("Screening evidence")
        if r["signals"]:
            for x in r["signals"]: st.write("• "+x)
        elif extraction.text.strip():
            st.info("No configured warning patterns found. This does not establish legitimacy.")
        else:
            st.warning("No readable text was recovered. A screen with no extracted text cannot be classified.")
        if r["score"] is not None:
            st.metric("English SMS model score (exploratory)",fmt(r["score"]))
            st.caption("Uncalibrated text-model score. Not validated on screenshots, PDF files, handwriting or other languages.")
        with st.expander("Review extracted text (session memory only)"):
            st.code(extraction.text if extraction.text else "No readable text.",language=None)
        st.info("Always verify the original document and sender independently; OCR does not establish whether a file is safe, original or fraudulent.")
        report_download(r,kind)
        if extraction.text.strip():
            feedback_ui(kind,r,len(extraction.text),"media")

elif page=="Audio & video scanner":
    header("Multimodal screening","Analyze audio and video","Transcribe speech with a small multilingual Whisper model and inspect text in up to three sampled video frames.")
    st.warning("Experimental screening only. This does not detect deepfakes, authenticate voices or establish scam intent. English SMS model scores are not validated on media transcripts.")
    st.caption("Only upload non-sensitive clips you have permission to share. Local inference uses the app computer, not a speech API. Hosted instances receive the file on their server. Raw files and transcripts are excluded from research feedback storage.")
    if model_ready():
        st.success("Local speech model is available.")
    elif HOSTED:
        st.info("The free host downloads the verified public Whisper tiny model on demand (about 75 MB). It may need preparation again after a restart. Short clips work best; shared CPU and memory can limit processing.")
        if st.button("Prepare speech model",type="secondary"):
            try:
                from scamshield.cloud_support import prepare_speech
                with st.spinner("Downloading and checking public speech model files…"):
                    prepare_speech()
                st.rerun()
            except Exception:
                st.error("Speech model preparation failed on this host. Try later or use the local application.")
    else:
        st.info("Speech model not yet prepared. Run prepare_whisper.py in the project environment. Model folder: "+str(model_dir()))
    kind=st.radio("Media type",["Audio","Video"],horizontal=True)
    files=["wav","mp3","m4a","flac","ogg"] if kind=="Audio" else ["mp4","mov","webm","mkv"]
    upload=st.file_uploader("Upload a short clip (maximum 25 MB)",type=files,key="av_upload_"+kind)
    frames=st.checkbox("OCR sampled video frames",value=True) if kind=="Video" else False
    st.caption("Speech analysis is limited to the first 60 seconds. Video OCR samples up to three frames in the first 15 seconds, not all video content.")
    if st.button("Analyze media",type="primary",width="stretch",disabled=HOSTED and not model_ready()):
        st.session_state.pop("last_av_result",None)
        if upload is None:
            st.warning("Choose a media file first.")
        else:
            try:
                with st.spinner("Decoding media and running local AI…"):
                    analysis=analyze_av(upload.getvalue(),kind.lower(),frames)
                st.session_state.last_av_result=(kind.lower(),analysis)
                st.session_state.session_scans.append({"Time (UTC)":datetime.now(timezone.utc).strftime("%H:%M:%S"),"Type":kind,"Result":"Review manually","Score":fmt(analysis["result"]["score"]) if analysis["result"]["score"] is not None else "Not available"})
            except (ValueError,RuntimeError) as e:
                st.error(str(e))
            except Exception:
                st.error("Analysis failed. Verify the speech model and installed audio/video libraries.")
    if "last_av_result" in st.session_state:
        lastkind,a=st.session_state.last_av_result
        r=a["result"]
        st.caption("Most recent completed media scan.")
        if st.button("Clear transcript and analysis"):
            st.session_state.pop("last_av_result",None)
            st.rerun()
        c1,c2,c3=st.columns(3)
        c1.metric("Audio processed",f'{a["duration"]:.1f} s')
        c2.metric("Video frames sampled",a["frames_sampled"])
        c3.metric("Warning signs",len(r["signals"]))
        st.write("**Speech language hint:** "+a["language"])
        if a["audio_truncated"] or a["text_truncated"]:
            st.warning("Part of the media or extracted text was outside the analysis limit.")
        if not a["audio_present"]:
            st.info("No audio stream was detected; only available visual evidence was analyzed.")
        if a["waveform"]:
            with st.container(border=True):
                st.subheader("Audio waveform envelope")
                fig=px.area(pd.DataFrame(a["waveform"]),x="Time (s)",y="Peak amplitude",height=220,color_discrete_sequence=["#0D9C89"])
                st.plotly_chart(chart_layout(fig),width="stretch")
        st.subheader("Timestamped evidence")
        if a["evidence"]:
            rows=[{"Source":e.source,"Start (s)":round(e.start,2),"End (s)":round(e.end,2),"Text":e.text or "(no recognized text)","Warning signs":", ".join(e.signals)} for e in a["evidence"]]
            st.dataframe(pd.DataFrame(rows),hide_index=True,width="stretch")
        else:
            st.info("No readable speech or visual text was found. This does not establish legitimacy.")
        if r["signals"]:
            st.write("**Detected warning patterns**")
            for signal in r["signals"]:st.write("• "+signal)
        if r["score"] is not None:
            st.metric("English SMS model score (exploratory)",fmt(r["score"]))
            st.caption("Not a calibrated media fraud probability. Review the transcript for recognition errors.")
        st.warning("Manual verification required. Genuine or manipulated media can contain either legitimate or fraudulent content.")
        report_download(r,lastkind)
        if a["text_length"]:feedback_ui(lastkind,r,a["text_length"],"av_media")

elif page=="Link checker":
    header("Offline URL screening","Inspect a suspicious link","Check visible URL features without sending network requests, resolving DNS, opening the page or confirming its reputation.")
    st.caption("Only paste links you are allowed to share. Query strings may contain personal identifiers.")
    with st.form("url_scan"):
        url=st.text_input("Web address",placeholder="https://example.com",max_chars=2048)
        run=st.form_submit_button("Inspect URL",type="primary",width="stretch")
    if run:
        try:
            r=inspect_url(url)
            try:
                ml=predict_url(url)
                if ml is not None:
                    r["url_ml"]=ml
                    r["phishing_score"]=ml["score"]
            except Exception:
                r["model_unavailable"]=True
            st.session_state.last_url_result=(r,len(url))
            st.session_state.session_scans.append({"Time (UTC)":datetime.now(timezone.utc).strftime("%H:%M:%S"),"Type":"URL","Result":r["level"],"Score":fmt(r["phishing_score"]) if "phishing_score" in r else "Heuristic"})
        except ValueError as e:
            st.error(str(e))
            st.session_state.pop("last_url_result",None)
    if "last_url_result" in st.session_state:
        r,length=st.session_state.last_url_result
        st.caption("Results from your most recent completed URL inspection.")
        a,b=st.columns([1,1.3])
        with a:
            with st.container(border=True):
                st.metric("URL warning signs",len(r["signals"]))
                st.subheader(r["level"])
                st.write("Domain:",r["host"])
        with b:
            with st.container(border=True):
                st.subheader("Detected indicators")
                for reason in r["signals"]: st.write("• "+reason)
                if not r["signals"]: st.write("No lexical warning signs detected. Malicious sites can still use normal-looking HTTPS URLs.")
        if "url_ml" in r:
            ml=r["url_ml"]
            with st.container(border=True):
                c1,c2=st.columns(2)
                c1.metric("Phishing model score",fmt(ml["score"]))
                c2.metric("Validation-selected threshold",fmt(ml["threshold"]))
                st.write("**Model:** "+ml["model"])
                if ml["flagged"]:st.warning("ML classifier flagged this URL for manual review.")
                else:st.info("Score below the study threshold. This does not establish safety.")
                st.caption("Score is uncalibrated, based only on lexical features from the URL; this is not live reputation or website-content verification.")
        elif r.get("model_unavailable"):
            st.warning("Local trained artifact unavailable or incompatible. Heuristic output only. Retrain the model.")
        else:
            st.info("Train the local phishing model with train_url_model.py to enable machine-learning URL scores.")
        st.warning("Always independently verify a suspicious URL. The system does not visit the URL or access its contents.")
        report_download(r,"url")
        feedback_ui("url",r,length,"url")

elif page=="Research lab":
    header("Model evaluation","Research and experiment dashboard","Reproducible baseline comparison on the public UCI SMS Spam Collection.")
    result=bundle(); data=result["dataset"]; metrics=result["metrics"]
    a,b,c=st.columns(3)
    a.metric("Unique normalized SMS",f'{data["clean_unique_rows"]:,}')
    b.metric("Training samples",f'{data["train_rows"]:,}')
    c.metric("Held-out test samples",f'{data["test_rows"]:,}')
    st.caption(f'Fixed seed {data["seed"]}; stratified 80/20 split after normalized duplicate removal. {data["removed_rows"]} duplicate/conflicting rows removed.')
    table=pd.DataFrame.from_dict(metrics,orient="index").drop(columns="confusion_matrix")
    st.subheader("Model comparison")
    long=table.reset_index(names="Model").melt(id_vars="Model",var_name="Metric",value_name="Value")
    fig=px.bar(long,x="Metric",y="Value",color="Model",barmode="group",color_discrete_sequence=["#0C9C8A","#3769AD","#F2A34A"],height=350)
    fig.update_yaxes(range=[0,1.05],tickformat=".0%")
    st.plotly_chart(chart_layout(fig),width="stretch")
    st.dataframe(table.style.format("{:.2%}"),width="stretch")
    st.caption("Average precision summarizes precision–recall ranking; spam is the positive class. All three models are compared using the same fixed holdout.")
    pick=st.selectbox("Confusion matrix",list(metrics))
    cm=metrics[pick]["confusion_matrix"]
    fig=px.imshow(cm,text_auto=True,x=["Predicted ham","Predicted spam"],y=["Actual ham","Actual spam"],color_continuous_scale=["#E6F4F2","#0C8877"],height=330,aspect="auto")
    fig.update_layout(coloraxis_showscale=False)
    st.plotly_chart(chart_layout(fig),width="stretch")
    st.download_button("Export reproducible evaluation (JSON)",json.dumps({"dataset":data,"models":metrics,"deployed_model":"Logistic regression"},indent=2),"scamshield-evaluation.json","application/json")
    with st.container(border=True):
        st.subheader("Research roadmap")
        st.write("**Phase 01 — Baselines:** completed English SMS benchmark comparison. Word unigram/bigram TF-IDF, class-balanced logistic regression and SVM, Multinomial Naive Bayes.")
        st.write("**Phase 02 — Dataset research:** collect independently consented and ethically reviewed Hindi/Hinglish annotations, define a fraud-specific taxonomy, test on contemporary Indian scam messages.")
        st.write("**Phase 03 — Novelty:** test character n-grams, multilingual models, combined text and lexical features, uncertainty calibration, and ablation studies.")
        st.write("**Phase 04 — Paper:** external test set, error analysis, confidence intervals, ethics and limitations; compare with literature. No novelty or publication acceptance is claimed.")
        st.caption("Reference: Almeida & Hidalgo (2011). SMS Spam Collection. UCI Machine Learning Repository. DOI: 10.24432/C5CC84.")
        st.link_button("View original dataset","https://archive.ics.uci.edu/dataset/228/sms+spam+collection")

elif page=="Phishing research":
    header("Large-scale research","Phishing URL model laboratory","Reproducible offline URL-only classifier with registered-domain grouped evaluation and a validation-selected threshold.")
    report=study_metrics()
    if not report:
        st.info("Train the model once by running train_url_model.py in your project environment.")
        st.write("**Dataset:** PhiUSIIL, 235,795 labeled source URLs (UCI). The study uses only 29 lexical features derived from URL strings. No website pages are visited.")
        st.code("python train_url_model.py",language="bash")
        st.caption("Dataset directory: "+str(directories()[0]))
        st.caption("Model directory: "+str(directories()[1]))
    else:
        d=report["dataset"];spl=report["split"]
        c1,c2,c3=st.columns(3)
        c1.metric("Source URLs",f'{d["raw_rows"]:,}')
        c2.metric("Usable URLs",f'{d["usable_rows"]:,}')
        c3.metric("Held-out URLs",f'{spl["test"]["rows"]:,}')
        st.caption(spl["strategy"]+"; no registered-domain overlap across partitions. Validation used for model/threshold selection. Held-out evaluation is not proof of current real-world accuracy.")
        rows=[]
        for model,values in report["models"].items():
            for metric in ("accuracy","precision","recall","f1","roc_auc","average_precision"):
                rows.append({"Model":model,"Metric":metric,"Score":values["test"][metric]})
        fig=px.bar(pd.DataFrame(rows),x="Metric",y="Score",color="Model",barmode="group",height=350,color_discrete_sequence=["#0D9C89","#3769AD"])
        fig.update_yaxes(range=[0,1.05],tickformat=".0%")
        st.subheader("Independent held-out benchmark")
        st.plotly_chart(chart_layout(fig),width="stretch")
        st.dataframe(pd.DataFrame({name:v["test"] for name,v in report["models"].items()}).drop(index="confusion_matrix").T.astype(float).style.format("{:.2%}"),width="stretch")
        st.write("**Deployed model (selected on validation):** "+report["selected_model"])
        st.metric("Validation-selected threshold",fmt(report["threshold"]))
        cm=report["models"][report["selected_model"]]["test"]["confusion_matrix"]
        fig=px.imshow(cm,text_auto=True,x=["Predicted legitimate","Predicted phishing"],y=["Actual legitimate","Actual phishing"],color_continuous_scale=["#E6F4F2","#0C8877"],height=330,aspect="auto")
        fig.update_layout(coloraxis_showscale=False);st.plotly_chart(chart_layout(fig),width="stretch")
        st.subheader("Validation feature importance")
        importance=pd.DataFrame(report["feature_importance"][:12]).sort_values("importance")
        fig=px.bar(importance,y="feature",x="importance",orientation="h",height=350,color_discrete_sequence=["#0D9C89"])
        st.plotly_chart(chart_layout(fig),width="stretch")
        st.caption("Permutation importance: reduction in average precision on a validation sample; global model evidence, not a local prediction explanation.")
        st.download_button("Download experiment metrics",json.dumps(report,indent=2),"phiusiil-evaluation.json","application/json")
    st.subheader("Dataset source")
    st.warning("Dataset shortcut audit: every legitimate URL in this source starts with HTTPS, while many phishing URLs use HTTP. This source-specific correlation can inflate benchmark results. HTTPS does not establish legitimacy; external temporal validation is essential.")
    st.write("Prasad & Chandra (2024), PhiUSIIL Phishing URL (Website), UCI Machine Learning Repository. CC BY 4.0.")
    st.link_button("View UCI benchmark","https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset")
    st.caption("Training data can contain malicious URLs. Do not open them. The URL model does not execute, fetch, or resolve any URL.")

elif page=="Multilingual AI":
    header("Deep learning research","Multilingual message screening","Compare the existing word-based baseline with a local Transformer that represents the meaning of a message as a 384-dimensional vector.")
    st.warning("Experimental cross-lingual transfer: the classifier is trained and evaluated on English SMS spam/ham. Hindi and Hinglish are not independently validated. Neither model establishes fraud or safety.")
    meta=multilingual.study()
    ready=not HOSTED and multilingual.encoder_ready() and meta is not None
    if HOSTED:
        st.info("Live multilingual Transformer inference runs on the developer’s laptop. Below are the actual saved English SMS benchmark results from that training run; use Message scanner for live lightweight inference.")
    elif not ready:
        st.info("The optional local encoder and classifier are not ready. Run prepare_multilingual.py, then train_multilingual.py from your project folder.")
    if meta is not None:
        d=meta["dataset"]
        tm=meta["metrics"]["MiniLM + Logistic Regression"]["test"]
        cols=st.columns(4)
        cols[0].metric("Training records",f'{d["train_rows"]:,}')
        cols[1].metric("Embedding dimensions","384")
        cols[2].metric("English test F1",fmt(tm["f1"]))
        cols[3].metric("English test recall",fmt(tm["recall"]))
        st.caption("Frozen multilingual MiniLM encoder • FP32 local CPU inference • trained logistic-regression head")
    example={"English":"Please verify your account by sharing your OTP.","Hindi":"आपका खाता बंद हो गया है। तुरंत अपना ओटीपी भेजें।","Hinglish":"Aapka account block ho gaya hai. Jaldi OTP bhejo.","Ordinary message":"Kal library mein milte hain."}
    selected=st.selectbox("Sample language",list(example),key="multi_example")
    if st.session_state.get("multi_previous")!=selected:
        st.session_state["multi_message"]=example[selected]
        st.session_state["multi_previous"]=selected
        st.session_state.pop("multi_result",None)
    with st.form("multi_scan"):
        msg=st.text_area("Message (do not include private information)",key="multi_message",height=140,max_chars=MAX_LENGTH)
        run=st.form_submit_button("Compare AI models",type="primary",disabled=not ready)
    if run:
        st.session_state.pop("multi_result",None)
        try:
            with st.spinner("Generating local semantic embedding…"):
                score=multilingual.predict_message(msg)
                baseline=analyze_message(msg)
            if score is None:st.warning("Local model is not ready.")
            else:st.session_state["multi_result"]=(score,baseline)
        except Exception:
            st.error("Multilingual model could not run. Check the local model files and verify the training command.")
    if "multi_result" in st.session_state:
        score,baseline=st.session_state["multi_result"]
        with st.container(border=True):
            a,b=st.columns(2)
            a.metric("Multilingual model spam score",fmt(score))
            b.metric("Existing English model spam score",fmt(baseline["score"]))
            st.caption("Scores come from different classifiers and are not calibrated probabilities of fraud. These scores are not averaged.")
            st.write("**Model threshold:** "+("Above experimental spam threshold" if score>=.5 else "Below experimental spam threshold"))
            if baseline["signals"]:
                st.write("**Warning signs:**")
                for signal in baseline["signals"]:st.write("• "+signal)
            else:st.write("No configured warning patterns found. This does not establish safety.")
            st.info("Review independently; do not send passwords, OTPs or money on the basis of this output.")
    if meta is not None:
        st.subheader("English benchmark • held-out test")
        rows=[]
        for name,results in meta["metrics"].items():
            rows.append({"Model":name,**{k:results["test"][k] for k in ("accuracy","precision","recall","f1","roc_auc")}})
        df=pd.DataFrame(rows)
        st.dataframe(df,hide_index=True,width="stretch")
        long=df.melt(id_vars="Model",value_vars=["precision","recall","f1"],var_name="Metric",value_name="Score")
        st.plotly_chart(chart_layout(px.bar(long,x="Metric",y="Score",color="Model",barmode="group",range_y=[0,1],height=310)),width="stretch")
        st.caption("Same normalized UCI data, same stratified split and fixed 0.5 threshold for both models. The semantic model is not guaranteed to beat the baseline.")
        with st.expander("Confusion matrices and research metadata"):
            for name,results in meta["metrics"].items():
                st.write(name)
                st.dataframe(pd.DataFrame(results["test"]["confusion_matrix"],index=["Actual ham","Actual spam"],columns=["Predicted ham","Predicted spam"]),width="stretch")
            st.json({k:v for k,v in meta.items() if k not in ("weights","intercept")})
        st.download_button("Download evaluation JSON",json.dumps({k:v for k,v in meta.items() if k not in ("weights","intercept")},indent=2),"multilingual-evaluation.json",mime="application/json")
    st.caption("Model: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2. Live encoder inference requires the local installation; the research chart uses saved metrics.")

elif page=="AI safety assistant":
    header("Generative AI • RAG","Ask ScamShield AI","Find source-cited digital safety guidance, with optional responses synthesized by a local language model.")
    st.info("**Suspected financial fraud in India?** Contact your bank through its verified channel without delay, call **1930**, and use the [National Cyber Crime Reporting Portal](https://www.cybercrime.gov.in/). Do not wait for an AI response.")
    try:
        docs,kb_hash,_,_=rag.build_index()
    except Exception:
        docs=[];kb_hash=None
        st.error("The curated knowledge base could not be loaded. Check the project files.")
    cols=st.columns(3)
    cols[0].metric("Curated guidance records",len(docs))
    cols[1].metric("Supported answer languages","3")
    cols[2].metric("Local GenAI","Local only" if HOSTED else ("Enabled" if rag.allow_local_generation() else "Optional"))
    assistant_tab, research_tab, kb_tab=st.tabs(["Ask the assistant","Retrieval research","Knowledge base"])
    with assistant_tab:
        st.caption("This assistant is educational. Do not include passwords, OTPs, card details, personal identity numbers or evidence containing private information. Your question is not entered into the research database.")
        examples={"Ask your own question":"","Suspicious bank call":"Someone claims my bank account is blocked and asks for my OTP.","UPI refund":"Refund lene ke liye QR scan karu aur UPI PIN daalu?","Hindi job offer":"घर बैठे नौकरी के लिए भर्ती शुल्क माँगा गया।","Digital arrest":"Police ban kar video call me digital arrest ki dhamki de rahe hain.","Money deducted":"Mere account se paise kat gaye, complaint kaha karu?"}
        example=st.selectbox("Try a fictional scenario",list(examples),key="rag_example")
        if st.session_state.get("rag_example_previous")!=example:
            st.session_state["rag_question"]=examples[example]
            st.session_state["rag_example_previous"]=example
            st.session_state.pop("rag_answer",None)
        with st.form("rag_query"):
            question=st.text_area("Ask about a suspicious situation",height=120,max_chars=rag.MAX_QUERY,key="rag_question")
            left,right=st.columns(2)
            language=left.selectbox("Answer language",list(rag.LANGUAGES),key="rag_lang")
            semantic=right.checkbox("Use semantic MiniLM retrieval",value=False,disabled=HOSTED,help="Optional existing multilingual encoder; slower on CPU.")
            use_llm=st.checkbox("Generate a local AI explanation (Qwen2.5)",value=rag.allow_local_generation(),disabled=not rag.allow_local_generation())
            if HOSTED:st.caption("This hosted demo retrieves source-cited guidance without calling a language model. Live Qwen generation is available on the local version.")
            elif not rag.allow_local_generation():st.caption("Retrieval works now. Local GenAI is available only after installing the local model and explicitly enabling it on the server.")
            run=st.form_submit_button("Get safety guidance",type="primary",width="stretch",disabled=not docs)
        if run:
            st.session_state.pop("rag_answer",None)
            try:
                with st.spinner("Finding relevant official guidance…"):
                    try:res=rag.retrieve(question,language,semantic=semantic)
                    except Exception:
                        if not semantic:raise
                        st.warning("Semantic encoder unavailable; using lightweight retrieval.")
                        res=rag.retrieve(question,language,semantic=False)
                generated=None;warning=None
                # Prioritize source evidence for urgency, rather than waiting for a local LLM.
                if use_llm and res["hits"] and not res["urgent"]:
                    try:
                        with st.spinner("Generating a local, source-cited explanation…"):
                            generated=rag.generate_local(res)
                    except Exception:
                        warning="Local model did not produce a validated cited response. Showing retrieved official guidance instead."
                elif use_llm and res["urgent"]:
                    warning="Potential financial loss detected. The assistant prioritizes immediate verified reporting guidance."
                # Do not retain the question in result metadata or in downloadable reports.
                st.session_state["rag_answer"]={**{k:v for k,v in res.items() if k!="query"},"generated":generated,"warning":warning}
            except ValueError as exc:st.error(str(exc))
            except Exception:st.error("Guidance could not be retrieved. Try a shorter question or choose an example.")
        if "rag_answer" in st.session_state:
            r=st.session_state.rag_answer
            st.subheader("Guidance")
            if r["urgent"]:
                st.error("Possible financial loss: contact your bank through a verified channel and the official 1930 helpline promptly.")
            if r["warning"]:st.warning(r["warning"])
            if not r["hits"]:
                st.info("No sufficiently relevant digital-safety guidance was found in the curated knowledge base. Rephrase the question or consult an official source directly.")
            else:
                if r["generated"]:
                    with st.container(border=True):
                        st.subheader("Local AI explanation")
                        st.caption("Experimental synthesis — source IDs checked, factual support not automatically guaranteed. Verify against the official guidance below.")
                        for claim in r["generated"]["claims"]:
                            st.text(claim["text"])
                            st.caption("Sources: "+", ".join(claim["source_ids"]))
                        st.caption(f'{r["generated"]["model"]} · {r["generated"]["elapsed_seconds"]} seconds · Local generation')
                st.subheader("Retrieved official guidance")
                st.caption(r["method"]+" · relevance scores are text similarities, not scam probabilities.")
                for hit in r["hits"]:
                    with st.container(border=True):
                        a,b=st.columns([3,1])
                        a.markdown(f'**{hit["title"]}**')
                        b.caption(hit["id"])
                        st.write(hit["text"])
                        st.caption(f'{hit["publisher"]} • {hit["source"]} • reviewed {hit["verified_date"]}')
                        st.link_button("Open official source",hit["url"])
                packet={"version":__version__,"mode":"local_genai_with_rag" if r["generated"] else "retrieval_only","language":r["language"],"method":r["method"],"kb_sha256":r["kb_sha256"],
                        "sources":[{k:d[k] for k in ("id","publisher","source","url","text","verified_date")} for d in r["hits"]],
                        "generated_explanation":r["generated"],"limitations":"Educational source summary; no safety or fraud verdict. Review generated content; source membership is not fact verification. Raw question excluded."}
                st.download_button("Download safety guidance report",json.dumps(packet,ensure_ascii=False,indent=2),"scamshield-ai-guidance.json",mime="application/json")
    with research_tab:
        if HOSTED:
            with st.expander("Recorded local GenAI demonstration"):
                st.caption("Actual developer-reported local run of verify_rag.py --live, 22 December 2026; recorded output, not live generation.")
                st.write("Scenario: suspicious QR-code cashback request.")
                st.text("Do not scan a QR code and enter a PIN to receive cashback or payment from an unknown person.")
                st.caption("Qwen2.5:1.5b-instruct • 136.47 seconds • cited source ID: upi_qr")
                st.caption("Structural citation check passed. Human factual review is still required.")
                for doc in docs:
                    if doc["id"] == "upi_qr":
                        st.link_button("View cited official source",doc["url"])
        st.subheader("Retrieval evaluation")
        st.caption("33 authored demonstration questions, including unrelated queries. This is a development check, not representative real-user accuracy or a measure of generated-answer quality.")
        if st.button("Evaluate lexical retrieval",key="rag_eval"):
            from evaluate_rag import evaluate
            st.session_state["rag_evaluation"]=evaluate()
        result=st.session_state.get("rag_evaluation")
        if not result:
            try:
                saved=json.loads((ROOT/("cloud_assets" if HOSTED else "runtime")/"rag_eval_lexical.json").read_text(encoding="utf-8"))
                if saved.get("kb_sha256")==kb_hash:result=saved
            except (OSError,ValueError):pass
        if result:
            o=result["overall"]
            c=st.columns(3);c[0].metric("Hit rate @3",fmt(o["hit_rate_at_3"]));c[1].metric("Top-1 retrieval",fmt(o["top1_accuracy"]));c[2].metric("Out-of-scope abstention",fmt(o["out_of_scope_abstention"]))
            rows=[{"Language":lang,"Hit rate @3":v["hit_rate_at_3"],"Top-1 retrieval":v["top1_accuracy"],"Abstention":v["out_of_scope_abstention"]} for lang,v in result["by_language"].items()]
            frame=pd.DataFrame(rows);st.dataframe(frame,hide_index=True,width="stretch")
            chart=frame.melt(id_vars="Language",var_name="Metric",value_name="Score")
            st.plotly_chart(chart_layout(px.bar(chart,x="Language",y="Score",color="Metric",barmode="group",range_y=[0,1],height=300)),width="stretch")
            st.download_button("Download retrieval evaluation",json.dumps(result,indent=2),"rag-retrieval-evaluation.json",mime="application/json")
        st.caption("Assess generated replies separately with human-reviewed citation entailment, prevention usefulness and hallucination checks. Structural citation validation does not prove an answer is correct.")
    with kb_tab:
        st.subheader("Curated source library")
        st.caption("Locally indexed paraphrases of official public guidance. No user text enters the SQLite knowledge base. Sources are a dated snapshot, not live monitoring.")
        for d in docs:
            with st.expander(d["title"]+" · "+d["publisher"]):
                st.write(d["content"]["English"])
                st.caption(d["source"]+" • reviewed "+d["verified_date"])
                st.link_button("View primary source",d["url"])

elif page=="Data & privacy" and HOSTED:
    header("Responsible AI","Data and privacy","Public research demonstration; visitor feedback storage is disabled.")
    a,b,c=st.columns(3)
    a.metric("Feedback collection","Off")
    b.metric("Visitor research database","Disabled")
    c.metric("Raw inputs saved by app","No")
    st.warning("Do not upload private or confidential information. Inputs are processed in memory on the hosting service, which may separately retain request/network logs. Use non-sensitive fictional samples.")
    st.write("Session results are available during your visit. The local application includes optional consent-based structured feedback storage. The public demonstration does not collect this data.")
    st.write("Only public-dataset model artifacts and aggregate research results are deployed. Local research databases and user submissions are not uploaded.")

elif page=="Data & privacy":
    header("Responsible AI","Data and privacy","Transparent, consent-based research data collection.")
    try:
        stats=storage.stats()
        a,b,c=st.columns(3)
        a.metric("Opt-in feedback records",stats["total"])
        b.metric("Database backend","PostgreSQL" if stats["persistent"] else "SQLite")
        c.metric("Raw content stored","None")
        st.caption("Aggregates cover voluntary submissions only, not all scans or all site visitors.")
        if stats["labels"]:
            st.subheader("Community feedback labels")
            st.bar_chart(pd.DataFrame({"Count":stats["labels"]}))
        else: st.info("No consented feedback records yet.")
        if not stats["persistent"]: st.warning("SQLite persists on a normal local disk. Free cloud instances may discard local files on restarts. Configure a persistent PostgreSQL backend before relying on collected research data.")
    except Exception:
        st.error("Research database unavailable.")
    st.subheader("What the app stores")
    st.markdown("- With explicit opt-in only: UTC date, content type, rounded spam-model score, risk label, count of warning indicators, coarse language hint, self-reported label, length band, model version.\n- Not stored in the feedback database: raw text, images, PDFs, audio, video, transcripts, extracted document text, complete URL, domain, names, usernames, emails, phone numbers, device identifiers or IP addresses.\n- The hosting platform may separately process request/network logs and the app processes inputs in memory. Do not submit sensitive data.\n- Session summaries stay in session memory and may be cleared from Overview.\n- Voluntary labels are unverified; no automatic retraining occurs.")
    st.subheader("Research participation")
    st.write("Participation is optional. Because submissions have no user identifier, individual records cannot be reliably located for deletion. Do not participate if this is a concern. Persistent dataset governance, retention and ethics review must be established before publication.")

elif page=="Safety guide":
    header("Practical guidance","Recognize and respond to scams","A screening score should never replace independent verification.")
    st.markdown("### Before you respond\n- Never provide an OTP, UPI PIN, password or banking credentials to another person.\n- Be skeptical of unsolicited prizes, jobs or loans that require an advance fee.\n- Use official apps, known websites or independently verified contact information.\n- Avoid opening unknown shortened links or installing apps requested by strangers.\n- If you have already transferred money, contact your bank promptly and report the incident through official channels.")
    st.markdown("### Official reporting in India\nUse the Government of India National Cyber Crime Reporting Portal for reporting suspected cybercrime. ScamShield AI is not affiliated with law enforcement.")
    st.link_button("National Cyber Crime Reporting Portal","https://cybercrime.gov.in/")
    st.subheader("Limitations")
    st.write("ScamShield cannot verify identities, ownership, bank transactions, screenshots, live website reputation, or whether a message is truly fraudulent. Legitimate content can contain warning signs, and scams can avoid them.")

elif page=="About":
    header("Creator & academic project","About ScamShield AI","An M.Tech Artificial Intelligence & Data Science research prototype.")
    with st.container(border=True):
        st.title(PROFILE["name"])
        st.write(PROFILE["education"])
        st.write(PROFILE["postgraduate"])
        st.write(PROFILE["bio"])
        if HOSTED and not PROFILE.get("github"):
            PROFILE["github"] = "https://github.com/rawi27272"
        links=[(label,PROFILE[field]) for label,field in [("LinkedIn","linkedin"),("Instagram","instagram"),("Facebook","facebook"),("GitHub","github")] if PROFILE.get(field,"").startswith("https://")]
        if links:
            cols=st.columns(len(links))
            for col,(label,url) in zip(cols,links):
                col.link_button(label,url,width="stretch")
        else: st.caption("Verified social profile links have not been provided.")
    st.subheader("Project objective")
    st.write("Develop an explainable, low-cost digital screening tool and a reproducible experimental framework for identifying spam-related signals, with an eventual focus on multilingual digital scams.")
    st.markdown("**Technology:** Python · scikit-learn · Streamlit · Plotly · SQLite / PostgreSQL")
    st.caption("Version "+__version__+" · Educational prototype; not a guarantee of security.")

st.divider()
st.caption("ScamShield AI • M.Tech research prototype • Screening only, not verification")
