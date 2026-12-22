import re
from urllib.parse import urlsplit

RULES = {
    "Payment or advance fee": r"\b(?:registration fee|processing fee|pay now|advance payment|deposit|refund fee|transfer money|send money|upfront|payment required|paise bhej|fees? jama|राशि जमा|पैसे भेज)\b",
    "Account or OTP request": r"\b(?:otp|one.time password|pin|password|cvv|verify your account|kyc update|share your code|ओटीपी|पासवर्ड)\b",
    "Unsolicited reward": r"\b(?:won|lottery|winner|jackpot|free gift|cash prize|claim your reward|congratulations|inaam|लॉटरी|इनाम)\b",
    "Urgent pressure": r"\b(?:urgent|immediately|expires today|last chance|account blocked|account suspended|act now|limited time|jaldi|turant|तुरंत|अभी)\b",
    "Unverified job offer": r"\b(?:work from home|part.time job|guaranteed job|daily income|earn money|recruitment fee|job offer|ghar baithe|नौकरी)\b",
    "Suspicious financial promise": r"\b(?:guaranteed return|double your money|investment opportunity|instant loan|guaranteed profit|crypto profit|paisa double|पैसा डबल)\b",
}
URL_PATTERN = re.compile(r"(?i)(?:https?://|www\.)[^\s<>]+")

def detect_signals(message):
    hits = [label for label,pattern in RULES.items() if re.search(pattern,message,re.IGNORECASE)]
    if URL_PATTERN.search(message):
        hits.append("Contains a web link")
    return hits

def language_hint(text):
    if re.search(r"[\u0900-\u097F]",text):
        return "Devanagari present"
    if re.search(r"\b(?:aap|apka|aapka|paise|bhejo|jaldi|turant|karo|kijiye|ghar baithe|ho gaya|kaise|hai|hain)\b",text,re.I):
        return "Possible Hinglish"
    return "English / other Latin-script text"

def inspect_url(url):
    url = url.strip()
    if not url or len(url)>2048:
        raise ValueError("Enter a URL of up to 2,048 characters.")
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://",url):
        url = "https://" + url
    try:
        parts = urlsplit(url)
        host = parts.hostname
        if parts.scheme not in ("http","https") or not host or "." not in host or re.search(r"\s",host):
            raise ValueError
        _ = parts.port
    except ValueError:
        raise ValueError("Enter a valid HTTP or HTTPS web address.") from None
    reasons = []
    if parts.scheme == "http": reasons.append("Uses unencrypted HTTP")
    if parts.username or parts.password: reasons.append("Contains embedded credentials")
    if re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}",host): reasons.append("Uses an IP address instead of a domain")
    if "xn--" in host or any(ord(c)>127 for c in host): reasons.append("Uses an internationalized domain; verify lookalike characters")
    if len(host.split("."))>=5: reasons.append("Unusually deep subdomain structure")
    if len(url)>120: reasons.append("Unusually long URL")
    if host.lower() in {"bit.ly","tinyurl.com","t.co","is.gd","cutt.ly","shorturl.at"}: reasons.append("Shortened link conceals its destination")
    if re.search(r"(?:login|verify|kyc|secure|update|reward|account)",host,re.I): reasons.append("Domain includes account or reward-related words")
    if host.count("-")>=3: reasons.append("Multiple hyphens in the domain")
    return {"host":host,"signals":reasons,"level":"Multiple flags" if len(reasons)>=3 else "Some flags" if reasons else "No lexical flags"}

def analyze_message(message):
    from .model import score_message
    result = score_message(message)
    signals = detect_signals(message)
    language = language_hint(message)
    result.update(signals=signals,language=language)
    if "Devanagari" in language or "Possible Hinglish" in language or result["coverage"]==0:
        result["level"]="Review manually"
        result["limited_language"]=True
    else:
        result["level"]="High concern" if result["score"]>=.75 else "Needs review" if result["score"]>=.35 or len(signals)>=2 else "Lower concern"
        result["limited_language"]=False
    return result
