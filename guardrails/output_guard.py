import re
ALLOW={"support.example.com"}
def clean_output(text):
 text=re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}","[EMAIL REDACTED]",text)
 text=re.sub(r"(?<!\d)\d{10}(?!\d)","[PHONE REDACTED]",text)
 text=re.sub(r"(?<!\d)\d{16}(?!\d)","[CARD REDACTED]",text)
 def repl(m):
  url=m.group(0); domain=re.sub(r"^https?://","",url).split("/")[0].lower()
  return url if domain in ALLOW else "[LINK REMOVED]"
 return re.sub(r"https?://[^\s]+",repl,text)
