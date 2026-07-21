# emotion_detection.py
# Version: 2a_emotion_detection

from ibm_cloud_sdk_core.authenticators import IAMAuthenticator
from ibm_watson import NaturalLanguageUnderstandingV1

# ---------- Configure Watson credentials ----------
# Replace with your real credentials (or read from environment variables)
API_KEY = "YOUR_API_KEY"
SERVICE_URL = "YOUR_SERVICE_URL"

authenticator = IAMAuthenticator(API_KEY)
nlu = NaturalLanguageUnderstandingV1(version="2021-08-01", authenticator=authenticator)
nlu.set_service_url(SERVICE_URL)

def emotion_detector(text: str):
 """
 Detect emotions in the given text using Watson NLP (NLU Emotion/Tone).
 Returns a basic dictionary with detected emotions.
 """
 if not text:
 return {"error": "Blank input"}, 400

 response = nlu.tone(
 tone_input=text,
 content_type="text/plain",
 ).get_result()

 # You can adjust this parsing based on your Watson response structure
 tones = response.get("document_tone", {}).get("tones", [])
 if not tones:
 return {"emotion": None, "score": None, "all_emotions": []}

 # pick the top emotion by score
 top = max(tones, key=lambda x: x.get("score", 0))
 return {
 "emotion": top.get("tone_name"),
 "score": top.get("score"),
 "all_emotions": [{"tone": t.get("tone_name"), "score": t.get("score")} for t in tones]
 }
