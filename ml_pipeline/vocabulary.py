"""Starter vocabulary of 20 essential ISL/ASL conversational phrases and visual sign cues."""

from typing import Dict, List

STARTER_VOCABULARY: List[str] = [
    "Hello",
    "Thank You",
    "Help",
    "Doctor",
    "Water",
    "Yes",
    "No",
    "Please",
    "Emergency",
    "How are you",
    "Sorry",
    "Good Morning",
    "Pain",
    "Medicine",
    "Wait",
    "Understand",
    "Bathroom",
    "Family",
    "Fine",
    "Goodbye",
]

SIGN_VISUAL_CUES: Dict[str, Dict[str, object]] = {
    "Hello": {
        "category": "Greeting",
        "cue": "Open palm raised near forehead/temple, move outward in a wave.",
        "keywords": ["hello", "hi", "hey", "greetings", "welcome"],
    },
    "Thank You": {
        "category": "Politeness",
        "cue": "Fingertips touch chin and move forward toward the listener.",
        "keywords": ["thank", "thanks", "grateful", "appreciate"],
    },
    "Help": {
        "category": "Urgent",
        "cue": "Closed fist (thumbs-up) resting on opposite open palm, lift upward together.",
        "keywords": ["help", "assist", "support", "aid"],
    },
    "Doctor": {
        "category": "Medical",
        "cue": "Tap inner wrist pulse point with index and middle fingers.",
        "keywords": ["doctor", "physician", "nurse", "hospital", "clinic"],
    },
    "Water": {
        "category": "Basic Need",
        "cue": "W-handshape (three fingers up) tapped twice gently against the chin.",
        "keywords": ["water", "drink", "thirsty", "hydrate"],
    },
    "Yes": {
        "category": "Response",
        "cue": "Closed fist nodding up and down at the wrist.",
        "keywords": ["yes", "yeah", "correct", "agree", "okay", "ok", "sure"],
    },
    "No": {
        "category": "Response",
        "cue": "Index and middle fingers snap shut onto the thumb twice.",
        "keywords": ["no", "nope", "not", "never", "disagree"],
    },
    "Please": {
        "category": "Politeness",
        "cue": "Flat open palm placed on center of chest, rub in a gentle circle.",
        "keywords": ["please", "kindly"],
    },
    "Emergency": {
        "category": "Urgent",
        "cue": "E-handshape shaken firmly side-to-side with urgency.",
        "keywords": ["emergency", "urgent", "911", "ambulance", "danger"],
    },
    "How are you": {
        "category": "Greeting",
        "cue": "Curved hands backs-together rotate forward into thumbs-up / point.",
        "keywords": ["how are you", "feeling", "doing", "how's it going"],
    },
    "Sorry": {
        "category": "Politeness",
        "cue": "Closed fist placed on chest and moved in a slow circle.",
        "keywords": ["sorry", "apologize", "excuse", "pardon"],
    },
    "Good Morning": {
        "category": "Greeting",
        "cue": "Chin-to-palm 'good' followed by forearm rising like the morning sun.",
        "keywords": ["morning", "good morning", "sunrise"],
    },
    "Pain": {
        "category": "Medical",
        "cue": "Two extended index fingers pointed toward each other, twist alternately.",
        "keywords": ["pain", "hurt", "hurts", "ache", "sore"],
    },
    "Medicine": {
        "category": "Medical",
        "cue": "Middle finger tips circles into the center of the opposite open palm.",
        "keywords": ["medicine", "medication", "pill", "prescription", "drug"],
    },
    "Wait": {
        "category": "Action",
        "cue": "Both open hands palms-up with fingers wiggling slightly forward.",
        "keywords": ["wait", "hold", "moment", "pause", "second"],
    },
    "Understand": {
        "category": "Response",
        "cue": "Closed fist near temple flicks index finger straight upward.",
        "keywords": ["understand", "got it", "clear", "know", "comprehend"],
    },
    "Bathroom": {
        "category": "Basic Need",
        "cue": "T-handshape (thumb tucked under index) shaken side-to-side.",
        "keywords": ["bathroom", "restroom", "toilet", "washroom"],
    },
    "Family": {
        "category": "Social",
        "cue": "Both F-handshapes touching in front, arc outward until pinky edges meet.",
        "keywords": ["family", "parents", "mother", "father", "home"],
    },
    "Fine": {
        "category": "Response",
        "cue": "Open hand thumb-tip taps the center of the chest.",
        "keywords": ["fine", "good", "well", "alright", "better"],
    },
    "Goodbye": {
        "category": "Greeting",
        "cue": "Open palm raised upright, fold fingers down repeatedly in a wave.",
        "keywords": ["goodbye", "bye", "see you", "farewell"],
    },
}


def match_contextual_prompts(text: str, vocabulary: List[str] | None = None) -> List[Dict[str, object]]:
    """Return matching contextual sign prompt cards for spoken text."""
    if not text or not text.strip():
        return []

    lowered = text.lower()
    vocab = vocabulary or STARTER_VOCABULARY
    matches: List[Dict[str, object]] = []

    for gloss in vocab:
        info = SIGN_VISUAL_CUES.get(gloss)
        if not info:
            if gloss.lower() in lowered:
                matches.append(
                    {
                        "gloss": gloss,
                        "category": "Custom",
                        "cue": f"Custom trained sign for '{gloss}'.",
                    }
                )
            continue

        keywords = info.get("keywords", [])
        if gloss.lower() in lowered or any(kw in lowered for kw in keywords):
            matches.append(
                {
                    "gloss": gloss,
                    "category": info["category"],
                    "cue": info["cue"],
                }
            )

    return matches[:6]
