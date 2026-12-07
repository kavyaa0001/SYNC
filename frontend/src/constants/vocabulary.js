// Local fallback vocabulary & contextual cues when running frontend standalone (e.g. Vercel without backend)

export const STARTER_VOCAB_ITEMS = [
  { gloss: "Hello", category: "Greeting", cue: "Open palm raised near forehead/temple, move outward in a wave.", keywords: ["hello", "hi", "hey"] },
  { gloss: "Thank You", category: "Politeness", cue: "Fingertips touch chin and move forward toward the listener.", keywords: ["thank", "thanks"] },
  { gloss: "Help", category: "Urgent", cue: "Closed fist (thumbs-up) resting on opposite open palm, lift upward together.", keywords: ["help", "assist", "support"] },
  { gloss: "Doctor", category: "Medical", cue: "Tap inner wrist pulse point with index and middle fingers.", keywords: ["doctor", "nurse", "hospital"] },
  { gloss: "Water", category: "Basic Need", cue: "W-handshape (three fingers up) tapped twice gently against the chin.", keywords: ["water", "drink", "thirsty"] },
  { gloss: "Yes", category: "Response", cue: "Closed fist nodding up and down at the wrist.", keywords: ["yes", "yeah", "ok", "okay", "sure"] },
  { gloss: "No", category: "Response", cue: "Index and middle fingers snap shut onto the thumb twice.", keywords: ["no", "nope", "not"] },
  { gloss: "Please", category: "Politeness", cue: "Flat open palm placed on center of chest, rub in a gentle circle.", keywords: ["please", "kindly"] },
  { gloss: "Emergency", category: "Urgent", cue: "E-handshape shaken firmly side-to-side with urgency.", keywords: ["emergency", "urgent", "ambulance"] },
  { gloss: "How are you", category: "Greeting", cue: "Curved hands backs-together rotate forward into thumbs-up / point.", keywords: ["how are you", "feeling", "doing"] },
  { gloss: "Sorry", category: "Politeness", cue: "Closed fist placed on chest and moved in a slow circle.", keywords: ["sorry", "apologize", "excuse"] },
  { gloss: "Good Morning", category: "Greeting", cue: "Chin-to-palm 'good' followed by forearm rising like the morning sun.", keywords: ["morning", "good morning"] },
  { gloss: "Pain", category: "Medical", cue: "Two extended index fingers pointed toward each other, twist alternately.", keywords: ["pain", "hurt", "ache"] },
  { gloss: "Medicine", category: "Medical", cue: "Middle finger tips circles into the center of the opposite open palm.", keywords: ["medicine", "pill", "medication"] },
  { gloss: "Wait", category: "Action", cue: "Both open hands palms-up with fingers wiggling slightly forward.", keywords: ["wait", "hold", "moment"] },
  { gloss: "Understand", category: "Response", cue: "Closed fist near temple flicks index finger straight upward.", keywords: ["understand", "got it", "clear"] },
  { gloss: "Bathroom", category: "Basic Need", cue: "T-handshape (thumb tucked under index) shaken side-to-side.", keywords: ["bathroom", "restroom", "washroom"] },
  { gloss: "Family", category: "Social", cue: "Both F-handshapes touching in front, arc outward until pinky edges meet.", keywords: ["family", "home", "parents"] },
  { gloss: "Fine", category: "Response", cue: "Open hand thumb-tip taps the center of the chest.", keywords: ["fine", "good", "well"] },
  { gloss: "Goodbye", category: "Greeting", cue: "Open palm raised upright, fold fingers down repeatedly in a wave.", keywords: ["goodbye", "bye", "farewell"] },
];

export function matchLocalPrompts(text) {
  const lower = (text || "").toLowerCase();
  if (!lower.trim()) return [];
  return STARTER_VOCAB_ITEMS.filter(
    (item) =>
      lower.includes(item.gloss.toLowerCase()) ||
      item.keywords.some((kw) => lower.includes(kw))
  ).slice(0, 6);
}
