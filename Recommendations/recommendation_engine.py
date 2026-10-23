"""Cautious, transparent recommendations based on Lycora Lens predictions.

The confidence threshold below is an application review cue, not a threshold
learned or calibrated from validation data. The RGB and thermal scores are never
combined: their labels describe different tasks and their confidence values are
not treated as comparable.
"""

from __future__ import annotations

import math
from typing import Any

LOW_CONFIDENCE_THRESHOLD = 0.60
SUPPORTED_SEVERITIES = {"LOW", "MEDIUM", "HIGH"}

DISEASE_RULES = {
    "Bacterial_spot": "bacterial_spot",
    "Early_blight": "early_blight",
    "Healthy": "healthy",
    "Late_blight": "late_blight",
    "Leaf_Mold": "leaf_mold",
    "MosaicVirus": "mosaic_virus",
    "Septoria_leaf_spot": "septoria_leaf_spot",
    "Spider_mites_Two_spotted_spider_mite": "spider_mites",
    "Target_Spot": "target_spot",
    "YellowLeaf__Curl_Virus": "yellow_leaf_curl_virus",
}

TRANSLATIONS = {
    "en": {
        "title": "Farmer Recommendations",
        "disease_label": "RGB model result",
        "severity_label": "Thermal severity estimate",
        "severity_low": "Low", "severity_medium": "Medium", "severity_high": "High",
        "next_steps": "Suggested next steps",
        "reason_label": "Why this may help",
        "uncertainty_title": "Uncertainty and limitations",
        "expert_title": "When to seek expert help",
        "expert": "Ask a local agricultural extension officer or qualified plant-health expert to confirm the issue before choosing disease-specific treatment, especially if symptoms spread or worsen.",
        "expert_healthy": "If new or spreading symptoms appear, ask a local agricultural extension officer or qualified plant-health expert to confirm what is happening.",
        "expert_high": "Because the thermal estimate is High, promptly seek an agricultural extension officer or qualified plant-health expert to review the plant and its growing conditions.",
        "unavailable": "Reliable recommendations cannot be generated because one or more model outputs are missing or failed. Upload a clear paired image again; do not treat a missing result as a prediction.",
        "unknown_class": "The RGB result is not in the supported class list, so disease-specific guidance was withheld.",
        "unknown_severity": "The thermal result is not one of Low, Medium, or High, so severity guidance was withheld.",
        "general_uncertainty": "These are model estimates from images, not a confirmed diagnosis. Image quality, lighting, environment, and model limitations can affect results. The RGB and thermal models assess different things and do not prove a cause-and-effect relationship.",
        "thermal_pseudo": "Thermal severity is experimental and was trained with rule-generated pseudo-labels. It does not prove disease, identify a pathogen, or independently confirm the RGB result.",
        "low_confidence": "At least one model's returned confidence is below the app's documented {threshold:.0%} review cue. This cue is not a validated decision threshold, and model confidence is not a guarantee of correctness.",
        "confidence_missing": "At least one model did not return a usable confidence value, so confidence-based certainty cannot be assessed.",
        "healthy_thermal_elevated": "The RGB model returned Healthy while the thermal estimate is {severity}. These outputs are not direct contradictions: thermal severity is a separate, experimental estimate. Inspect visible symptoms and growing conditions; do not infer a disease from the thermal result.",
        "disease_thermal_low": "The RGB model returned {disease} while thermal severity is Low. A Low thermal estimate does not rule out visible disease, and the RGB result is not confirmed by the thermal model.",
        "fusion_incomplete": "The fusion module reports an incomplete assessment. Guidance is limited until both model results are available.",
        "inspect": "Inspect the predicted leaf and nearby leaves for similar or changing symptoms.",
        "inspect_reason": "A single image may not represent the whole plant; checking nearby leaves gives useful context.",
        "monitor": "Keep monitoring the plant and note any changes, using dated photographs if helpful.",
        "monitor_reason": "A record helps you see whether visible symptoms are stable or spreading over time.",
        "clean_tools": "Clean hands and tools between plants, and avoid handling healthy plants immediately after affected plants.",
        "clean_tools_reason": "Basic hygiene reduces avoidable transfer of plant material between plants.",
        "airflow": "Where practical, avoid unnecessarily wetting foliage and maintain airflow around the plant.",
        "airflow_reason": "These are general plant-care steps; they do not confirm or treat the predicted condition.",
        "healthy_action": "Continue routine plant checks and watch for new changes.",
        "healthy_reason": "The model did not detect a listed disease in this RGB image, but that does not guarantee the plant is disease-free.",
        "spot_action": "Photograph the visible spots and check nearby leaves during the next inspection.",
        "spot_reason": "The RGB category is a leaf-spot class; tracking the visible pattern can help an expert assess it.",
        "early_action": "Record where the visible leaf changes occur and check whether they appear on additional leaves.",
        "early_reason": "The model returned Early blight; documenting observed changes supports follow-up without assuming the prediction is confirmed.",
        "late_action": "If symptoms are spreading quickly or affecting several leaves, seek prompt expert confirmation.",
        "late_reason": "The model returned Late blight, but an image classification alone cannot confirm the condition.",
        "mold_action": "Inspect the plant's airflow and whether foliage stays wet; continue monitoring the visible leaf changes.",
        "mold_reason": "The model returned Leaf Mold; checking growing conditions provides context but does not verify the label.",
        "virus_action": "Have a qualified local expert review the plant before deciding on disease-specific action.",
        "virus_reason": "The model returned a virus-related category, which should be confirmed by an expert rather than assumed from an image.",
        "septoria_action": "Photograph the visible marks and monitor nearby leaves for changes.",
        "septoria_reason": "The model returned Septoria leaf spot; a dated record can help an expert review the symptoms.",
        "mite_action": "Carefully inspect the undersides of leaves and nearby foliage for visible changes.",
        "mite_reason": "The model returned a spider-mite category; checking leaf undersides is a practical observation step, not confirmation.",
        "target_action": "Photograph the affected area and compare it with nearby leaves over the next few inspections.",
        "target_reason": "The model returned Target Spot; tracking visible changes helps distinguish a persistent pattern from image noise.",
        "curl_action": "Ask a local agricultural expert to review the plant if curling or yellowing is visible before taking disease-specific action.",
        "curl_reason": "The model returned a yellow-leaf-curl-virus category, which an image model cannot independently confirm.",
        "thermal_low": "Continue monitoring and check again if visible symptoms or growing conditions change.",
        "thermal_low_reason": "The thermal model returned Low; this is an estimate and not proof that the plant has no stress or disease.",
        "thermal_medium": "Inspect the plant and compare the estimate with visible symptoms and current growing conditions.",
        "thermal_medium_reason": "Medium is a model category based on experimental pseudo-labels, not a verified biological severity measure.",
        "thermal_high": "Promptly inspect the plant and its growing conditions, then seek agricultural expert confirmation.",
        "thermal_high_reason": "High is an experimental thermal estimate; elevated leaf temperature can have different possible explanations.",
    },
    "ta": {
        "title": "விவசாயிக்கான பரிந்துரைகள்",
        "disease_label": "RGB மாதிரி முடிவு", "severity_label": "வெப்ப தீவிர மதிப்பீடு",
        "severity_low": "குறைவு", "severity_medium": "மிதம்", "severity_high": "அதிகம்",
        "next_steps": "பரிந்துரைக்கப்படும் அடுத்த படிகள்", "reason_label": "இது ஏன் உதவலாம்",
        "uncertainty_title": "நிச்சயமின்மை மற்றும் வரம்புகள்", "expert_title": "எப்போது நிபுணரை அணுக வேண்டும்",
        "expert": "நோய்க்கான குறிப்பிட்ட சிகிச்சையைத் தேர்வுசெய்வதற்கு முன், குறிப்பாக அறிகுறிகள் பரவினால் அல்லது மோசமானால், உள்ளூர் வேளாண்மை விரிவாக்க அலுவலர் அல்லது தகுதியான தாவர நல நிபுணரிடம் உறுதிப்படுத்துங்கள்.",
        "expert_healthy": "புதிய அல்லது பரவும் அறிகுறிகள் தோன்றினால், உள்ளூர் வேளாண்மை விரிவாக்க அலுவலர் அல்லது தகுதியான தாவர நல நிபுணரிடம் உறுதிப்படுத்துங்கள்.",
        "expert_high": "வெப்ப தீவிர மதிப்பீடு அதிகம் என்பதால், செடியையும் வளர்ப்பு சூழலையும் வேளாண்மை விரிவாக்க அலுவலர் அல்லது தகுதியான தாவர நல நிபுணர் விரைவில் மதிப்பாய்வு செய்யுங்கள்.",
        "unavailable": "ஒன்று அல்லது அதற்கு மேற்பட்ட மாதிரி முடிவுகள் இல்லை அல்லது தோல்வியடைந்ததால் நம்பகமான பரிந்துரைகளை உருவாக்க முடியவில்லை. தெளிவான பட இணைப்பை மீண்டும் பதிவேற்றுங்கள்; இல்லாத முடிவை கணிப்பாகக் கருத வேண்டாம்.",
        "unknown_class": "RGB முடிவு ஆதரிக்கப்படும் வகுப்புப் பட்டியலில் இல்லை; எனவே நோய் சார்ந்த வழிகாட்டல் வழங்கப்படவில்லை.",
        "unknown_severity": "வெப்ப முடிவு Low, Medium அல்லது High அல்ல; எனவே தீவிரம் சார்ந்த வழிகாட்டல் வழங்கப்படவில்லை.",
        "general_uncertainty": "இவை படங்களிலிருந்து பெறப்பட்ட மாதிரி மதிப்பீடுகள்; உறுதிப்படுத்தப்பட்ட நோயறிதல் அல்ல. படத் தெளிவு, ஒளி, சுற்றுச்சூழல் மற்றும் மாதிரி வரம்புகள் முடிவுகளைப் பாதிக்கலாம். RGB மற்றும் வெப்ப மாதிரிகள் வெவ்வேறு விஷயங்களை மதிப்பிடுகின்றன; காரண-விளைவு உறவை நிரூபிக்காது.",
        "thermal_pseudo": "வெப்ப தீவிரம் சோதனைக்குரியது; விதி அடிப்படையில் உருவாக்கப்பட்ட போலி-லேபிள்களைக் கொண்டு பயிற்றுவிக்கப்பட்டது. இது நோயை நிரூபிக்கவோ, நோய்க்கிருமியை அடையாளம் காணவோ, RGB முடிவை உறுதிப்படுத்தவோாது.",
        "low_confidence": "குறைந்தது ஒரு மாதிரியின் நம்பிக்கை மதிப்பு பயன்பாட்டின் {threshold:.0%} மதிப்பாய்வு குறியீட்டிற்குக் கீழே உள்ளது. இது உறுதிப்படுத்தப்பட்ட முடிவு வரம்பு அல்ல; நம்பிக்கை மதிப்பு சரியான முடிவுக்கான உத்தரவாதமல்ல.",
        "confidence_missing": "குறைந்தது ஒரு மாதிரி பயன்படுத்தக்கூடிய நம்பிக்கை மதிப்பை வழங்கவில்லை; எனவே நம்பிக்கை சார்ந்த உறுதியை மதிப்பிட முடியவில்லை.",
        "healthy_thermal_elevated": "RGB மாதிரி Healthy எனவும் வெப்ப மதிப்பீடு {severity} எனவும் உள்ளது. இவை நேரடி முரண்பாடுகள் அல்ல; வெப்ப தீவிரம் தனியான சோதனை மதிப்பீடு. தென்படும் அறிகுறிகளையும் வளர்ப்பு சூழலையும் பாருங்கள்; வெப்ப முடிவிலிருந்து நோயை ஊகிக்க வேண்டாம்.",
        "disease_thermal_low": "RGB மாதிரி {disease} எனவும் வெப்ப தீவிரம் Low எனவும் உள்ளது. Low மதிப்பீடு தென்படும் நோயை மறுப்பதில்லை; வெப்ப மாதிரி RGB முடிவை உறுதிப்படுத்துவதுமில்லை.",
        "fusion_incomplete": "ஒருங்கிணைப்பு தொகுதி முழுமையற்ற மதிப்பீட்டைத் தெரிவித்துள்ளது. இரண்டு மாதிரி முடிவுகளும் கிடைக்கும் வரை வழிகாட்டல் வரையறுக்கப்பட்டுள்ளது.",
        "inspect": "கணிக்கப்பட்ட இலையையும் அருகிலுள்ள இலைகளையும் ஒத்த அல்லது மாறும் அறிகுறிகளுக்காகப் பாருங்கள்.",
        "inspect_reason": "ஒரு படம் முழுச் செடியையும் பிரதிநிதித்துவப்படுத்தாது; அருகிலுள்ள இலைகளைப் பார்ப்பது கூடுதல் சூழலைத் தரும்.",
        "monitor": "செடியைத் தொடர்ந்து கவனித்து, மாற்றங்களைத் தேதியிட்ட புகைப்படங்களுடன் பதிவு செய்யுங்கள்.",
        "monitor_reason": "பதிவு செய்தால் அறிகுறிகள் நிலையாக உள்ளனவா அல்லது காலப்போக்கில் பரவுகின்றனவா எனத் தெரியும்.",
        "clean_tools": "செடிகளுக்கிடையில் கைகளையும் கருவிகளையும் சுத்தம் செய்யுங்கள்; பாதிக்கப்பட்ட செடியைத் தொட்டவுடன் ஆரோக்கியமான செடியைத் தொடுவதைத் தவிர்க்கவும்.",
        "clean_tools_reason": "அடிப்படை சுகாதாரம் செடிகளுக்கிடையில் தாவரப் பொருள் தேவையின்றி பரவுவதை குறைக்கும்.",
        "airflow": "சாத்தியமான இடங்களில் இலைகளைத் தேவையின்றி நனைப்பதைத் தவிர்த்து, செடியைச் சுற்றி காற்றோட்டம் இருக்கச் செய்யுங்கள்.",
        "airflow_reason": "இவை பொதுவான செடி பராமரிப்பு வழிமுறைகள்; கணிக்கப்பட்ட நிலையை உறுதிப்படுத்தவோ சிகிச்சையளிக்கவோாது.",
        "healthy_action": "வழக்கமான செடி பரிசோதனையைத் தொடருங்கள்; புதிய மாற்றங்களைக் கவனியுங்கள்.",
        "healthy_reason": "இந்த RGB படத்தில் பட்டியலிடப்பட்ட நோயை மாதிரி கண்டறியவில்லை; அதனால் செடிக்கு நோய் இல்லை என்று உறுதியாகாது.",
        "spot_action": "தென்படும் புள்ளிகளைப் புகைப்படம் எடுத்து, அடுத்த பரிசோதனையில் அருகிலுள்ள இலைகளையும் பாருங்கள்.",
        "spot_reason": "மாதிரி இலைப் புள்ளி வகையை வழங்கியது; தென்படும் வடிவத்தைப் பதிவு செய்வது நிபுணரின் மதிப்பீட்டிற்கு உதவும்.",
        "early_action": "இலை மாற்றங்கள் எங்கு உள்ளன எனப் பதிவு செய்து, மற்ற இலைகளிலும் தோன்றுகிறதா எனப் பாருங்கள்.",
        "early_reason": "மாதிரி Early blight எனக் கணித்துள்ளது; மாற்றங்களைப் பதிவு செய்வது முடிவு உறுதி எனக் கருதாமல் தொடர்ச்சிப் பார்வைக்கு உதவும்.",
        "late_action": "அறிகுறிகள் விரைவாகப் பரவினால் அல்லது பல இலைகளைப் பாதித்தால், விரைவில் நிபுணரிடம் உறுதிப்படுத்துங்கள்.",
        "late_reason": "மாதிரி Late blight எனக் கணித்துள்ளது; பட வகைப்பாடு மட்டும் நிலையை உறுதிப்படுத்தாது.",
        "mold_action": "செடியைச் சுற்றிய காற்றோட்டம் மற்றும் இலைகள் ஈரமாக நீடிக்கிறதா எனப் பாருங்கள்; தென்படும் மாற்றங்களையும் கவனியுங்கள்.",
        "mold_reason": "மாதிரி Leaf Mold எனக் கணித்துள்ளது; வளர்ப்பு சூழலைப் பார்ப்பது உதவும், ஆனால் லேபிளை உறுதிப்படுத்தாது.",
        "virus_action": "நோய் சார்ந்த நடவடிக்கை எடுப்பதற்கு முன் தகுதியான உள்ளூர் நிபுணரிடம் செடியைக் காட்டுங்கள்.",
        "virus_reason": "மாதிரி வைரஸ் தொடர்பான வகையை வழங்கியுள்ளது; படத்தின் அடிப்படையில் உறுதியாகக் கருதாமல் நிபுணர் உறுதிப்படுத்த வேண்டும்.",
        "septoria_action": "தென்படும் புள்ளிகளைப் புகைப்படம் எடுத்து, அருகிலுள்ள இலைகளில் மாற்றங்கள் உள்ளனவா எனக் கவனியுங்கள்.",
        "septoria_reason": "மாதிரி Septoria leaf spot எனக் கணித்துள்ளது; தேதியிட்ட பதிவு நிபுணர் அறிகுறிகளை மதிப்பிட உதவும்.",
        "mite_action": "இலைகளின் அடிப்புறத்தையும் அருகிலுள்ள இலைகளையும் கவனமாகப் பாருங்கள்.",
        "mite_reason": "மாதிரி சிலந்திப்பேன் வகையை வழங்கியுள்ளது; அடிப்புறத்தைப் பார்ப்பது ஒரு கண்காணிப்பு நடவடிக்கை மட்டுமே, உறுதிப்படுத்தல் அல்ல.",
        "target_action": "பாதிக்கப்பட்ட பகுதியைப் புகைப்படம் எடுத்து, அடுத்த சில பரிசோதனைகளில் அருகிலுள்ள இலைகளுடன் ஒப்பிடுங்கள்.",
        "target_reason": "மாதிரி Target Spot எனக் கணித்துள்ளது; மாற்றங்களைப் பதிவு செய்வது நிலையான வடிவத்தையும் படப் பிழையையும் வேறுபடுத்த உதவும்.",
        "curl_action": "சுருட்டல் அல்லது மஞ்சள் நிறம் தென்பட்டால், நோய் சார்ந்த நடவடிக்கைக்கு முன் உள்ளூர் வேளாண்மை நிபுணரிடம் காட்டுங்கள்.",
        "curl_reason": "மாதிரி Yellow Leaf Curl Virus வகையை வழங்கியுள்ளது; பட மாதிரி இதைத் தனியாக உறுதிப்படுத்த முடியாது.",
        "thermal_low": "கண்காணிப்பைத் தொடருங்கள்; தென்படும் அறிகுறிகள் அல்லது வளர்ப்பு சூழல் மாறினால் மீண்டும் பரிசோதியுங்கள்.",
        "thermal_low_reason": "வெப்ப மாதிரி Low என வழங்கியது; இது மதிப்பீடு மட்டுமே, மன அழுத்தமோ நோயோ இல்லை என்பதற்கான சான்றல்ல.",
        "thermal_medium": "செடியைப் பரிசோதித்து, மதிப்பீட்டைத் தென்படும் அறிகுறிகளுடனும் தற்போதைய வளர்ப்பு சூழலுடனும் ஒப்பிடுங்கள்.",
        "thermal_medium_reason": "Medium என்பது சோதனை போலி-லேபிள்களை அடிப்படையாகக் கொண்ட மாதிரி வகை; உறுதிப்படுத்தப்பட்ட உயிரியல் தீவிர அளவல்ல.",
        "thermal_high": "செடியையும் வளர்ப்பு சூழலையும் விரைவில் பரிசோதித்து, வேளாண்மை நிபுணரிடம் உறுதிப்படுத்துங்கள்.",
        "thermal_high_reason": "High என்பது சோதனை வெப்ப மதிப்பீடு; இலை வெப்பம் அதிகரிக்க பல காரணங்கள் இருக்கலாம்.",
    },
    "hi": {
        "title": "किसान के लिए सुझाव",
        "disease_label": "RGB मॉडल परिणाम", "severity_label": "थर्मल गंभीरता अनुमान",
        "severity_low": "कम", "severity_medium": "मध्यम", "severity_high": "उच्च",
        "next_steps": "सुझाए गए अगले कदम", "reason_label": "यह क्यों उपयोगी हो सकता है",
        "uncertainty_title": "अनिश्चितता और सीमाएँ", "expert_title": "विशेषज्ञ से कब सलाह लें",
        "expert": "रोग-विशिष्ट उपचार चुनने से पहले स्थानीय कृषि विस्तार अधिकारी या योग्य पौधा-स्वास्थ्य विशेषज्ञ से पुष्टि लें, खासकर यदि लक्षण फैलें या बिगड़ें।",
        "expert_healthy": "यदि नए या फैलते लक्षण दिखें, तो स्थानीय कृषि विस्तार अधिकारी या योग्य पौधा-स्वास्थ्य विशेषज्ञ से पुष्टि लें।",
        "expert_high": "थर्मल गंभीरता अनुमान उच्च होने के कारण, पौधे और बढ़ने की स्थितियों की शीघ्र समीक्षा के लिए कृषि विस्तार अधिकारी या योग्य पौधा-स्वास्थ्य विशेषज्ञ से संपर्क करें।",
        "unavailable": "एक या अधिक मॉडल परिणाम उपलब्ध नहीं हैं या विफल हुए, इसलिए विश्वसनीय सुझाव नहीं दिए जा सकते। साफ़ जोड़ीदार चित्र फिर अपलोड करें; अनुपलब्ध परिणाम को अनुमान न मानें।",
        "unknown_class": "RGB परिणाम समर्थित श्रेणियों में नहीं है, इसलिए रोग-विशिष्ट मार्गदर्शन रोक दिया गया है।",
        "unknown_severity": "थर्मल परिणाम Low, Medium या High नहीं है, इसलिए गंभीरता संबंधी मार्गदर्शन रोक दिया गया है।",
        "general_uncertainty": "ये चित्रों से मिले मॉडल अनुमान हैं, पुष्टि किया हुआ निदान नहीं। चित्र की गुणवत्ता, रोशनी, वातावरण और मॉडल सीमाएँ परिणाम बदल सकती हैं। RGB और थर्मल मॉडल अलग चीज़ों का आकलन करते हैं और कारण-संबंध साबित नहीं करते।",
        "thermal_pseudo": "थर्मल गंभीरता प्रयोगात्मक है और नियमों से बने छद्म-लेबल पर प्रशिक्षित है। यह रोग साबित नहीं करती, रोगजनक नहीं पहचानती और RGB परिणाम की स्वतंत्र पुष्टि नहीं करती।",
        "low_confidence": "कम से कम एक मॉडल का confidence ऐप के दस्तावेज़ित {threshold:.0%} समीक्षा संकेत से कम है। यह मान्य निर्णय सीमा नहीं है; confidence सही होने की गारंटी नहीं देता।",
        "confidence_missing": "कम से कम एक मॉडल ने उपयोग योग्य confidence नहीं दिया, इसलिए confidence के आधार पर निश्चितता नहीं आँकी जा सकती।",
        "healthy_thermal_elevated": "RGB मॉडल ने Healthy दिया जबकि थर्मल अनुमान {severity} है। ये सीधे विरोधी परिणाम नहीं हैं; थर्मल गंभीरता अलग प्रयोगात्मक अनुमान है। दिखाई देने वाले लक्षण और बढ़ने की स्थितियाँ देखें; थर्मल परिणाम से रोग न मानें।",
        "disease_thermal_low": "RGB मॉडल ने {disease} दिया जबकि थर्मल गंभीरता Low है। Low थर्मल अनुमान दिखाई देने वाले रोग को नकारता नहीं और थर्मल मॉडल RGB परिणाम की पुष्टि नहीं करता।",
        "fusion_incomplete": "Fusion मॉड्यूल ने अधूरा आकलन दिया है। दोनों मॉडल परिणाम मिलने तक सुझाव सीमित हैं।",
        "inspect": "अनुमानित पत्ती और पास की पत्तियों में मिलते-जुलते या बदलते लक्षण देखें।",
        "inspect_reason": "एक चित्र पूरे पौधे का प्रतिनिधित्व नहीं कर सकता; पास की पत्तियाँ देखने से संदर्भ मिलता है।",
        "monitor": "पौधे की नियमित निगरानी करें और बदलावों को तारीख वाली तस्वीरों में दर्ज करें।",
        "monitor_reason": "रिकॉर्ड से पता चलता है कि लक्षण स्थिर हैं या समय के साथ फैल रहे हैं।",
        "clean_tools": "पौधों के बीच हाथ और औज़ार साफ़ करें; प्रभावित पौधे के बाद तुरंत स्वस्थ पौधे को न छुएँ।",
        "clean_tools_reason": "सामान्य स्वच्छता पौध सामग्री के अनावश्यक फैलाव को कम करती है।",
        "airflow": "जहाँ संभव हो, पत्तियों को अनावश्यक रूप से गीला करने से बचें और पौधे के आसपास हवा का प्रवाह रखें।",
        "airflow_reason": "ये सामान्य देखभाल के कदम हैं; ये अनुमानित स्थिति की पुष्टि या उपचार नहीं करते।",
        "healthy_action": "पौधे की नियमित जाँच जारी रखें और नए बदलावों पर ध्यान दें।",
        "healthy_reason": "इस RGB चित्र में मॉडल ने सूचीबद्ध रोग नहीं पाया, पर इससे यह गारंटी नहीं मिलती कि पौधा रोग-मुक्त है।",
        "spot_action": "दिखने वाले धब्बों की तस्वीर लें और अगली जाँच में पास की पत्तियाँ देखें।",
        "spot_reason": "मॉडल ने पत्ती-धब्बे की श्रेणी दी है; दिखने वाले पैटर्न का रिकॉर्ड विशेषज्ञ के आकलन में मदद कर सकता है।",
        "early_action": "पत्तियों में बदलाव कहाँ दिख रहे हैं, लिखें और देखें कि क्या वे अन्य पत्तियों पर भी आते हैं।",
        "early_reason": "मॉडल ने Early blight दिया; बदलाव दर्ज करने से अनुमान को निश्चित माने बिना आगे समीक्षा में मदद मिलती है।",
        "late_action": "यदि लक्षण तेज़ी से फैलें या कई पत्तियों पर हों, तो शीघ्र विशेषज्ञ से पुष्टि लें।",
        "late_reason": "मॉडल ने Late blight दिया, लेकिन चित्र वर्गीकरण अकेले स्थिति की पुष्टि नहीं करता।",
        "mold_action": "पौधे के आसपास हवा और पत्तियों के देर तक गीले रहने की स्थिति देखें; बदलावों पर नज़र रखें।",
        "mold_reason": "मॉडल ने Leaf Mold दिया; बढ़ने की स्थिति देखना संदर्भ देता है, पर लेबल की पुष्टि नहीं करता।",
        "virus_action": "रोग-विशिष्ट कदम लेने से पहले योग्य स्थानीय विशेषज्ञ से पौधे की जाँच कराएँ।",
        "virus_reason": "मॉडल ने वायरस-संबंधित श्रेणी दी है; इसे चित्र के आधार पर निश्चित न मानें, विशेषज्ञ से पुष्टि लें।",
        "septoria_action": "दिखने वाले निशानों की तस्वीर लें और पास की पत्तियों में बदलाव देखें।",
        "septoria_reason": "मॉडल ने Septoria leaf spot दिया; तारीख वाला रिकॉर्ड विशेषज्ञ को लक्षण देखने में मदद कर सकता है।",
        "mite_action": "पत्तियों के नीचे और पास की पत्तियों को ध्यान से देखें।",
        "mite_reason": "मॉडल ने मकड़ी-माइट श्रेणी दी; पत्ती के नीचे देखना निरीक्षण का कदम है, पुष्टि नहीं।",
        "target_action": "प्रभावित हिस्से की तस्वीर लें और अगली कुछ जाँचों में पास की पत्तियों से तुलना करें।",
        "target_reason": "मॉडल ने Target Spot दिया; बदलाव दर्ज करने से लगातार पैटर्न और चित्र-त्रुटि में अंतर समझने में मदद मिलती है।",
        "curl_action": "यदि पत्तियाँ मुड़ती या पीली दिखें, तो रोग-विशिष्ट कदम से पहले स्थानीय कृषि विशेषज्ञ को दिखाएँ।",
        "curl_reason": "मॉडल ने Yellow Leaf Curl Virus श्रेणी दी है; चित्र मॉडल इसकी स्वतंत्र पुष्टि नहीं कर सकता।",
        "thermal_low": "निगरानी जारी रखें और लक्षण या बढ़ने की स्थिति बदलने पर फिर जाँचें।",
        "thermal_low_reason": "थर्मल मॉडल ने Low दिया; यह अनुमान है, तनाव या रोग न होने का प्रमाण नहीं।",
        "thermal_medium": "पौधे की जाँच करें और अनुमान की तुलना दिखने वाले लक्षणों तथा मौजूदा बढ़ने की स्थितियों से करें।",
        "thermal_medium_reason": "Medium प्रयोगात्मक छद्म-लेबल पर आधारित मॉडल श्रेणी है, सत्यापित जैविक गंभीरता नहीं।",
        "thermal_high": "पौधे और बढ़ने की स्थितियों की शीघ्र जाँच करें और कृषि विशेषज्ञ से पुष्टि लें।",
        "thermal_high_reason": "High प्रयोगात्मक थर्मल अनुमान है; पत्ती का तापमान बढ़ने के कई संभावित कारण हो सकते हैं।",
    },
}


def _confidence(value: Any) -> float | None:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return None
    return confidence if math.isfinite(confidence) and 0 <= confidence <= 1 else None


def _get_translations(language: str, catalog: dict[str, dict[str, str]] | None = None) -> dict[str, str]:
    """Use English for any untranslated key while retaining available translations."""
    catalog = catalog or TRANSLATIONS
    english = catalog.get("en", TRANSLATIONS["en"])
    selected = catalog.get(language, {})
    return {**english, **selected}


def generate_recommendations(results: Any, language: str = "en") -> dict[str, Any]:
    """Build localized recommendations from a Fusion ``late_fusion`` result."""
    language = language if language in TRANSLATIONS else "en"
    text = _get_translations(language)
    empty = {
        "title": text["title"],
        "disease_label": text["disease_label"],
        "severity_label": text["severity_label"],
        "next_steps_title": text["next_steps"],
        "reason_label": text["reason_label"],
        "uncertainty_title": text["uncertainty_title"],
        "expert_title": text["expert_title"],
        "status": "unavailable",
        "disease": None,
        "severity": None,
        "severity_display": None,
        "recommendations": [],
        "uncertainty_warnings": [],
        "expert_help": text["expert"],
        "fusion_assessment": None,
    }
    if not isinstance(results, dict):
        empty["uncertainty_warnings"] = [text["unavailable"]]
        return empty

    rgb = results.get("rgb")
    thermal = results.get("thermal")
    fusion = results.get("fusion")
    fusion = fusion if isinstance(fusion, dict) else {}
    fusion_assessment = fusion.get("assessment")
    fusion_assessment = fusion_assessment if isinstance(fusion_assessment, str) else None
    empty["fusion_assessment"] = fusion_assessment

    disease = rgb.get("disease") if isinstance(rgb, dict) and not rgb.get("error") else None
    severity_raw = thermal.get("severity") if isinstance(thermal, dict) and not thermal.get("error") else None
    severity = severity_raw.upper() if isinstance(severity_raw, str) else None
    empty["disease"] = disease
    empty["severity"] = severity_raw

    if not isinstance(disease, str) or not disease.strip() or not isinstance(severity, str):
        empty["uncertainty_warnings"] = [text["unavailable"]]
        return empty
    if disease not in DISEASE_RULES:
        empty["uncertainty_warnings"] = [text["unknown_class"]]
        return empty
    if severity not in SUPPORTED_SEVERITIES:
        empty["uncertainty_warnings"] = [text["unknown_severity"]]
        return empty
    empty["severity_display"] = text[f"severity_{severity.lower()}"]

    rgb_confidence = _confidence(rgb.get("confidence"))
    thermal_confidence = _confidence(thermal.get("confidence"))
    if rgb_confidence is None or thermal_confidence is None:
        empty["uncertainty_warnings"] = [
            text["unavailable"],
            text["confidence_missing"],
        ]
        return empty
    recommendations: list[dict[str, str]] = []
    warnings = [text["general_uncertainty"], text["thermal_pseudo"]]

    def add(action_key: str, reason_key: str):
        recommendations.append({"action": text[action_key], "reason": text[reason_key]})

    disease_key = DISEASE_RULES[disease]
    add("healthy_action" if disease_key == "healthy" else "inspect", "healthy_reason" if disease_key == "healthy" else "inspect_reason")
    if disease_key == "healthy":
        add("monitor", "monitor_reason")
    elif disease_key in {"bacterial_spot", "mosaic_virus", "yellow_leaf_curl_virus"}:
        action_reason = {
            "bacterial_spot": ("clean_tools", "clean_tools_reason"),
            "mosaic_virus": ("virus_action", "virus_reason"),
            "yellow_leaf_curl_virus": ("curl_action", "curl_reason"),
        }[disease_key]
        add(*action_reason)
    else:
        action_reason = {
            "early_blight": ("early_action", "early_reason"),
            "late_blight": ("late_action", "late_reason"),
            "leaf_mold": ("mold_action", "mold_reason"),
            "septoria_leaf_spot": ("septoria_action", "septoria_reason"),
            "spider_mites": ("mite_action", "mite_reason"),
            "target_spot": ("target_action", "target_reason"),
        }[disease_key]
        add(*action_reason)
    if disease_key not in {"healthy", "spider_mites", "mosaic_virus", "yellow_leaf_curl_virus"}:
        add("airflow", "airflow_reason")

    thermal_rule = {
        "LOW": ("thermal_low", "thermal_low_reason"),
        "MEDIUM": ("thermal_medium", "thermal_medium_reason"),
        "HIGH": ("thermal_high", "thermal_high_reason"),
    }[severity]
    add(*thermal_rule)

    if any(
        confidence is not None and confidence < LOW_CONFIDENCE_THRESHOLD
        for confidence in (rgb_confidence, thermal_confidence)
    ):
        warnings.append(text["low_confidence"].format(threshold=LOW_CONFIDENCE_THRESHOLD))
    if disease_key == "healthy" and severity in {"MEDIUM", "HIGH"}:
        warnings.append(text["healthy_thermal_elevated"].format(severity=text[f"severity_{severity.lower()}"]))
    elif disease_key != "healthy" and severity == "LOW":
        warnings.append(text["disease_thermal_low"].format(disease=disease.replace("_", " ")))
    if fusion_assessment and "incomplete" in fusion_assessment.lower():
        warnings.append(text["fusion_incomplete"])

    healthy = disease_key == "healthy"
    empty.update({
        "status": "ready",
        "recommendations": recommendations,
        "uncertainty_warnings": warnings,
        "expert_help": (
            text["expert_high"]
            if severity == "HIGH"
            else text["expert_healthy"] if healthy else text["expert"]
        ),
    })
    return empty
