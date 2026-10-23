"""Lycora Lens web application: local farmer accounts and dashboard foundation."""

import hmac
import io
import math
import os
import re
import secrets
import sqlite3
import sys
import tempfile
import time
from base64 import b64encode
from functools import wraps
from pathlib import Path
from urllib.parse import urlsplit

from flask import Flask, abort, current_app, flash, g, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Recommendations.recommendation_engine import generate_recommendations
from Website.ai_assistant import AssistantUnavailable, ask_gemini

APP_ROOT = Path(__file__).resolve().parent
LANGUAGES = {"en", "ta", "hi"}
SUPPORTED_IMAGE_EXTENSIONS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}
MAX_IMAGE_SIZE = 8 * 1024 * 1024
ANALYSIS_RESULT_TTL = 30 * 60
TEXT = {
    "en": {
        "brand_tagline": "Clearer insights for healthier tomato plants",
        "login_title": "Welcome back",
        "login_intro": "Sign in to continue to your farmer dashboard.",
        "register_title": "Create your farmer account",
        "register_intro": "Join Lycora Lens to access your plant-health workspace.",
        "name": "Your name", "identity": "Email or username", "password": "Password",
        "confirm_password": "Confirm password", "login": "Sign in", "register": "Create account",
        "new_here": "New to Lycora Lens?", "already_account": "Already have an account?",
        "create_account": "Create an account", "sign_in_link": "Sign in",
        "language": "Language", "choose_language": "Choose language", "english": "English",
        "tamil": "தமிழ்", "hindi": "हिन्दी", "logout": "Sign out",
        "dashboard": "Dashboard", "welcome": "Welcome, {name}",
        "dashboard_intro": "Your plant-health workspace is ready.",
        "analysis_title": "Tomato leaf analysis", "coming_soon": "Coming in a future phase",
        "analysis_placeholder": "Upload matching RGB and thermal images from the same plant observation for separate model estimates.",
        "upload_rgb": "RGB leaf image", "upload_thermal": "Thermal image",
        "upload_instructions": "Choose a JPG, JPEG, or PNG image for each input. Each image must be 8 MB or smaller.",
        "choose_rgb": "Choose RGB image", "choose_thermal": "Choose thermal image",
        "preview": "Image preview", "analyze": "Analyze both images",
        "clear_analysis": "Clear analysis and upload another pair",
        "analysis_results": "Analysis results", "rgb_result": "RGB disease classification",
        "thermal_result": "Experimental thermal severity estimate",
        "predicted_disease": "Predicted condition", "predicted_severity": "Estimated severity",
        "confidence": "Model confidence", "probabilities": "Class probabilities",
        "combined_assessment": "Combined assessment", "recommendation": "Cautious next step",
        "limitations": "Limitations and uncertainty",
        "experimental_warning": "Thermal categories use provisional pseudo-labels and are experimental, not verified biological ground truth.",
        "independent_predictions": "These are independent model outputs. They do not establish that a disease caused a thermal result.",
        "cautious_recommendation": "If the observations are concerning, inspect the leaf and review environmental conditions; consider advice from a plant-health expert.",
        "missing_rgb": "Please choose an RGB image.", "missing_thermal": "Please choose a thermal image.",
        "unsupported_image": "Use a JPG, JPEG, or PNG file for each image.",
        "invalid_image": "One of the selected files is not a valid, decodable image or its extension does not match its content.",
        "image_too_large": "Each image must be 8 MB or smaller. Please choose smaller files.",
        "analysis_failed": "Analysis could not be completed. Please try again later.",
        "rgb_failed": "RGB prediction could not be completed. Check that the RGB model is available.",
        "thermal_failed": "Thermal prediction could not be completed. Check that the thermal model is available.",
        "fusion_incomplete": "Only part of the analysis completed. Review the modality-specific status.",
        "result_expired": "This analysis is no longer available. Please upload the image pair again.",
        "profile_label": "Signed in as", "required_fields": "Please complete all fields.",
        "invalid_identity": "Enter a valid email address or username (3–254 characters).",
        "invalid_name": "Name must be between 2 and 80 characters.",
        "weak_password": "Use a password with at least 8 characters.",
        "password_mismatch": "The passwords do not match.",
        "duplicate": "An account with that email or username already exists. Try signing in.",
        "invalid_login": "Those sign-in details were not recognized. Check them and try again.",
        "csrf_error": "This form has expired or could not be verified. Refresh the page and try again.",
        "database_error": "We could not access account storage right now. Please try again later.",
        "registered": "Your account is ready. You can now sign in.",
        "logged_out": "You have signed out.", "login_required": "Please sign in to view that page.",
        "local_notice": "Local development account only. Before public deployment, configure HTTPS, secure cookies, backups, and production hosting.",
    },
    "ta": {
        "brand_tagline": "ஆரோக்கியமான தக்காளிச் செடிகளுக்கான தெளிவான தகவல்கள்",
        "login_title": "மீண்டும் வரவேற்கிறோம்", "login_intro": "உங்கள் விவசாயி பலகைக்குச் செல்ல உள்நுழையுங்கள்.",
        "register_title": "விவசாயி கணக்கை உருவாக்குங்கள்", "register_intro": "தாவர நலப் பணியிடத்தைப் பயன்படுத்த Lycora Lens-இல் சேருங்கள்.",
        "name": "உங்கள் பெயர்", "identity": "மின்னஞ்சல் அல்லது பயனர் பெயர்", "password": "கடவுச்சொல்",
        "confirm_password": "கடவுச்சொல்லை உறுதிப்படுத்தவும்", "login": "உள்நுழையுங்கள்", "register": "கணக்கை உருவாக்குங்கள்",
        "new_here": "Lycora Lens-க்கு புதியவரா?", "already_account": "ஏற்கனவே கணக்கு உள்ளதா?",
        "create_account": "கணக்கை உருவாக்குங்கள்", "sign_in_link": "உள்நுழையுங்கள்",
        "language": "மொழி", "choose_language": "மொழியைத் தேர்ந்தெடுக்கவும்", "english": "English",
        "tamil": "தமிழ்", "hindi": "हिन्दी", "logout": "வெளியேறுங்கள்", "dashboard": "முகப்புப் பலகை",
        "welcome": "வரவேற்கிறோம், {name}", "dashboard_intro": "உங்கள் தாவர நலப் பணியிடம் தயார்.",
        "analysis_title": "தக்காளி இலை பகுப்பாய்வு", "coming_soon": "எதிர்கால கட்டத்தில் கிடைக்கும்",
        "analysis_placeholder": "ஒரே செடி பார்வையிலிருந்து பொருந்தும் RGB மற்றும் வெப்பப் படங்களைப் பதிவேற்றி, தனித்தனி மாதிரி மதிப்பீடுகளைப் பெறுங்கள்.",
        "upload_rgb": "RGB இலைப் படம்", "upload_thermal": "வெப்பப் படம்",
        "upload_instructions": "ஒவ்வொரு உள்ளீட்டிற்கும் JPG, JPEG அல்லது PNG படத்தைத் தேர்ந்தெடுக்கவும். ஒவ்வொரு படமும் 8 MB அல்லது அதற்குக் குறைவாக இருக்க வேண்டும்.",
        "choose_rgb": "RGB படத்தைத் தேர்ந்தெடுக்கவும்", "choose_thermal": "வெப்பப் படத்தைத் தேர்ந்தெடுக்கவும்",
        "preview": "பட முன்னோட்டம்", "analyze": "இரண்டு படங்களையும் பகுப்பாய்வு செய்யவும்",
        "clear_analysis": "பகுப்பாய்வை அழித்து மற்றொரு பட இணைப்பைப் பதிவேற்றவும்",
        "analysis_results": "பகுப்பாய்வு முடிவுகள்", "rgb_result": "RGB நோய் வகைப்பாடு",
        "thermal_result": "சோதனை வெப்ப தீவிர மதிப்பீடு",
        "predicted_disease": "கணிக்கப்பட்ட நிலை", "predicted_severity": "மதிப்பிடப்பட்ட தீவிரம்",
        "confidence": "மாதிரி நம்பிக்கை", "probabilities": "வகுப்பு நிகழ்தகவுகள்",
        "combined_assessment": "ஒருங்கிணைந்த மதிப்பீடு", "recommendation": "எச்சரிக்கையான அடுத்த படி",
        "limitations": "வரம்புகள் மற்றும் நிச்சயமின்மை",
        "experimental_warning": "வெப்ப வகைகள் தற்காலிக போலி-லேபிள்களைப் பயன்படுத்துகின்றன; இவை சோதனைக்கானவை, உறுதிப்படுத்தப்பட்ட உயிரியல் உண்மை அல்ல.",
        "independent_predictions": "இவை தனித்தனி மாதிரி முடிவுகள். ஒரு நோய் வெப்ப முடிவை ஏற்படுத்தியது என்பதை இவை நிரூபிக்காது.",
        "cautious_recommendation": "கவலைக்குரிய அறிகுறிகள் இருந்தால், இலையைப் பரிசோதித்து சுற்றுச்சூழல் நிலைகளை மதிப்பாய்வு செய்யுங்கள்; தாவர நல நிபுணரின் ஆலோசனையைப் பெறுங்கள்.",
        "missing_rgb": "தயவுசெய்து RGB படத்தைத் தேர்ந்தெடுக்கவும்.", "missing_thermal": "தயவுசெய்து வெப்பப் படத்தைத் தேர்ந்தெடுக்கவும்.",
        "unsupported_image": "ஒவ்வொரு படத்திற்கும் JPG, JPEG அல்லது PNG கோப்பைப் பயன்படுத்தவும்.",
        "invalid_image": "தேர்ந்தெடுத்த கோப்புகளில் ஒன்று சரியான படமல்ல, படிக்க முடியவில்லை அல்லது அதன் நீட்டிப்பு உள்ளடக்கத்துடன் பொருந்தவில்லை.",
        "image_too_large": "ஒவ்வொரு படமும் 8 MB அல்லது அதற்குக் குறைவாக இருக்க வேண்டும். சிறிய கோப்புகளைத் தேர்ந்தெடுக்கவும்.",
        "analysis_failed": "பகுப்பாய்வை முடிக்க முடியவில்லை. பின்னர் மீண்டும் முயற்சிக்கவும்.",
        "rgb_failed": "RGB கணிப்பை முடிக்க முடியவில்லை. RGB மாதிரி கிடைக்கிறதா எனச் சரிபார்க்கவும்.",
        "thermal_failed": "வெப்பக் கணிப்பை முடிக்க முடியவில்லை. வெப்ப மாதிரி கிடைக்கிறதா எனச் சரிபார்க்கவும்.",
        "fusion_incomplete": "பகுப்பாய்வின் ஒரு பகுதி மட்டுமே முடிந்தது. ஒவ்வொரு முறைக்கான நிலையையும் பார்க்கவும்.",
        "result_expired": "இந்தப் பகுப்பாய்வு இனி கிடைக்காது. பட இணைப்பை மீண்டும் பதிவேற்றவும்.",
        "profile_label": "உள்நுழைந்துள்ளவர்", "required_fields": "அனைத்து புலங்களையும் நிரப்புங்கள்.",
        "invalid_identity": "சரியான மின்னஞ்சல் அல்லது பயனர் பெயரை உள்ளிடுங்கள் (3–254 எழுத்துகள்).",
        "invalid_name": "பெயர் 2 முதல் 80 எழுத்துகளுக்குள் இருக்க வேண்டும்.", "weak_password": "குறைந்தது 8 எழுத்துகள் கொண்ட கடவுச்சொல்லைப் பயன்படுத்துங்கள்.",
        "password_mismatch": "கடவுச்சொற்கள் பொருந்தவில்லை.", "duplicate": "இந்த மின்னஞ்சல் அல்லது பயனர் பெயரில் கணக்கு உள்ளது. உள்நுழைய முயற்சிக்கவும்.",
        "invalid_login": "உள்நுழைவு விவரங்கள் சரிபார்க்கப்படவில்லை. மீண்டும் முயற்சிக்கவும்.",
        "csrf_error": "இந்தப் படிவத்தைச் சரிபார்க்க முடியவில்லை. பக்கத்தைப் புதுப்பித்து மீண்டும் முயற்சிக்கவும்.",
        "database_error": "கணக்கு சேமிப்பகத்தை அணுக முடியவில்லை. பின்னர் மீண்டும் முயற்சிக்கவும்.",
        "registered": "உங்கள் கணக்கு தயார். இப்போது உள்நுழையலாம்.", "logged_out": "நீங்கள் வெளியேறிவிட்டீர்கள்.",
        "login_required": "இந்தப் பக்கத்தைப் பார்க்க உள்நுழையுங்கள்.",
        "local_notice": "இது உள்ளூர் மேம்பாட்டுக்கான கணக்கு. பொதுவாக வெளியிடுவதற்கு முன் HTTPS, பாதுகாப்பான குக்கீகள், காப்புப்பிரதி மற்றும் உற்பத்தி வழங்கலை அமைக்கவும்.",
    },
    "hi": {
        "brand_tagline": "स्वस्थ टमाटर पौधों के लिए स्पष्ट जानकारी",
        "login_title": "वापसी पर स्वागत है", "login_intro": "अपने किसान डैशबोर्ड पर जाने के लिए साइन इन करें।",
        "register_title": "किसान खाता बनाएँ", "register_intro": "पौधा-स्वास्थ्य कार्यक्षेत्र के लिए Lycora Lens से जुड़ें।",
        "name": "आपका नाम", "identity": "ईमेल या उपयोगकर्ता नाम", "password": "पासवर्ड",
        "confirm_password": "पासवर्ड की पुष्टि करें", "login": "साइन इन करें", "register": "खाता बनाएँ",
        "new_here": "Lycora Lens पर नए हैं?", "already_account": "पहले से खाता है?",
        "create_account": "खाता बनाएँ", "sign_in_link": "साइन इन करें",
        "language": "भाषा", "choose_language": "भाषा चुनें", "english": "English",
        "tamil": "தமிழ்", "hindi": "हिन्दी", "logout": "साइन आउट करें", "dashboard": "डैशबोर्ड",
        "welcome": "स्वागत है, {name}", "dashboard_intro": "आपका पौधा-स्वास्थ्य कार्यक्षेत्र तैयार है।",
        "analysis_title": "टमाटर पत्ती विश्लेषण", "coming_soon": "आने वाले चरण में उपलब्ध होगा",
        "analysis_placeholder": "एक ही पौधे के निरीक्षण से मेल खाते RGB और थर्मल चित्र अपलोड करें; दोनों मॉडल अलग-अलग अनुमान देंगे।",
        "upload_rgb": "RGB पत्ती की छवि", "upload_thermal": "थर्मल छवि",
        "upload_instructions": "हर इनपुट के लिए JPG, JPEG या PNG छवि चुनें। प्रत्येक छवि 8 MB या उससे छोटी होनी चाहिए।",
        "choose_rgb": "RGB छवि चुनें", "choose_thermal": "थर्मल छवि चुनें",
        "preview": "छवि पूर्वावलोकन", "analyze": "दोनों छवियों का विश्लेषण करें",
        "clear_analysis": "विश्लेषण हटाएँ और दूसरी जोड़ी अपलोड करें",
        "analysis_results": "विश्लेषण परिणाम", "rgb_result": "RGB रोग वर्गीकरण",
        "thermal_result": "प्रायोगिक थर्मल गंभीरता अनुमान",
        "predicted_disease": "अनुमानित स्थिति", "predicted_severity": "अनुमानित गंभीरता",
        "confidence": "मॉडल विश्वास", "probabilities": "वर्ग संभावनाएँ",
        "combined_assessment": "संयुक्त आकलन", "recommendation": "सावधान अगला कदम",
        "limitations": "सीमाएँ और अनिश्चितता",
        "experimental_warning": "थर्मल श्रेणियाँ अस्थायी pseudo-label पर आधारित प्रायोगिक अनुमान हैं, सत्यापित जैविक वास्तविकता नहीं।",
        "independent_predictions": "ये स्वतंत्र मॉडल परिणाम हैं। ये यह सिद्ध नहीं करते कि किसी रोग ने थर्मल परिणाम उत्पन्न किया।",
        "cautious_recommendation": "यदि परिणाम चिंताजनक हों, तो पत्ती का निरीक्षण करें और पर्यावरणीय स्थितियों की समीक्षा करें; पौधा-स्वास्थ्य विशेषज्ञ की सलाह लें।",
        "missing_rgb": "कृपया RGB छवि चुनें।", "missing_thermal": "कृपया थर्मल छवि चुनें।",
        "unsupported_image": "प्रत्येक छवि के लिए JPG, JPEG या PNG फ़ाइल का उपयोग करें।",
        "invalid_image": "चुनी गई फ़ाइलों में से एक मान्य, पढ़ने योग्य छवि नहीं है या उसका एक्सटेंशन सामग्री से मेल नहीं खाता।",
        "image_too_large": "प्रत्येक छवि 8 MB या उससे छोटी होनी चाहिए। छोटी फ़ाइलें चुनें।",
        "analysis_failed": "विश्लेषण पूरा नहीं हो सका। कृपया बाद में फिर प्रयास करें।",
        "rgb_failed": "RGB अनुमान पूरा नहीं हो सका। जाँचें कि RGB मॉडल उपलब्ध है।",
        "thermal_failed": "थर्मल अनुमान पूरा नहीं हो सका। जाँचें कि थर्मल मॉडल उपलब्ध है।",
        "fusion_incomplete": "विश्लेषण का केवल एक भाग पूरा हुआ। प्रत्येक माध्यम की स्थिति देखें।",
        "result_expired": "यह विश्लेषण अब उपलब्ध नहीं है। कृपया छवियों की जोड़ी फिर अपलोड करें।",
        "profile_label": "साइन इन किया है", "required_fields": "कृपया सभी फ़ील्ड भरें।",
        "invalid_identity": "मान्य ईमेल या उपयोगकर्ता नाम दर्ज करें (3–254 अक्षर)।",
        "invalid_name": "नाम 2 से 80 अक्षरों के बीच होना चाहिए।", "weak_password": "कम से कम 8 अक्षरों का पासवर्ड रखें।",
        "password_mismatch": "पासवर्ड मेल नहीं खाते।", "duplicate": "इस ईमेल या उपयोगकर्ता नाम से खाता पहले से है। साइन इन करें।",
        "invalid_login": "साइन-इन जानकारी सही नहीं है। जाँचकर फिर प्रयास करें।",
        "csrf_error": "इस फ़ॉर्म की पुष्टि नहीं हो सकी। पृष्ठ रीफ़्रेश करके फिर प्रयास करें।",
        "database_error": "खाता संग्रहण अभी उपलब्ध नहीं है। कृपया बाद में प्रयास करें।",
        "registered": "आपका खाता तैयार है। अब साइन इन कर सकते हैं।", "logged_out": "आप साइन आउट हो गए हैं।",
        "login_required": "यह पृष्ठ देखने के लिए साइन इन करें।",
        "local_notice": "यह स्थानीय विकास के लिए है। सार्वजनिक उपयोग से पहले HTTPS, सुरक्षित कुकी, बैकअप और उत्पादन होस्टिंग सेट करें।",
    },
}

PAGE_TEXT = {
    "en": {
        "assistant": "Plant assistant", "history": "Analysis history", "analytics": "Analytics", "about": "About",
        "assistant_intro": "Ask a tomato plant-care question. Answers are general guidance, not a confirmed diagnosis.",
        "assistant_persistence": "Conversation is kept in this running app session for follow-up questions. It clears when you sign out or choose Clear, and does not survive a server restart.",
        "assistant_examples": "Try asking", "assistant_example_1": "What does early blight look like?", "assistant_example_2": "What should I observe next?", "assistant_example_3": "Explain my latest analysis",
        "assistant_question": "Your question", "assistant_send": "Send question", "assistant_clear": "Clear conversation", "assistant_retry": "Try again",
        "assistant_welcome": "Hello! Ask me about tomato plant health.", "assistant_loading": "Preparing an answer…", "assistant_error": "The assistant is temporarily unavailable. Please try again.",
        "assistant_missing_key": "Gemini is not configured. Set GEMINI_API_KEY in the PowerShell session that starts Flask, then restart the app.",
        "assistant_credentials": "Google rejected the Gemini API key. Check the key in the PowerShell session that starts Flask, then restart the app.",
        "assistant_model_error": "The configured Gemini model is unavailable to this API key. Check GEMINI_MODEL or use the default model.",
        "assistant_quota_error": "Gemini has reached a request limit or quota. Wait and try again, or review your API usage and billing.",
        "assistant_permission_error": "This API key does not have permission to use Gemini. Check the Google AI Studio project and API restrictions.",
        "assistant_timeout_error": "Gemini took too long to respond. Please try again.",
        "assistant_setup_error": "The Gemini assistant setup is incomplete. Check the SDK installation and server environment settings.",
        "assistant_rate": "Please wait a moment before sending another question.",
        "assistant_invalid": "Enter a question of 1 to 1,200 characters.", "assistant_analysis": "Ask about a saved analysis", "assistant_no_analysis": "No saved analysis is available yet.",
        "history_intro": "Your saved prediction summaries. Uploaded images are not kept in history.", "history_empty": "No completed analyses are saved yet. Analyze a paired image to begin.",
        "history_save_failed": "This result is available now, but its history record could not be saved.",
        "history_date": "Date", "history_rgb": "RGB prediction", "history_thermal": "Thermal estimate", "history_details": "View details", "history_delete": "Delete record", "history_delete_confirm": "Delete this history record?",
        "previous": "Previous", "next": "Next", "page": "Page", "of": "of", "history_missing": "That analysis record is not available.",
        "analytics_intro": "Counts from your saved model predictions. These are not confirmed disease cases.", "analytics_empty": "Complete an analysis to see your personal analytics.",
        "total_analyses": "Completed analyses", "disease_distribution": "RGB prediction counts", "severity_distribution": "Thermal severity counts", "over_time": "Analyses over time", "count_label": "Prediction count", "chart_summary": "Accessible text summary",
        "about_intro": "A student project that helps tomato growers review paired leaf observations.", "about_objective_title": "Project objective", "about_objective": "Lycora Lens reports model estimates and cautious next steps to support observation. It does not replace a plant-health professional.",
        "about_pipeline_title": "How paired analysis works", "about_pipeline": "A farmer uploads an RGB leaf image and a corresponding thermal image. The RGB classifier estimates one of its trained classes. The thermal classifier estimates Low, Medium, or High severity. Fusion presents these independent outputs together; it does not calculate a validated combined diagnosis.",
        "about_models_title": "Models and recommendations", "about_rgb": "RGB model: DINOv3 ViT-B/16 image backbone with 10 tomato leaf classes. Its saved validation accuracy is about 98.60% on the project's validation split; this is not a guarantee of field performance.",
        "about_thermal": "Thermal model: DINOv3 ViT-S/16 backbone with three severity classes. Labels are rule-generated pseudo-labels, not verified biological ground truth. Validation accuracy is 56.17% on that provisional validation set, not real-world accuracy.",
        "about_advice": "Recommendations are transparent rules based on returned model outputs. The optional AI assistant explains general plant-care information and selected analysis metadata; it does not receive uploaded images.",
        "about_technology_title": "Technologies", "about_technology": "Python, Flask, SQLite, PyTorch, DINOv3, Pillow, and the optional Google Gemini API assistant.",
        "about_limits_title": "Limitations and confirmation", "about_limits": "Lighting, image quality, growing conditions, and model limits can affect predictions. Thermal severity is experimental and cannot identify a pathogen. Ask a local agricultural extension officer or qualified plant pathologist to confirm concerns before treatment decisions.",
    },
    "ta": {
        "assistant": "தாவர உதவியாளர்", "history": "பகுப்பாய்வு வரலாறு", "analytics": "புள்ளிவிவரங்கள்", "about": "பற்றி",
        "assistant_intro": "தக்காளி பராமரிப்பு கேள்விகளைக் கேளுங்கள். பதில்கள் பொதுவான வழிகாட்டுதல்; உறுதி செய்யப்பட்ட நோயறிதல் அல்ல.",
        "assistant_persistence": "தொடர்க் கேள்விகளுக்காக உரையாடல் இந்தச் செயலி இயங்கும் வரை வைக்கப்படும். வெளியேறும்போதோ அழிக்கும்போதோ நீக்கப்படும்; சேவையகம் மறுதொடக்கம் செய்தால் இருக்காது.",
        "assistant_examples": "இவற்றைக் கேட்கலாம்", "assistant_example_1": "ஆரம்ப கருகல் எப்படி தெரியும்?", "assistant_example_2": "அடுத்து என்ன கவனிக்க வேண்டும்?", "assistant_example_3": "எனது சமீபத்திய பகுப்பாய்வை விளக்குங்கள்",
        "assistant_question": "உங்கள் கேள்வி", "assistant_send": "கேள்வியை அனுப்பு", "assistant_clear": "உரையாடலை அழி", "assistant_retry": "மீண்டும் முயற்சி", "assistant_welcome": "வணக்கம்! தக்காளி தாவர ஆரோக்கியம் பற்றி கேளுங்கள்.",
        "assistant_loading": "பதில் தயாராகிறது…", "assistant_error": "உதவியாளர் தற்காலிகமாக கிடைக்கவில்லை. மீண்டும் முயற்சிக்கவும்.", "assistant_missing_key": "Gemini அமைக்கப்படவில்லை. Flask-ஐத் தொடங்கும் அதே PowerShell சாளரத்தில் GEMINI_API_KEY அமைத்து செயலியை மறுதொடக்கம் செய்யவும்.", "assistant_credentials": "Google Gemini API விசையை ஏற்கவில்லை. Flask-ஐத் தொடங்கும் PowerShell சாளரத்தில் விசையைச் சரிபார்த்து செயலியை மறுதொடக்கம் செய்யவும்.", "assistant_model_error": "இந்த API விசைக்கு அமைக்கப்பட்ட Gemini மாதிரி கிடைக்கவில்லை. GEMINI_MODEL-ஐச் சரிபார்க்கவும் அல்லது இயல்புநிலை மாதிரியைப் பயன்படுத்தவும்.", "assistant_quota_error": "Gemini கோரிக்கை வரம்பு அல்லது ஒதுக்கீட்டை எட்டியுள்ளது. காத்திருந்து மீண்டும் முயற்சிக்கவும் அல்லது API பயன்பாட்டைச் சரிபார்க்கவும்.", "assistant_permission_error": "இந்த API விசைக்கு Gemini-ஐப் பயன்படுத்த அனுமதி இல்லை. Google AI Studio திட்டம் மற்றும் API கட்டுப்பாடுகளைச் சரிபார்க்கவும்.", "assistant_timeout_error": "Gemini பதிலளிக்க அதிக நேரம் எடுத்தது. மீண்டும் முயற்சிக்கவும்.", "assistant_setup_error": "Gemini உதவியாளர் அமைப்பு முழுமையில்லை. SDK நிறுவல் மற்றும் சேவையக அமைப்புகளைச் சரிபார்க்கவும்.", "assistant_rate": "மற்றொரு கேள்வி அனுப்புவதற்கு முன் சிறிது காத்திருக்கவும்.", "assistant_invalid": "1 முதல் 1,200 எழுத்துகளுக்குள் கேள்வி உள்ளிடுங்கள்.", "assistant_analysis": "சேமித்த பகுப்பாய்வைப் பற்றி கேளுங்கள்", "assistant_no_analysis": "சேமித்த பகுப்பாய்வு இன்னும் இல்லை.",
        "history_intro": "சேமித்த கணிப்பு சுருக்கங்கள். பதிவேற்றிய படங்கள் வரலாற்றில் வைக்கப்படுவதில்லை.", "history_empty": "முடிக்கப்பட்ட பகுப்பாய்வு இன்னும் சேமிக்கப்படவில்லை. தொடங்க இணைந்த படங்களைப் பகுப்பாய்வு செய்யுங்கள்.", "history_save_failed": "இந்த முடிவு இப்போது கிடைக்கிறது; ஆனால் வரலாற்றுப் பதிவைச் சேமிக்க முடியவில்லை.", "history_date": "தேதி", "history_rgb": "RGB கணிப்பு", "history_thermal": "வெப்ப மதிப்பீடு", "history_details": "விவரங்களைக் காண்க", "history_delete": "பதிவை நீக்கு", "history_delete_confirm": "இந்த வரலாற்றுப் பதிவை நீக்கவா?", "previous": "முந்தையது", "next": "அடுத்து", "page": "பக்கம்", "of": "/", "history_missing": "அந்த பகுப்பாய்வு பதிவு கிடைக்கவில்லை.",
        "analytics_intro": "சேமித்த மாதிரி கணிப்புகளின் எண்ணிக்கை. இவை உறுதி செய்யப்பட்ட நோய் வழக்குகள் அல்ல.", "analytics_empty": "தனிப்பட்ட புள்ளிவிவரங்களைக் காண ஒரு பகுப்பாய்வை முடிக்கவும்.", "total_analyses": "முடிக்கப்பட்ட பகுப்பாய்வுகள்", "disease_distribution": "RGB கணிப்பு எண்ணிக்கை", "severity_distribution": "வெப்ப தீவிரம் எண்ணிக்கை", "over_time": "காலப்போக்கிலான பகுப்பாய்வுகள்", "count_label": "கணிப்பு எண்ணிக்கை", "chart_summary": "அணுகக்கூடிய உரைச் சுருக்கம்",
        "about_intro": "இணைந்த இலைக் கண்காணிப்புகளை விவசாயிகள் மதிப்பிட உதவும் மாணவர் திட்டம்.", "about_objective_title": "திட்ட நோக்கம்", "about_objective": "Lycora Lens மாதிரி மதிப்பீடுகளையும் கவனமான அடுத்த படிகளையும் வழங்குகிறது. இது தாவர நல நிபுணருக்குப் பதிலாகாது.",
        "about_pipeline_title": "இணைந்த பகுப்பாய்வு", "about_pipeline": "விவசாயி RGB இலைப் படத்தையும் அதற்குரிய வெப்பப் படத்தையும் பதிவேற்றுகிறார். RGB வகைப்படுத்தி பயிற்சி செய்யப்பட்ட வகைகளில் ஒன்றை மதிப்பிடுகிறது. வெப்ப மாதிரி Low, Medium அல்லது High என மதிப்பிடுகிறது. Fusion இவற்றை தனித்தனியாகக் காட்டும்; சரிபார்க்கப்பட்ட ஒருங்கிணைந்த நோயறிதலை உருவாக்காது.",
        "about_models_title": "மாதிரிகளும் பரிந்துரைகளும்", "about_rgb": "RGB மாதிரி: 10 தக்காளி இலை வகைகளுடன் DINOv3 ViT-B/16. திட்டத்தின் சரிபார்ப்பு பிரிவில் சுமார் 98.60% துல்லியம்; இது களச் செயல்திறன் உத்தரவாதம் அல்ல.", "about_thermal": "வெப்ப மாதிரி: மூன்று தீவிர வகைகளுடன் DINOv3 ViT-S/16. வகைகள் விதிமுறை உருவாக்கிய pseudo-label; உயிரியல் உண்மை உறுதிப்படுத்தப்படவில்லை. அந்த தற்காலிக சரிபார்ப்பு தொகுப்பில் துல்லியம் 56.17%; இது நிஜ உலகத் துல்லியம் அல்ல.", "about_advice": "பரிந்துரைகள் கிடைத்த மாதிரி வெளியீடுகளை அடிப்படையாகக் கொண்ட வெளிப்படையான விதிகள். விருப்ப AI உதவியாளர் பொதுவான தாவரப் பராமரிப்பு தகவலையும் தேர்ந்தெடுத்த பகுப்பாய்வு விவரங்களையும் விளக்கும்; பதிவேற்றப் படங்களைப் பெறாது.",
        "about_technology_title": "தொழில்நுட்பங்கள்", "about_technology": "Python, Flask, SQLite, PyTorch, DINOv3, Pillow மற்றும் விருப்ப Google Gemini API உதவியாளர்.", "about_limits_title": "வரம்புகள் மற்றும் உறுதிப்படுத்தல்", "about_limits": "ஒளி, படத் தரம், வளர்ச்சி சூழல், மாதிரி வரம்புகள் கணிப்புகளைப் பாதிக்கலாம். வெப்ப தீவிரம் பரிசோதனை நிலையில் உள்ளது; நோய்க்கிருமியை அடையாளம் காணாது. சிகிச்சை முடிவுக்கு முன் உள்ளூர் வேளாண் அலுவலர் அல்லது தகுதியான தாவர நோயியல் நிபுணரிடம் உறுதிப்படுத்தவும்.",
    },
    "hi": {
        "assistant": "पौधा सहायक", "history": "विश्लेषण इतिहास", "analytics": "विश्लेषण", "about": "परिचय",
        "assistant_intro": "टमाटर की देखभाल के बारे में पूछें। उत्तर सामान्य मार्गदर्शन हैं, पुष्ट निदान नहीं।", "assistant_persistence": "आगे के प्रश्नों के लिए बातचीत इसी चल रहे ऐप सत्र में रहती है। साइन आउट या साफ़ करने पर हटती है और सर्वर पुनः शुरू होने पर बनी नहीं रहती।", "assistant_examples": "उदाहरण प्रश्न", "assistant_example_1": "अर्ली ब्लाइट कैसा दिखता है?", "assistant_example_2": "मुझे आगे क्या देखना चाहिए?", "assistant_example_3": "मेरा नवीनतम विश्लेषण समझाएँ", "assistant_question": "आपका प्रश्न", "assistant_send": "प्रश्न भेजें", "assistant_clear": "बातचीत साफ़ करें", "assistant_retry": "फिर कोशिश करें", "assistant_welcome": "नमस्ते! टमाटर के पौधे के स्वास्थ्य के बारे में पूछें।", "assistant_loading": "उत्तर तैयार हो रहा है…", "assistant_error": "सहायक अभी उपलब्ध नहीं है। कृपया फिर कोशिश करें।", "assistant_missing_key": "Gemini कॉन्फ़िगर नहीं है। Flask शुरू करने वाले उसी PowerShell सत्र में GEMINI_API_KEY सेट करें, फिर ऐप पुनः शुरू करें।", "assistant_credentials": "Google ने Gemini API कुंजी स्वीकार नहीं की। Flask शुरू करने वाले PowerShell सत्र में कुंजी जाँचें और ऐप पुनः शुरू करें।", "assistant_model_error": "इस API कुंजी के लिए चुना गया Gemini मॉडल उपलब्ध नहीं है। GEMINI_MODEL जाँचें या डिफ़ॉल्ट मॉडल रखें।", "assistant_quota_error": "Gemini की अनुरोध सीमा या कोटा पूरा हो गया है। थोड़ी देर बाद प्रयास करें या API उपयोग जाँचें।", "assistant_permission_error": "इस API कुंजी को Gemini उपयोग करने की अनुमति नहीं है। Google AI Studio प्रोजेक्ट और API प्रतिबंध जाँचें।", "assistant_timeout_error": "Gemini से उत्तर आने में बहुत समय लगा। कृपया फिर प्रयास करें।", "assistant_setup_error": "Gemini सहायक का सेटअप अधूरा है। SDK इंस्टॉलेशन और सर्वर सेटिंग जाँचें।", "assistant_rate": "दूसरा प्रश्न भेजने से पहले थोड़ी देर प्रतीक्षा करें।", "assistant_invalid": "1 से 1,200 अक्षरों का प्रश्न लिखें।", "assistant_analysis": "सहेजे विश्लेषण के बारे में पूछें", "assistant_no_analysis": "अभी कोई सहेजा विश्लेषण उपलब्ध नहीं है।",
        "history_intro": "आपके सहेजे गए अनुमान। अपलोड की गई तस्वीरें इतिहास में नहीं रखी जातीं।", "history_empty": "अभी कोई पूरा विश्लेषण सहेजा नहीं गया। शुरुआत के लिए जोड़ी वाली तस्वीरों का विश्लेषण करें।", "history_save_failed": "यह परिणाम अभी उपलब्ध है, लेकिन इतिहास रिकॉर्ड सहेजा नहीं जा सका।", "history_date": "तारीख", "history_rgb": "RGB अनुमान", "history_thermal": "थर्मल अनुमान", "history_details": "विवरण देखें", "history_delete": "रिकॉर्ड हटाएँ", "history_delete_confirm": "क्या यह इतिहास रिकॉर्ड हटाएँ?", "previous": "पिछला", "next": "अगला", "page": "पृष्ठ", "of": "/", "history_missing": "यह विश्लेषण रिकॉर्ड उपलब्ध नहीं है।",
        "analytics_intro": "आपके सहेजे मॉडल अनुमानों की गिनती। ये पुष्ट रोग मामले नहीं हैं।", "analytics_empty": "अपने आंकड़े देखने के लिए विश्लेषण पूरा करें।", "total_analyses": "पूरे विश्लेषण", "disease_distribution": "RGB अनुमान की गिनती", "severity_distribution": "थर्मल गंभीरता की गिनती", "over_time": "समय के अनुसार विश्लेषण", "count_label": "अनुमान की संख्या", "chart_summary": "सुलभ पाठ सारांश",
        "about_intro": "टमाटर उत्पादकों को जोड़ी वाली पत्ती निरीक्षण समझने में मदद करने वाला छात्र प्रोजेक्ट।", "about_objective_title": "परियोजना का उद्देश्य", "about_objective": "Lycora Lens मॉडल अनुमान और सावधान अगले कदम देता है। यह पौधा-स्वास्थ्य विशेषज्ञ का विकल्प नहीं है।", "about_pipeline_title": "जोड़ी वाला विश्लेषण", "about_pipeline": "किसान RGB पत्ती तस्वीर और उससे मेल खाती थर्मल तस्वीर अपलोड करता है। RGB वर्गीकारक प्रशिक्षित वर्गों में से एक का अनुमान लगाता है। थर्मल मॉडल Low, Medium या High गंभीरता का अनुमान देता है। Fusion स्वतंत्र परिणाम दिखाता है; यह प्रमाणित संयुक्त निदान नहीं बनाता।", "about_models_title": "मॉडल और सुझाव", "about_rgb": "RGB मॉडल: 10 टमाटर पत्ती वर्गों वाला DINOv3 ViT-B/16। परियोजना के validation split पर लगभग 98.60% accuracy; यह खेतों में प्रदर्शन की गारंटी नहीं है।", "about_thermal": "थर्मल मॉडल: तीन गंभीरता वर्गों वाला DINOv3 ViT-S/16। लेबल नियम-निर्मित pseudo-label हैं, सत्यापित जैविक वास्तविकता नहीं। उस अस्थायी validation set पर accuracy 56.17% है; यह वास्तविक दुनिया की accuracy नहीं है।", "about_advice": "सुझाव उपलब्ध मॉडल परिणामों पर आधारित स्पष्ट नियम हैं। वैकल्पिक AI सहायक सामान्य पौधा देखभाल और चुने हुए विश्लेषण विवरण समझाता है; उसे अपलोड तस्वीरें नहीं भेजी जातीं।", "about_technology_title": "तकनीक", "about_technology": "Python, Flask, SQLite, PyTorch, DINOv3, Pillow और वैकल्पिक Google Gemini API सहायक।", "about_limits_title": "सीमाएँ और पुष्टि", "about_limits": "रोशनी, तस्वीर की गुणवत्ता, बढ़ने की स्थितियाँ और मॉडल सीमाएँ अनुमानों को प्रभावित कर सकती हैं। थर्मल गंभीरता प्रायोगिक है और रोगजनक की पहचान नहीं करती। उपचार निर्णय से पहले स्थानीय कृषि विस्तार अधिकारी या योग्य पौधा रोग विशेषज्ञ से पुष्टि लें।",
    },
}


def get_db():
    if "db" not in g:
        database_path = Path(current_app_config_db())
        if str(database_path) != ":memory:":
            database_path.parent.mkdir(parents=True, exist_ok=True)
        g.db = sqlite3.connect(str(database_path), timeout=5)
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON")
    return g.db


def current_app_config_db():
    return g._database_path


def close_db(_error=None):
    database = g.pop("db", None)
    if database is not None:
        database.close()


def init_db():
    database = get_db()
    database.execute(
        """CREATE TABLE IF NOT EXISTS farmers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL CHECK(length(name) BETWEEN 2 AND 80),
            identity TEXT NOT NULL COLLATE NOCASE UNIQUE,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )"""
    )
    database.execute(
        """CREATE TABLE IF NOT EXISTS analysis_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            farmer_id INTEGER NOT NULL REFERENCES farmers(id) ON DELETE CASCADE,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            rgb_disease TEXT,
            rgb_confidence REAL,
            thermal_severity TEXT,
            thermal_confidence REAL,
            fusion_assessment TEXT,
            limitations TEXT,
            model_version TEXT NOT NULL DEFAULT 'phase4-v1'
        )"""
    )
    database.execute(
        "CREATE INDEX IF NOT EXISTS idx_analysis_history_farmer_created ON analysis_history(farmer_id, created_at DESC, id DESC)"
    )
    database.execute(
        "CREATE INDEX IF NOT EXISTS idx_analysis_history_farmer_disease ON analysis_history(farmer_id, rgb_disease)"
    )
    database.commit()


def initialize_database_file(app):
    """Create the schema once at startup without replacing an existing database."""
    database_path = Path(app.config["DATABASE"])
    if str(database_path) != ":memory:":
        database_path.parent.mkdir(parents=True, exist_ok=True)

    legacy_database = APP_ROOT / "lycora_lens.sqlite3"
    using_default_database = (
        not os.environ.get("LYCORA_DATABASE")
        and database_path.resolve() == (APP_ROOT / "instance" / "lycora_lens.sqlite3").resolve()
    )
    if (
        using_default_database
        and database_path.resolve() != legacy_database.resolve()
        and not database_path.exists()
        and legacy_database.is_file()
    ):
        # One-time SQLite backup keeps existing local accounts when moving the
        # database into instance/. The original file remains untouched.
        source = sqlite3.connect(str(legacy_database))
        destination = sqlite3.connect(str(database_path))
        try:
            source.backup(destination)
        finally:
            destination.close()
            source.close()
        app.logger.info("Migrated existing Lycora Lens account database into instance storage.")

    with app.app_context():
        g._database_path = str(database_path)
        init_db()


def csrf_token():
    token = session.get("csrf_token")
    if token is None:
        token = secrets.token_urlsafe(32)
        session["csrf_token"] = token
    return token


def verify_csrf():
    body = request.get_json(silent=True) or {}
    submitted = request.form.get("csrf_token", "") or request.headers.get("X-CSRF-Token", "") or body.get("csrf_token", "")
    expected = session.get("csrf_token", "")
    if not submitted or not expected or not hmac.compare_digest(submitted, expected):
        abort(400, description="csrf")


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "farmer_id" not in session:
            flash(TEXT[get_language()]["login_required"], "info")
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


def get_language():
    selected = session.get("language", "en")
    return selected if selected in LANGUAGES else "en"


def create_app(test_config=None):
    app = Flask(__name__, template_folder=str(APP_ROOT / "templates"), static_folder=str(APP_ROOT / "static"))
    instance_dir = APP_ROOT / "instance"
    default_db = instance_dir / "lycora_lens.sqlite3"
    app.config.update(
        SECRET_KEY=os.environ.get("LYCORA_SECRET_KEY"),
        DATABASE=os.environ.get("LYCORA_DATABASE", str(default_db)),
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.environ.get("LYCORA_HTTPS", "0") == "1",
        MAX_CONTENT_LENGTH=2 * MAX_IMAGE_SIZE + 1024 * 1024,
        UPLOAD_TEMP_DIR=str(APP_ROOT / ".temporary_uploads"),
        MAX_IMAGE_SIZE=MAX_IMAGE_SIZE,
    )
    if test_config:
        app.config.update(test_config)

    app.extensions["analysis_results"] = {}
    app.extensions["assistant_conversations"] = {}
    app.extensions["assistant_requests"] = {}
    app.jinja_env.globals["csrf_token"] = csrf_token
    app.jinja_env.globals["text"] = lambda key, **values: TEXT[get_language()][key].format(**values)
    app.jinja_env.globals["current_language"] = get_language
    app.teardown_appcontext(close_db)

    @app.before_request
    def bind_database_path():
        g._database_path = app.config["DATABASE"]

    try:
        initialize_database_file(app)
        app.extensions["database_available"] = True
    except (sqlite3.Error, OSError):
        app.logger.exception("Lycora Lens could not initialize account storage.")
        app.extensions["database_available"] = False

    @app.before_request
    def check_database_availability():
        g.database_unavailable = not app.extensions.get("database_available", False)
        if g.database_unavailable:
            try:
                initialize_database_file(app)
                app.extensions["database_available"] = True
                g.database_unavailable = False
            except (sqlite3.Error, OSError):
                app.logger.exception("Lycora Lens account storage remains unavailable.")
                flash(TEXT[get_language()]["database_error"], "error")

    @app.errorhandler(400)
    def bad_request(error):
        if getattr(error, "description", "") == "csrf":
            return render_template("auth_error.html", message=TEXT[get_language()]["csrf_error"]), 400
        return render_template("auth_error.html", message=TEXT[get_language()]["required_fields"]), 400

    @app.errorhandler(413)
    def request_too_large(_error):
        return render_template(
            "auth_error.html", message=TEXT[get_language()]["image_too_large"]
        ), 413

    @app.context_processor
    def common_template_values():
        farmer = None
        if session.get("farmer_id") and not getattr(g, "database_unavailable", False):
            try:
                farmer = get_db().execute("SELECT id, name, identity FROM farmers WHERE id = ?", (session["farmer_id"],)).fetchone()
            except sqlite3.Error:
                g.database_unavailable = True
        return {
            "farmer": farmer,
            "messages": TEXT[get_language()],
            "page_text": PAGE_TEXT[get_language()],
        }

    @app.get("/")
    def index():
        if session.get("farmer_id"):
            return redirect(url_for("dashboard"))
        return redirect(url_for("login"))

    @app.route("/language", methods=["POST"])
    def set_language():
        verify_csrf()
        language = request.form.get("language", "")
        if language not in LANGUAGES:
            flash(TEXT[get_language()]["required_fields"], "error")
            return redirect(safe_local_redirect(request.form.get("next", "")))
        session["language"] = language
        return redirect(safe_local_redirect(request.form.get("next", "")))

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if request.method == "POST":
            verify_csrf()
            name = request.form.get("name", "").strip()
            identity = request.form.get("identity", "").strip()
            password = request.form.get("password", "")
            confirmation = request.form.get("confirm_password", "")
            messages = TEXT[get_language()]
            if not all((name, identity, password, confirmation)):
                flash(messages["required_fields"], "error")
            elif len(name) < 2 or len(name) > 80:
                flash(messages["invalid_name"], "error")
            elif not valid_identity(identity):
                flash(messages["invalid_identity"], "error")
            elif len(password) < 8:
                flash(messages["weak_password"], "error")
            elif password != confirmation:
                flash(messages["password_mismatch"], "error")
            else:
                try:
                    database = get_db()
                    database.execute(
                        "INSERT INTO farmers (name, identity, password_hash) VALUES (?, ?, ?)",
                        (name, identity, generate_password_hash(password, method="scrypt")),
                    )
                    database.commit()
                    flash(messages["registered"], "success")
                    return redirect(url_for("login"))
                except sqlite3.IntegrityError:
                    flash(messages["duplicate"], "error")
                except (sqlite3.Error, OSError):
                    current_app.logger.exception("Lycora Lens could not store a farmer account.")
                    database_unavailable()
        return render_template("register.html")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            verify_csrf()
            identity = request.form.get("identity", "").strip()
            password = request.form.get("password", "")
            messages = TEXT[get_language()]
            if not identity or not password:
                flash(messages["required_fields"], "error")
            else:
                try:
                    farmer = get_db().execute("SELECT id, password_hash FROM farmers WHERE identity = ?", (identity,)).fetchone()
                    if farmer and check_password_hash(farmer["password_hash"], password):
                        session.clear()
                        session["farmer_id"] = farmer["id"]
                        session["csrf_token"] = secrets.token_urlsafe(32)
                        return redirect(url_for("dashboard"))
                    flash(messages["invalid_login"], "error")
                except (sqlite3.Error, OSError):
                    current_app.logger.exception("Lycora Lens could not check farmer login credentials.")
                    database_unavailable()
        return render_template("login.html")

    @app.get("/dashboard")
    @login_required
    def dashboard():
        if getattr(g, "database_unavailable", False):
            return render_template("auth_error.html", message=TEXT[get_language()]["database_error"]), 503
        return render_template("dashboard.html")

    @app.get("/about")
    def about():
        return render_template("about.html")

    @app.get("/assistant")
    @login_required
    def assistant():
        records = get_db().execute(
            "SELECT id, created_at, rgb_disease, thermal_severity FROM analysis_history WHERE farmer_id = ? ORDER BY created_at DESC, id DESC LIMIT 10",
            (session["farmer_id"],),
        ).fetchall()
        return render_template(
            "assistant.html",
            conversation=app.extensions["assistant_conversations"].get(session["farmer_id"], []),
            analyses=records,
        )

    @app.post("/assistant/chat")
    @login_required
    def assistant_chat():
        verify_csrf()
        payload = request.get_json(silent=True) or {}
        question = payload.get("question")
        if not isinstance(question, str) or not question.strip() or len(question.strip()) > 1200:
            return {"ok": False, "error": PAGE_TEXT[get_language()]["assistant_invalid"]}, 400
        farmer_id = session["farmer_id"]
        now = time.monotonic()
        requests_by_user = app.extensions["assistant_requests"]
        recent = [stamp for stamp in requests_by_user.get(farmer_id, []) if now - stamp < 60]
        if len(recent) >= 8:
            requests_by_user[farmer_id] = recent
            return {"ok": False, "error": PAGE_TEXT[get_language()]["assistant_rate"]}, 429
        recent.append(now)
        requests_by_user[farmer_id] = recent

        analysis = None
        analysis_id = payload.get("analysis_id")
        if analysis_id not in (None, ""):
            try:
                record = get_db().execute(
                    "SELECT rgb_disease, rgb_confidence, thermal_severity, thermal_confidence, fusion_assessment, limitations FROM analysis_history WHERE id = ? AND farmer_id = ?",
                    (int(analysis_id), farmer_id),
                ).fetchone()
            except (TypeError, ValueError):
                record = None
            if record is None:
                return {"ok": False, "error": PAGE_TEXT[get_language()]["history_missing"]}, 404
            analysis = dict(record)

        conversations = app.extensions["assistant_conversations"]
        history = conversations.get(farmer_id, [])
        try:
            answer = ask_gemini(question.strip(), history, get_language(), analysis)
        except AssistantUnavailable as error:
            current_app.logger.warning(
                "Gemini assistant failure category=%s stage=%s http_status=%s api_status=%s",
                error.category,
                error.stage,
                error.http_status,
                error.api_status,
            )
            message_keys = {
                "missing_key": "assistant_missing_key",
                "invalid_credentials": "assistant_credentials",
                "model_unavailable": "assistant_model_error",
                "quota": "assistant_quota_error",
                "rate_limit": "assistant_quota_error",
                "permission": "assistant_permission_error",
                "timeout": "assistant_timeout_error",
                "configuration": "assistant_setup_error",
                "dependency": "assistant_setup_error",
            }
            message_key = message_keys.get(error.category, "assistant_error")
            return {"ok": False, "error": PAGE_TEXT[get_language()][message_key]}, 503
        except Exception as error:
            current_app.logger.error(
                "Unexpected Gemini assistant failure category=%s stage=flask_route",
                type(error).__name__,
            )
            return {"ok": False, "error": PAGE_TEXT[get_language()]["assistant_error"]}, 503

        history = (history + [
            {"role": "user", "content": question.strip()[:1200]},
            {"role": "assistant", "content": answer[:6000]},
        ])[-8:]
        conversations[farmer_id] = history
        return {"ok": True, "answer": answer}

    @app.post("/assistant/clear")
    @login_required
    def assistant_clear():
        verify_csrf()
        app.extensions["assistant_conversations"].pop(session["farmer_id"], None)
        return redirect(url_for("assistant"))

    @app.get("/history")
    @login_required
    def history():
        page = max(1, request.args.get("page", 1, type=int))
        page_size = 10
        database = get_db()
        total = database.execute(
            "SELECT COUNT(*) FROM analysis_history WHERE farmer_id = ?", (session["farmer_id"],)
        ).fetchone()[0]
        pages = max(1, (total + page_size - 1) // page_size)
        page = min(page, pages)
        rows = database.execute(
            "SELECT id, created_at, rgb_disease, rgb_confidence, thermal_severity, thermal_confidence, fusion_assessment, limitations FROM analysis_history WHERE farmer_id = ? ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
            (session["farmer_id"], page_size, (page - 1) * page_size),
        ).fetchall()
        return render_template("history.html", records=rows, page=page, pages=pages, total=total)

    @app.get("/history/<int:analysis_id>")
    @login_required
    def history_detail(analysis_id):
        record = get_db().execute(
            "SELECT * FROM analysis_history WHERE id = ? AND farmer_id = ?",
            (analysis_id, session["farmer_id"]),
        ).fetchone()
        if record is None:
            flash(PAGE_TEXT[get_language()]["history_missing"], "error")
            return redirect(url_for("history"))
        return render_template("history_detail.html", record=record)

    @app.post("/history/<int:analysis_id>/delete")
    @login_required
    def history_delete(analysis_id):
        verify_csrf()
        get_db().execute(
            "DELETE FROM analysis_history WHERE id = ? AND farmer_id = ?",
            (analysis_id, session["farmer_id"]),
        )
        get_db().commit()
        return redirect(url_for("history"))

    @app.get("/analytics")
    @login_required
    def analytics():
        database = get_db()
        farmer_id = session["farmer_id"]
        total = database.execute(
            "SELECT COUNT(*) FROM analysis_history WHERE farmer_id = ?", (farmer_id,)
        ).fetchone()[0]
        diseases = database.execute(
            "SELECT rgb_disease AS label, COUNT(*) AS count FROM analysis_history WHERE farmer_id = ? AND rgb_disease IS NOT NULL GROUP BY rgb_disease ORDER BY count DESC, label",
            (farmer_id,),
        ).fetchall()
        severities = database.execute(
            "SELECT thermal_severity AS label, COUNT(*) AS count FROM analysis_history WHERE farmer_id = ? AND thermal_severity IS NOT NULL GROUP BY thermal_severity ORDER BY CASE thermal_severity WHEN 'LOW' THEN 1 WHEN 'MEDIUM' THEN 2 WHEN 'HIGH' THEN 3 ELSE 4 END",
            (farmer_id,),
        ).fetchall()
        over_time = database.execute(
            "SELECT substr(created_at, 1, 10) AS label, COUNT(*) AS count FROM analysis_history WHERE farmer_id = ? GROUP BY substr(created_at, 1, 10) ORDER BY label DESC LIMIT 30",
            (farmer_id,),
        ).fetchall()
        severity_counts = {row["label"]: row["count"] for row in severities}
        severity_data = [
            {"label": label, "count": severity_counts.get(label, 0)}
            for label in ("LOW", "MEDIUM", "HIGH")
        ]
        max_disease = max((row["count"] for row in diseases), default=0)
        max_severity = max((row["count"] for row in severity_data), default=0)
        max_day = max((row["count"] for row in over_time), default=0)
        return render_template(
            "analytics.html", total=total, diseases=diseases, severities=severity_data,
            over_time=list(reversed(over_time)), max_disease=max_disease,
            max_severity=max_severity, max_day=max_day,
        )

    @app.post("/analyze")
    @login_required
    def analyze():
        if getattr(g, "database_unavailable", False):
            return render_template(
                "auth_error.html", message=TEXT[get_language()]["database_error"]
            ), 503
        verify_csrf()
        messages = TEXT[get_language()]
        rgb_upload = request.files.get("rgb_image")
        thermal_upload = request.files.get("thermal_image")

        if rgb_upload is None or not rgb_upload.filename:
            flash(messages["missing_rgb"], "error")
            return redirect(url_for("dashboard"))
        if thermal_upload is None or not thermal_upload.filename:
            flash(messages["missing_thermal"], "error")
            return redirect(url_for("dashboard"))

        try:
            from PIL import Image, UnidentifiedImageError
        except ImportError:
            current_app.logger.exception("Pillow is not installed for uploaded-image validation")
            flash(messages["analysis_failed"], "error")
            return redirect(url_for("dashboard"))

        uploads = []
        for upload in (rgb_upload, thermal_upload):
            extension = Path(upload.filename).suffix.lower()
            if extension not in SUPPORTED_IMAGE_EXTENSIONS:
                flash(messages["unsupported_image"], "error")
                return redirect(url_for("dashboard"))

            content = upload.stream.read(app.config["MAX_IMAGE_SIZE"] + 1)
            if len(content) > app.config["MAX_IMAGE_SIZE"]:
                flash(messages["image_too_large"], "error")
                return redirect(url_for("dashboard"))
            try:
                with Image.open(io.BytesIO(content)) as image:
                    if image.width * image.height > 40_000_000:
                        raise ValueError("Image dimensions exceed the supported limit.")
                    image_format = image.format
                    image.verify()
                with Image.open(io.BytesIO(content)) as image:
                    image.load()
            except (
                UnidentifiedImageError,
                Image.DecompressionBombError,
                OSError,
                ValueError,
            ):
                flash(messages["invalid_image"], "error")
                return redirect(url_for("dashboard"))

            if image_format != SUPPORTED_IMAGE_EXTENSIONS[extension]:
                flash(messages["invalid_image"], "error")
                return redirect(url_for("dashboard"))
            uploads.append((content, extension))

        temp_root = Path(app.config["UPLOAD_TEMP_DIR"])
        temp_root.mkdir(parents=True, exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(
                prefix="analysis-", dir=str(temp_root)
            ) as temporary_directory:
                temporary_path = Path(temporary_directory)
                rgb_path = temporary_path / f"{secrets.token_hex(16)}{uploads[0][1]}"
                thermal_path = temporary_path / f"{secrets.token_hex(16)}{uploads[1][1]}"
                rgb_path.write_bytes(uploads[0][0])
                thermal_path.write_bytes(uploads[1][0])

                try:
                    from Fusion.fusion import late_fusion

                    results = late_fusion(rgb_path, thermal_path)
                    results = validate_fusion_results(results, current_app.logger)
                except Exception:
                    current_app.logger.exception(
                        "Lycora Lens model inference failed before returning a usable result."
                    )
                    flash(messages["analysis_failed"], "error")
                    return redirect(url_for("dashboard"))

                rgb_preview = image_data_uri(uploads[0][0])
                thermal_preview = image_data_uri(uploads[1][0])
        except OSError:
            current_app.logger.exception("Lycora Lens could not prepare temporary uploads")
            flash(messages["analysis_failed"], "error")
            return redirect(url_for("dashboard"))

        result_id = secrets.token_urlsafe(24)
        history_id = None
        if all("error" not in results.get(modality, {}) for modality in ("rgb", "thermal")):
            try:
                database = get_db()
                farmer_exists = database.execute(
                    "SELECT 1 FROM farmers WHERE id = ?", (session["farmer_id"],)
                ).fetchone()
                if farmer_exists is None:
                    current_app.logger.warning("Skipping analysis history for an unavailable farmer account.")
                else:
                    cursor = database.execute(
                    """INSERT INTO analysis_history
                    (farmer_id, rgb_disease, rgb_confidence, thermal_severity,
                     thermal_confidence, fusion_assessment, limitations)
                    VALUES (?, ?, ?, ?, ?, ?, ?)""",
                        (
                            session["farmer_id"], results["rgb"]["disease"], results["rgb"]["confidence"],
                            results["thermal"]["severity"], results["thermal"]["confidence"],
                            results["fusion"].get("assessment"), results["fusion"].get("limitations"),
                        ),
                    )
                    database.commit()
                    history_id = cursor.lastrowid
            except sqlite3.Error:
                current_app.logger.exception("Lycora Lens could not save completed analysis metadata.")
                flash(PAGE_TEXT[get_language()]["history_save_failed"], "error")
        result_store = app.extensions["analysis_results"]
        now = time.time()
        expired_ids = [
            key
            for key, value in result_store.items()
            if now - value["created_at"] > ANALYSIS_RESULT_TTL
            or value["farmer_id"] == session["farmer_id"]
        ]
        for key in expired_ids:
            result_store.pop(key, None)
        while len(result_store) >= 32:
            oldest_id = min(
                result_store,
                key=lambda key: result_store[key]["created_at"],
            )
            result_store.pop(oldest_id)
        result_store[result_id] = {
            "created_at": now,
            "farmer_id": session["farmer_id"],
            "results": results,
            "rgb_preview": rgb_preview,
            "thermal_preview": thermal_preview,
            "history_id": history_id,
        }
        return redirect(url_for("analysis_result", result_id=result_id))

    @app.get("/analysis/<result_id>")
    @login_required
    def analysis_result(result_id):
        stored = app.extensions["analysis_results"].get(result_id)
        if (
            stored is None
            or stored["farmer_id"] != session.get("farmer_id")
            or time.time() - stored["created_at"] > ANALYSIS_RESULT_TTL
        ):
            app.extensions["analysis_results"].pop(result_id, None)
            flash(TEXT[get_language()]["result_expired"], "error")
            return redirect(url_for("dashboard"))

        result = stored["results"]
        recommendations = generate_recommendations(result, language=get_language())
        return render_template(
            "analysis_results.html",
            result_id=result_id,
            results=result,
            rgb_preview=stored["rgb_preview"],
            thermal_preview=stored["thermal_preview"],
            analysis_complete=(
                "error" not in result.get("rgb", {})
                and "error" not in result.get("thermal", {})
            ),
            recommendations=recommendations,
            history_id=stored.get("history_id"),
        )

    @app.post("/analysis/<result_id>/clear")
    @login_required
    def clear_analysis(result_id):
        verify_csrf()
        stored = app.extensions["analysis_results"].get(result_id)
        if stored is not None and stored["farmer_id"] == session.get("farmer_id"):
            app.extensions["analysis_results"].pop(result_id, None)
        return redirect(url_for("dashboard"))

    @app.post("/logout")
    @login_required
    def logout():
        verify_csrf()
        language = get_language()
        farmer_id = session.get("farmer_id")
        result_store = app.extensions["analysis_results"]
        for result_id in [
            key for key, value in result_store.items()
            if value["farmer_id"] == farmer_id
        ]:
            result_store.pop(result_id, None)
        session.clear()
        app.extensions["assistant_conversations"].pop(farmer_id, None)
        app.extensions["assistant_requests"].pop(farmer_id, None)
        session["language"] = language
        flash(TEXT[language]["logged_out"], "success")
        return redirect(url_for("login"))

    @app.errorhandler(500)
    def internal_error(_error):
        return render_template("auth_error.html", message=TEXT[get_language()]["database_error"]), 500

    return app


def safe_local_redirect(target):
    parsed = urlsplit(target)
    if parsed.scheme or parsed.netloc or not parsed.path.startswith("/") or parsed.path.startswith("//"):
        return url_for("dashboard") if session.get("farmer_id") else url_for("login")
    return target


def image_data_uri(content):
    from PIL import Image

    with Image.open(io.BytesIO(content)) as image:
        image = image.convert("RGB")
        image.thumbnail((900, 900), Image.Resampling.LANCZOS)
        preview = io.BytesIO()
        image.save(preview, format="JPEG", quality=82, optimize=True)
    return f"data:image/jpeg;base64,{b64encode(preview.getvalue()).decode('ascii')}"


def validate_fusion_results(results, logger):
    """Check Fusion output before caching it so missing fields are visible."""
    if not isinstance(results, dict):
        raise ValueError("Late fusion returned a non-object result.")

    checked = {}
    for modality, label_field in (("rgb", "disease"), ("thermal", "severity")):
        prediction = results.get(modality)
        if not isinstance(prediction, dict):
            detail = f"{modality} prediction result is missing or has an invalid format."
            logger.error(detail)
            checked[modality] = {"error": detail}
            continue
        if prediction.get("error"):
            logger.error("%s model inference failed: %s", modality.upper(), prediction["error"])
            checked[modality] = {"error": str(prediction["error"])}
            continue

        label = prediction.get(label_field)
        probabilities = prediction.get("probabilities")
        confidence = prediction.get("confidence")
        if not isinstance(label, str) or not label.strip():
            detail = f"{modality} prediction did not include a {label_field}."
            logger.error(detail)
            checked[modality] = {"error": detail}
            continue
        if not isinstance(probabilities, dict) or not probabilities:
            detail = f"{modality} prediction did not include class probabilities."
            logger.error(detail)
            checked[modality] = {"error": detail}
            continue
        try:
            confidence = float(confidence) if confidence is not None else None
            probabilities = {
                str(class_name): float(value)
                for class_name, value in probabilities.items()
            }
        except (TypeError, ValueError):
            detail = f"{modality} prediction contains invalid confidence or probability values."
            logger.error(detail)
            checked[modality] = {"error": detail}
            continue
        if (
            confidence is None
            or not math.isfinite(confidence)
            or not 0.0 <= confidence <= 1.0
            or label not in probabilities
            or any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in probabilities.values())
        ):
            detail = f"{modality} prediction contains missing or out-of-range confidence data."
            logger.error(detail)
            checked[modality] = {"error": detail}
            continue
        checked[modality] = {
            label_field: label,
            "confidence": confidence,
            "probabilities": probabilities,
        }

    fusion = results.get("fusion")
    if not isinstance(fusion, dict):
        logger.error("Late fusion did not return its combined assessment object.")
        fusion = {}
    for field in ("assessment", "recommendation", "limitations"):
        value = fusion.get(field)
        if value is not None and not isinstance(value, str):
            logger.error("Late fusion returned an invalid %s field.", field)
            value = None
        fusion[field] = value
    checked["fusion"] = fusion
    return checked


def database_unavailable():
    flash(TEXT[get_language()]["database_error"], "error")


def valid_identity(identity):
    if len(identity) < 3 or len(identity) > 254 or any(ch.isspace() for ch in identity):
        return False
    if "@" in identity:
        return bool(re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", identity))
    return bool(re.fullmatch(r"[A-Za-z0-9_.-]{3,64}", identity))


app = create_app()

if __name__ == "__main__":
    if not app.config.get("SECRET_KEY"):
        raise RuntimeError("Set the LYCORA_SECRET_KEY environment variable before starting Lycora Lens.")
    app.run(host="127.0.0.1", port=5000, debug=False)
