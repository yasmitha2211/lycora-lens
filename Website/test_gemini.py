
import os
from google import genai

client = None
api_key = os.getenv("GEMINI_API_KEY")

try:
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing.")

    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model="gemini-3.6-flash",
        contents="Reply with exactly: Gemini is working."
    )

    print("SUCCESS:", response.text)

except Exception as error:
    print("Error type:", type(error).__name__)
    print("HTTP status:", getattr(error, "code", "not provided"))
    print("API status:", getattr(error, "status", "not provided"))

    # Show the explanation, while redacting the API key.
    message = getattr(error, "message", None) or str(error)
    message = str(message).replace(api_key or "", "[REDACTED]")
    print("Error details:", message[:1500])

finally:
    if client is not None:
        client.close()
