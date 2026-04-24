import google.generativeai as genai

# --- PASTE YOUR KEY HERE ---
api_key = "AIzaSyA1IIkJAKVDlzkVP4MsVDbkQXQinbXV0UI"

genai.configure(api_key=api_key)

print("🔍 Checking your API key...")
try:
    print("Available models for you:")
    for m in genai.list_models():
        if 'generateContent' in m.supported_generation_methods:
            # We only want models that can chat
            print(f"   ✅ {m.name}")
except Exception as e:
    print(f"❌ Error: {e}")