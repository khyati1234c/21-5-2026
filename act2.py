import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from datetime import datetime
from PIL import Image


# Load .env file from the same directory as this script
load_dotenv()


HF_API_KEY = os.getenv("HF_API_KEY", "")


if not HF_API_KEY:
   print(" HF_API_KEY not found. Add it to your .env file:")
   print("   HF_API_KEY=hf_xxxxxxxxxxxxxxxxxxxx")
   exit(1)


if not HF_API_KEY.startswith("hf_"):
   print(f"  Warning: API key doesn't look right (should start with 'hf_')")


# MODEL PRIORITY LIST - Primary model first, fallbacks only if it fails
MODELS = [
   "stabilityai/stable-diffusion-xl-base-1.0",
   "stabilityai/sdxl-turbo",
   "runwayml/stable-diffusion-v1-5",
]


# Initialize client using router endpoint (legacy api-inference endpoint may be DNS-blocked)
client = InferenceClient(
   api_key=HF_API_KEY,
   base_url="https://router.huggingface.co/hf-inference",
)


print(f" Client ready | Primary model: {MODELS[0]}")
print("Type 'quit' to exit\n")


while True:
   prompt = input("Enter prompt: ").strip()
   if prompt.lower() in ["quit", "exit", "q"]:
       break
   if not prompt:
       continue


   print("Generating...")
   image = None


   for model in MODELS:
       try:
           image = client.text_to_image(prompt, model=model)
           print(f"  ✓ Used model: {model}")
           break
       except Exception as e:
           print(f"  ✗ {model} failed: {e}")
           continue


   if image:
       timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
       filename = f"generated_{timestamp}.png"
       image.save(filename)
       print(f"✓ Saved: {filename}")
       image.show()
       print()
   else:
       print(" All models failed. Check your API key and internet connection.\n")


print("Goodbye!")
