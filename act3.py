import os
import time
import requests
from dotenv import load_dotenv
from PIL import Image, ImageEnhance, ImageFilter
from io import BytesIO
from huggingface_hub import InferenceClient


# Load .env file
load_dotenv()


HF_API_KEY = os.getenv("HF_API_KEY", "")


if not HF_API_KEY:
   print("HF_API_KEY not found. Add it to your .env file:")
   print("   HF_API_KEY=hf_xxxxxxxxxxxxxxxxxxxx")
   exit()


# ─────────────────────────────────────────────────────────────
# IMPORTANT:# Model list: https://huggingface.co/models?pipeline_tag=text-to-image&inference_provider=fal-ai
# ─────────────────────────────────────────────────────────────
MODELS = [
   ("black-forest-labs/FLUX.1-schnell", "fal-ai"),   # Best quality, fast
   ("stabilityai/stable-diffusion-3.5-large-turbo", "fal-ai"),  # Fallback 1
   ("stabilityai/stable-diffusion-xl-base-1.0", "fal-ai"),      # Fallback 2
]




def generate_image_from_text(prompt: str) -> Image.Image:
   """Try each (model, provider) pair in order. Returns PIL.Image or raises."""
   last_err = None


   for model, provider in MODELS:
       print(f"  → Trying: {model}  [provider: {provider}]")
       try:
           client = InferenceClient(provider=provider, api_key=HF_API_KEY)
           image = client.text_to_image(prompt, model=model)
           return image  # Success
       except Exception as e:
           last_err = str(e)
           print(f"  ✗ Failed: {last_err}")
           continue


   raise Exception(f"All models failed. Last error: {last_err}")




def post_process_image(image: Image.Image) -> Image.Image:
   """Enhance brightness, contrast, and apply a soft blur."""
   image = ImageEnhance.Brightness(image).enhance(1.2)
   image = ImageEnhance.Contrast(image).enhance(1.3)
   return image.filter(ImageFilter.GaussianBlur(radius=2))




def main():
   print("=" * 60)
   print("Post-Processing Magic Workshop")
   print("=" * 60)
   print("Generates an image from your text + applies effects.")
   print("Type 'exit' to quit.\n")


   while True:
       user_input = input("Enter a description for the image (or 'exit'):\n> ").strip()


       if user_input.lower() in ("exit", "quit", "q"):
           print("Goodbye!")
           break


       if not user_input:
           continue


       try:
           print("\nGenerating image...")
           image = generate_image_from_text(user_input)
           print("Image generated! Applying post-processing effects...")
           processed_image = post_process_image(image)
           processed_image.show()


           save_option = input("\nSave the processed image? (yes/no): ").strip().lower()
           if save_option == "yes":
               file_name = input("Filename (without extension): ").strip()
               if file_name:
                   processed_image.save(f"{file_name}.png")
                   print(f"✓ Saved as {file_name}.png")
               else:
                   print("No filename entered, image not saved.")


           print("\n" + "-" * 60 + "\n")


       except Exception as e:
           print(f"Error: {e}\n")




if __name__ == "__main__":
   main()
