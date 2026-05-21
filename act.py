import os
import time
import requests
from colorama import Fore, Style, init
from dotenv import load_dotenv


# Load variables from .env file into environment
load_dotenv()


# Initialize colorama for colored terminal output
init(autoreset=True)


# Best free summarization model on HuggingFace
DEFAULT_MODEL = "facebook/bart-large-cnn"


# Read API key from .env file
HF_API_KEY = os.getenv("HF_API_KEY", "")


# Only the new router endpoint works — legacy api-inference.huggingface.co is DNS-blocked
ENDPOINT_TEMPLATES = [
   "https://router.huggingface.co/hf-inference/models/{model}",  # New (2024+)
]




def get_headers() -> dict:
   return {
       "Authorization": f"Bearer {HF_API_KEY}",
       "Content-Type": "application/json",
   }




def query(payload: dict, model_name: str = DEFAULT_MODEL, retries: int = 4) -> dict | list:
   """
   Tries the new HF router endpoint first, falls back to legacy endpoint.
   Retries on model-loading (cold start) responses.
   """
   last_error = None


   for endpoint_template in ENDPOINT_TEMPLATES:
       url = endpoint_template.format(model=model_name)
       print(Fore.CYAN + f"  \u2192  Trying: {url}")


       for attempt in range(1, retries + 1):
           try:
               response = requests.post(
                   url,
                   headers=get_headers(),
                   json=payload,
                   timeout=60
               )


               # Surface raw HTTP errors clearly
               if response.status_code == 401:
                   print(Fore.RED + "  \u274c  401 Unauthorized — your HF_API_KEY is invalid or expired.")
                   print(Fore.YELLOW + "      Get a fresh token at: https://huggingface.co/settings/tokens")
                   return {"error": "Invalid API key"}


               if response.status_code == 403:
                   print(Fore.RED + f"  \u274c  403 Forbidden on {url}")
                   print(Fore.YELLOW + "      This endpoint may require a Pro subscription or is geo-blocked.")
                   break  # Try next endpoint


               if response.status_code == 503:
                   print(Fore.YELLOW + f"  \u23f3  503 Service unavailable (attempt {attempt}/{retries}). Waiting 15s...")
                   time.sleep(15)
                   continue


               result = response.json()


               # Model cold-start: HF returns {"error": "Loading...", "estimated_time": N}
               if isinstance(result, dict) and "loading" in result.get("error", "").lower():
                   wait = result.get("estimated_time", 20)
                   print(Fore.YELLOW + f"  \u23f3  Model loading (attempt {attempt}/{retries}), "
                         f"waiting {wait:.0f}s...")
                   time.sleep(float(wait) + 2)
                   continue


               return result  # Success


           except requests.exceptions.ConnectionError as e:
               last_error = e
               print(Fore.RED + f"  \u274c  Connection failed on {url}")
               print(Fore.YELLOW + f"      Reason: {e}")
               break  # Connection errors won't resolve with retries — try next endpoint


           except requests.exceptions.Timeout:
               print(Fore.RED + f"  \u274c  Timed out (attempt {attempt}/{retries}). Retrying...")
               time.sleep(5)


           except Exception as e:
               print(Fore.RED + f"  \u274c  Unexpected error: {type(e).__name__}: {e}")
               last_error = e
               break


   print(Fore.RED + "\n  \u274c  All endpoints failed.")
   print(Fore.YELLOW + "  \U0001f4cb  Checklist:")
   print(Fore.YELLOW + "      1. Run diagnose_hf.py to pinpoint the issue")
   print(Fore.YELLOW + "      2. Verify HF_API_KEY in .env starts with 'hf_'")
   print(Fore.YELLOW + "      3. Check token permissions at https://huggingface.co/settings/tokens")
   print(Fore.YELLOW + "      4. Try a VPN if you're in a region that blocks HuggingFace")
   return {"error": str(last_error) if last_error else "All endpoints exhausted"}




def summarize_text(
   text: str,
   min_length: int,
   max_length: int,
   model_name: str = DEFAULT_MODEL
) -> str | None:
   """
   Summarizes the given text using the specified HuggingFace model.
   Returns the summary string, or None on failure.
   """
   payload = {
       "inputs": text,
       "parameters": {
           "min_length": min_length,
           "max_length": max_length,
           "do_sample": False,
           "truncation": "only_first"
       }
   }


   print(Fore.BLUE + Style.BRIGHT + f"\n\U0001f916  Summarizing using model: {model_name}")


   result = query(payload, model_name=model_name)


   # Success: [{"summary_text": "..."}]
   if isinstance(result, list) and result and "summary_text" in result[0]:
       return result[0]["summary_text"]


   if isinstance(result, dict) and "error" in result:
       print(Fore.RED + f"  \u274c  API error: {result['error']}")
   else:
       print(Fore.RED + f"  \u274c  Unexpected response: {result}")


   return None




def validate_key() -> bool:
   """Basic sanity check on the API key before making any calls."""
   if not HF_API_KEY:
       print(Fore.RED + "\n  \u274c  HF_API_KEY not found in .env")
       print(Fore.YELLOW + "      Add this line to your .env file:")
       print(Fore.YELLOW + "      HF_API_KEY=hf_xxxxxxxxxxxxxxxxxxxx")
       return False
   if not HF_API_KEY.startswith("hf_"):
       print(Fore.YELLOW + f"\n  \u26a0\ufe0f  Warning: API key doesn't start with 'hf_' — may be invalid.")
       print(Fore.YELLOW + "      Current value starts with: " + HF_API_KEY[:6] + "...")
   return True




def main():
   print(Fore.CYAN + Style.BRIGHT + "\n" + "=" * 55)
   print(Fore.CYAN + Style.BRIGHT + "       \U0001f4dd  AI Text Summarizer  \U0001f916")
   print(Fore.CYAN + Style.BRIGHT + "=" * 55)


   if not validate_key():
       return


   # Greet the user
   print(Fore.YELLOW + Style.BRIGHT + "\n\U0001f44b  Hi there! What's your name?")
   user_name = input("  Your name: ").strip() or "User"
   print(Fore.GREEN + f"\n  Welcome, {user_name}! Let's summarize your text \u2728\n")


   # Get text to summarize
   print(Fore.YELLOW + Style.BRIGHT + "  Paste the text you want to summarize (press Enter twice when done):")
   lines = []
   while True:
       line = input()
       if line == "" and lines and lines[-1] == "":
           break
       lines.append(line)
   user_text = "\n".join(lines).strip()


   if not user_text:
       print(Fore.RED + "\n  \u274c  No text provided. Exiting.")
       return


   # Model selection
   print(Fore.YELLOW + f"\n  Enter a HuggingFace model name, or press Enter for default")
   print(Fore.CYAN + f"  Default : {DEFAULT_MODEL}  (recommended)")
   print(Fore.CYAN +  "  Lighter : sshleifer/distilbart-cnn-12-6")
   model_choice = input("  Model name: ").strip() or DEFAULT_MODEL


   # Summarization style
   print(Fore.YELLOW + "\n  Choose summarization style:")
   print("    1.  Standard  \u2014 Quick & concise   (50\u2013150 words)")
   print("    2.  Detailed  \u2014 Thorough & expanded (80\u2013250 words)")
   style_choice = input("  Enter 1 or 2 [default: 1]: ").strip()


   if style_choice == "2":
       min_length, max_length = 120, 235
       print(Fore.BLUE + "  \U0001f4d6  Using detailed summarization settings...")
   else:
       min_length, max_length = 50, 160
       print(Fore.BLUE + "  \u26a1  Using standard summarization settings...")


   summary = summarize_text(user_text, min_length, max_length, model_name=model_choice)


   print()
   print(Fore.CYAN + "=" * 55)
   if summary:
       print(Fore.GREEN + Style.BRIGHT + f"  \U0001f4cb  Summary for {user_name}:\n")
       print(Fore.GREEN + f"  {summary}")
   else:
       print(Fore.RED + "  \u274c  Failed to generate summary. See errors above.")
   print(Fore.CYAN + "=" * 55 + "\n")




if __name__ == "__main__":
   main()
