import concurrent.futures
import requests
import time
from pathlib import Path

URL = "http://127.0.0.1:8510/v1/extract"

IMAGES = [
    r"C:\Users\ext.h.bahmanighajar\Downloads\AX\AX\8cea4e33-8472-417d-8db4-93f5cc3b38a6.jpg",
    r"C:\Users\ext.h.bahmanighajar\Downloads\AX\AX\8cea4e33-8472-417d-8db4-93f5cc3b38a6.jpg",
    r"C:\Users\ext.h.bahmanighajar\Downloads\AX\AX\8cea4e33-8472-417d-8db4-93f5cc3b38a6.jpg",
    r"C:\Users\ext.h.bahmanighajar\Downloads\AX\AX\8cea4e33-8472-417d-8db4-93f5cc3b38a6.jpg",
    r"C:\Users\ext.h.bahmanighajar\Downloads\AX\AX\8cea4e33-8472-417d-8db4-93f5cc3b38a6.jpg",
    r"C:\Users\ext.h.bahmanighajar\Downloads\AX\AX\8cea4e33-8472-417d-8db4-93f5cc3b38a6.jpg",
    r"C:\Users\ext.h.bahmanighajar\Downloads\AX\AX\8cea4e33-8472-417d-8db4-93f5cc3b38a6.jpg",
    r"C:\Users\ext.h.bahmanighajar\Downloads\AX\AX\8cea4e33-8472-417d-8db4-93f5cc3b38a6.jpg",
    r"C:\Users\ext.h.bahmanighajar\Downloads\AX\AX\8cea4e33-8472-417d-8db4-93f5cc3b38a6.jpg",
    r"C:\Users\ext.h.bahmanighajar\Downloads\AX\AX\8cea4e33-8472-417d-8db4-93f5cc3b38a6.jpg",
    r"C:\Users\ext.h.bahmanighajar\Downloads\AX\AX\8cea4e33-8472-417d-8db4-93f5cc3b38a6.jpg",
    r"C:\Users\ext.h.bahmanighajar\Downloads\AX\AX\8cea4e33-8472-417d-8db4-93f5cc3b38a6.jpg",
    r"C:\Users\ext.h.bahmanighajar\Downloads\AX\AX\8cea4e33-8472-417d-8db4-93f5cc3b38a6.jpg",
    r"C:\Users\ext.h.bahmanighajar\Downloads\AX\AX\8cea4e33-8472-417d-8db4-93f5cc3b38a6.jpg"
]

def send_request(image_path):
    image_path = Path(image_path)
    start = time.time()

    try:
        with open(image_path, "rb") as f:
            response = requests.post(
                URL,
                files={
                    "file": (
                        image_path.name,
                        f,
                        "image/jpeg"
                    )
                },
                timeout=180
            )

        elapsed = time.time() - start

        return {
            "file": image_path.name,
            "status": response.status_code,
            "time": round(elapsed, 2),
            "response": response.json()
        }

    except Exception as e:
        elapsed = time.time() - start

        return {
            "file": image_path.name,
            "status": "ERROR",
            "time": round(elapsed, 2),
            "response": str(e)
        }


print("Starting concurrent test...")
print()

start_all = time.time()

with concurrent.futures.ThreadPoolExecutor(max_workers=len(IMAGES)) as executor:
    results = list(executor.map(send_request, IMAGES))

total_time = time.time() - start_all

print()
print("=" * 70)
print("CONCURRENCY TEST RESULTS")
print("=" * 70)

for result in results:
    print()
    print(f"File        : {result['file']}")
    print(f"HTTP Status : {result['status']}")
    print(f"Time        : {result['time']} sec")

    if isinstance(result["response"], dict):
        print(
            "Card        :",
            result["response"].get("card_detected")
        )
        print(
            "Confidence  :",
            result["response"].get("card_confidence_percent")
        )
        print(
            "National ID :",
            result["response"].get("national_id")
        )
    else:
        print("Response    :", result["response"])

print()
print("=" * 70)
print(f"TOTAL WALL TIME: {total_time:.2f} sec")
print("=" * 70)