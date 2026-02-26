import base64
import requests
import os


def image_qa(image_path, question):
    with open(image_path, "rb") as image_file:
        base64_string = base64.b64encode(image_file.read()).decode('utf-8')

    payload = {
        "image_base64": base64_string,
        "question": question
    }

    print(f"--- Sending request to API ---")
    print(f"Question: {question}")

    try:
        response = requests.post("http://127.0.0.1:8000/api/v1/ask", json=payload)
        response.raise_for_status()
        result = response.json()

        print(f"\n--- Model Response ---")
        print(f"Answer: {result['answer']}")
        print(f"Time taken: {result['inference_time_sec']} sec")
        print(f"Model: {result['model_used']}")

    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    PATH_TO_IMG = "llm_picture.jpg"

    if os.path.exists(PATH_TO_IMG):
        image_qa(PATH_TO_IMG, "Describe the image.")
    else:
        print(f"Please put an image named '{PATH_TO_IMG}' in the folder.")