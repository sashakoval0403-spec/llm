from .pipeline import DataCleaningPipeline

examples = [
    "<div>Hello. How are you? I am AI. Nice to meet you!!!</div>",
    "🔥🔥 LIMITED OFFER 🔥🔥 Buy now!!! CLICK HERE!!!",
    "This is a clean and meaningful English sentence that should survive filtering.",
    "Привет как дела? это не английский язык. Это русский язык",
    "Hi"  # too short
]

pipe = DataCleaningPipeline()

for e in examples:
    result = pipe.clean(e)
    print("\nRAW:")
    print(e)
    print("RESULT:")
    print(result)
