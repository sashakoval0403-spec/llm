#  Data Cleaning Pipeline

This project demonstrates a realistic **text data cleaning pipeline** designed for preparing datasets used in **LLM training and fine-tuning**.

The goal is not just "clean text", but to handle the types of noise that appear in **real web-scale corpora**.

---

## What this project shows

This project demonstrates practical skills required in real ML / LLM teams:

✅ Handling broken Unicode (mojibake, encoding artifacts)  
✅ HTML stripping at scale  
✅ Control character removal  
✅ Language filtering (English-only)  
✅ Confidence-based filtering  
✅ Token-length filtering  
✅ Clean separation of steps into a reusable pipeline  

---

## Technical Approach

Each text sample goes through the following stages:

1. Unicode normalization using `ftfy`
2. HTML removal using `BeautifulSoup`
3. Removal of hidden control characters
4. Aggressive whitespace normalization
5. Language detection with probability threshold
6. Token length validation

Only samples that survive all checks are considered clean.

---

## Example Transformations

Dirty → Clean examples:

### Example 1

**Raw:**
```html
<div>Hello. How are you? I am AI. Nice to meet you!!!</div>
```
**Cleaned:**
```html
Hello. How are you? I am AI. Nice to meet you!!!
```
### Example 2

**Raw:**
```html
🔥🔥 LIMITED OFFER 🔥🔥 Buy now!!! CLICK HERE!!!
```
**Cleaned:**
```html
LIMITED OFFER Buy now!!! CLICK HERE!!!
```
### Example 3

**Raw:**
```html
This is a clean and meaningful English sentence that should survive filtering.
```
**Cleaned:**
```html
This is a clean and meaningful English sentence that should survive filtering.
```

### Example 4

**Raw:**
```html
Привет как дела это не английский
```
**Cleaned:**
```html
Filtered: non_English
```

### Example 5

**Raw:**
```html
Hi
```
**Cleaned:**
```html
Filtered: too_short
```

## How to run
python -m app.examples

## Why this matters
Real LLMs are trained on messy data.
A good engineer is not judged by model size,
but by how well they understand the data that shapes the model.
This pipeline demonstrates that understanding.
