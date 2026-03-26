# Gemini API — Image & Video Generation
## Complete Coding Reference (as of March 2026)

---

## SETUP

```python
pip install google-genai pillow
```

```python
from google import genai
from google.genai import types
from PIL import Image
import time

client = genai.Client()  # Uses GOOGLE_API_KEY env var
```

---

---

# PART 1: IMAGE GENERATION (Nano Banana)

## Models

| Model Code | Name | Best For |
|---|---|---|
| `gemini-3.1-flash-image-preview` | Nano Banana 2 | **Best all-around** — speed + intelligence + cost |
| `gemini-3-pro-image-preview` | Nano Banana Pro | Professional assets, complex instructions, best quality |
| `gemini-2.5-flash-image` | Nano Banana | High-volume, low-latency, simple tasks |

> All generated images include a **SynthID watermark**.

---

## 1. Text-to-Image

```python
from google import genai
from google.genai import types

client = genai.Client()

response = client.models.generate_content(
    model="gemini-3.1-flash-image-preview",
    contents=["A futuristic city built inside a giant glass bottle floating in space"],
    config=types.GenerateContentConfig(
        response_modalities=["TEXT", "IMAGE"],  # or just ["IMAGE"]
        image_config=types.ImageConfig(
            aspect_ratio="16:9",   # See aspect ratio table below
            image_size="2K"        # "512", "1K", "2K", "4K"
        )
    )
)

for part in response.parts:
    if part.text:
        print(part.text)
    elif part.inline_data:
        image = part.as_image()
        image.save("output.png")
```

---

## 2. Image Editing (Image + Text → Image)

```python
response = client.models.generate_content(
    model="gemini-3.1-flash-image-preview",
    contents=[
        "Add a small wizard hat on the cat. Keep everything else the same.",
        Image.open("cat.png")  # PIL Image
    ],
    config=types.GenerateContentConfig(
        response_modalities=["TEXT", "IMAGE"]
    )
)
```

---

## 3. Multi-Turn / Conversational Editing

```python
chat = client.chats.create(
    model="gemini-3.1-flash-image-preview",
    config=types.GenerateContentConfig(
        response_modalities=["TEXT", "IMAGE"],
    )
)

# Turn 1 — generate
response = chat.send_message("Create a vibrant infographic about photosynthesis.")

# Turn 2 — edit
response = chat.send_message(
    "Update this infographic to be in Spanish. Do not change any other elements.",
    config=types.GenerateContentConfig(
        image_config=types.ImageConfig(
            aspect_ratio="16:9",
            image_size="2K"
        )
    )
)

for part in response.parts:
    if part.text:
        print(part.text)
    elif image := part.as_image():
        image.save("output.png")
```

---

## 4. Multiple Reference Images (Up to 14)

```python
# gemini-3.1-flash-image-preview supports:
#   - Up to 10 object/asset images (high-fidelity)
#   - Up to 4 character images (consistency)
# gemini-3-pro-image-preview supports:
#   - Up to 6 object images + up to 5 character images

response = client.models.generate_content(
    model="gemini-3.1-flash-image-preview",
    contents=[
        "An office group photo of these people making funny faces.",
        Image.open("person1.png"),
        Image.open("person2.png"),
        Image.open("person3.png"),
    ],
    config=types.GenerateContentConfig(
        response_modalities=["TEXT", "IMAGE"],
        image_config=types.ImageConfig(
            aspect_ratio="5:4",
            image_size="2K"
        )
    )
)
```

---

## 5. Grounding with Google Search (Real-time info)

```python
response = client.models.generate_content(
    model="gemini-3.1-flash-image-preview",
    contents="Visualize the current 5-day weather forecast for Dhaka as a clean modern chart.",
    config=types.GenerateContentConfig(
        response_modalities=["TEXT", "IMAGE"],
        image_config=types.ImageConfig(aspect_ratio="16:9"),
        tools=[{"google_search": {}}]
    )
)
# Response includes groundingMetadata with searchEntryPoint and groundingChunks
```

### Image Search Grounding (3.1 Flash only)

```python
response = client.models.generate_content(
    model="gemini-3.1-flash-image-preview",
    contents="A detailed painting of a resplendent quetzal bird on a flower.",
    config=types.GenerateContentConfig(
        response_modalities=["IMAGE"],
        tools=[
            types.Tool(google_search=types.GoogleSearch(
                search_types=types.SearchTypes(
                    web_search=types.WebSearch(),
                    image_search=types.ImageSearch()   # 3.1 Flash only
                )
            ))
        ]
    )
)
# NOTE: Cannot search for real-world images of people.
# Must attribute: link to the webpage containing the source image.
```

---

## 6. Thinking Control (3.1 Flash only)

```python
response = client.models.generate_content(
    model="gemini-3.1-flash-image-preview",
    contents="A complex surreal scene...",
    config=types.GenerateContentConfig(
        response_modalities=["IMAGE"],
        thinking_config=types.ThinkingConfig(
            thinking_level="High",      # "minimal" (default, lowest latency) or "High"
            include_thoughts=True       # Whether to return thought images in response
        )
    )
)

# Thinking is ALWAYS ON by default and cannot be disabled.
# Thinking tokens are billed whether include_thoughts is True or False.

for part in response.parts:
    if part.thought:
        continue  # Skip thought images if not needed
    if part.text:
        print(part.text)
    elif image := part.as_image():
        image.save("final.png")
```

---

## Aspect Ratios & Resolutions

### Gemini 3.1 Flash Image Preview (supports all)

| Aspect Ratio | 512 | 1K | 2K | 4K |
|---|---|---|---|---|
| 1:1 | 512×512 | 1024×1024 | 2048×2048 | 4096×4096 |
| 16:9 | 688×384 | 1376×768 | 2752×1536 | 5504×3072 |
| 9:16 | 384×688 | 768×1376 | 1536×2752 | 3072×5504 |
| 4:3 | 600×448 | 1200×896 | 2400×1792 | 4800×3584 |
| 3:2 | 632×424 | 1264×848 | 2528×1696 | 5056×3392 |
| 21:9 | 792×168 | 1584×672 | 3168×1344 | 6336×2688 |

**All ratios:** `1:1`, `1:4`, `1:8`, `2:3`, `3:2`, `3:4`, `4:1`, `4:3`, `4:5`, `5:4`, `8:1`, `9:16`, `16:9`, `21:9`

> ⚠️ Use **uppercase K** — `1K`, `2K`, `4K`. Lowercase `1k` is rejected.
> `gemini-2.5-flash-image` only generates at 1K (1024px).

---

## Output Config Reference

```python
config=types.GenerateContentConfig(
    response_modalities=["TEXT", "IMAGE"],   # or ["IMAGE"] for image only
    image_config=types.ImageConfig(
        aspect_ratio="16:9",  # string
        image_size="2K"       # "512", "1K", "2K", "4K"
    ),
    thinking_config=types.ThinkingConfig(    # 3.1 Flash only
        thinking_level="High",              # "minimal" | "High"
        include_thoughts=True
    ),
    tools=[{"google_search": {}}]           # optional grounding
)
```

---

---

# PART 2: VIDEO GENERATION (Veo)

## Models

| Model Code | Name | Status | Audio |
|---|---|---|---|
| `veo-3.1-generate-preview` | Veo 3.1 | Preview | ✅ Native audio |
| `veo-3-generate` | Veo 3 | Stable | ✅ Native audio |
| `veo-2-generate` | Veo 2 | Stable | ❌ Silent only |

> All generated videos include a **SynthID watermark**.
> Videos are stored server-side for **2 days** — download within that window.

---

## 1. Text-to-Video

```python
import time
from google import genai
from google.genai import types

client = genai.Client()

operation = client.models.generate_videos(
    model="veo-3.1-generate-preview",
    prompt="A close-up of two hikers discovering claw marks on a tree in a misty forest. A man murmurs, 'That's no ordinary bear.' The woman whispers, 'Then what is it?'",
    config=types.GenerateVideosConfig(
        aspect_ratio="16:9",      # "16:9" (default) or "9:16"
        resolution="1080p",       # "720p" (default), "1080p", "4k"
        duration_seconds="8",     # "4", "6", "8"
        number_of_videos=1
    )
)

# Poll until done
while not operation.done:
    print("Generating...")
    time.sleep(10)
    operation = client.operations.get(operation)

# Download
video = operation.response.generated_videos[0]
client.files.download(file=video.video)
video.video.save("output.mp4")
```

---

## 2. Image-to-Video (Animate an Image)

```python
operation = client.models.generate_videos(
    model="veo-3.1-generate-preview",
    prompt="The cat slowly stretches and yawns in the warm sunlight.",
    image=Image.open("cat.png"),   # PIL Image — used as the first frame
)

# ... same polling + download pattern
```

---

## 3. First & Last Frame Interpolation (Veo 3.1 only)

```python
operation = client.models.generate_videos(
    model="veo-3.1-generate-preview",
    prompt="A ghostly woman slowly fades from the swing and vanishes.",
    image=first_image,   # PIL Image — starting frame (primary input)
    config=types.GenerateVideosConfig(
        last_frame=last_image    # PIL Image — ending frame
    )
)
```

---

## 4. Reference Images to Guide Video (Veo 3.1 only, up to 3 images)

```python
dress_ref = types.VideoGenerationReferenceImage(
    image=dress_image,    # PIL Image
    reference_type="asset"
)
person_ref = types.VideoGenerationReferenceImage(
    image=person_image,
    reference_type="asset"
)

operation = client.models.generate_videos(
    model="veo-3.1-generate-preview",
    prompt="The woman in the dress walks confidently through shallow turquoise water.",
    config=types.GenerateVideosConfig(
        reference_images=[dress_ref, person_ref],
        duration_seconds="8"    # Must be "8" when using reference images
    )
)
```

---

## 5. Video Extension (Veo 3.1 only)

Extend a previously generated video by 7 seconds, up to 20 times.

```python
# 'operation' must be from a PREVIOUS generation (not older than 2 days)
extend_operation = client.models.generate_videos(
    model="veo-3.1-generate-preview",
    video=operation.response.generated_videos[0].video,  # Must be Veo-generated
    prompt="Track the butterfly as it lands on an orange flower.",
    config=types.GenerateVideosConfig(
        number_of_videos=1,
        resolution="720p"   # Extension is limited to 720p only
    )
)

# ... same polling + download pattern
```

---

## 6. Polling Pattern (Required for all video generation)

Video generation is async. Always poll.

```python
# Option A: Use operation object directly
while not operation.done:
    time.sleep(10)
    operation = client.operations.get(operation)

# Option B: Use operation name string (useful for resuming)
operation = types.GenerateVideosOperation(name=operation.name)
while not operation.done:
    time.sleep(10)
    operation = client.operations.get(operation)

# Result
video = operation.response.generated_videos[0]
client.files.download(file=video.video)
video.video.save("output.mp4")
```

---

## Video Parameters Reference

| Parameter | Veo 3.1 | Veo 3 | Veo 2 |
|---|---|---|---|
| `aspect_ratio` | `"16:9"` (default), `"9:16"` | `"16:9"`, `"9:16"` | `"16:9"`, `"9:16"` |
| `resolution` | `"720p"` (default), `"1080p"`, `"4k"` | `"720p"`, `"1080p"`, `"4k"` | `"720p"` only |
| `duration_seconds` | `"4"`, `"6"`, `"8"` | `"4"`, `"6"`, `"8"` | `"5"`, `"6"`, `"8"` |
| `number_of_videos` | `1` | `1` | `1` or `2` |
| `reference_images` | ✅ Up to 3 | ❌ | ❌ |
| `last_frame` | ✅ | ❌ | ❌ |
| Video extension | ✅ 720p only | ❌ | ❌ |
| Audio | ✅ Native | ✅ Native | ❌ Silent |

### Important Constraints

- `resolution="1080p"` or `"4k"` → must use `duration_seconds="8"`
- Using `reference_images` → must use `duration_seconds="8"`
- Video extension → must use `resolution="720p"`
- Input video for extension: max 141 seconds, 720p, 16:9 or 9:16
- Output of extension: up to 148 seconds total (input + generated)

---

## Prompting for Audio (Veo 3+)

```python
prompt = """
A misty Pacific Northwest forest. Two exhausted hikers push through ferns.
Man (hand on knife): "That's no ordinary bear."
Woman (voice tight with fear): "Then what is it?"
Sound: rough bark, snapping twigs, footsteps on damp earth. A lone bird chirps.
"""
# Dialogue → use quotes for specific speech
# SFX → explicitly describe sounds: "tires screeching", "engine roaring"
# Ambient → describe the environment: "eerie hum", "rain on windows"
```

---

## Latency & Limits

| Item | Details |
|---|---|
| Request latency | Min: 11 seconds / Max: 6 minutes (peak hours) |
| Video storage | 2 days (resets when video is referenced for extension) |
| Max extension cycles | 20 times |
| Max video length after extension | 148 seconds |

---

---

# QUICK COMPARISON

| Feature | Image (Nano Banana) | Video (Veo) |
|---|---|---|
| Best model | `gemini-3.1-flash-image-preview` | `veo-3.1-generate-preview` |
| Input | Text, Images | Text, Image, Video |
| Output | Image (PNG) | Video (MP4) with audio |
| Async polling needed | ❌ Synchronous | ✅ Required |
| Max resolution | 4K | 4K (8s only) |
| Audio | ❌ | ✅ (Veo 3+) |
| Watermark | ✅ SynthID | ✅ SynthID |
| Storage | Not stored | 2 days |

---

*Last updated: March 2026. Based on official Google Gemini API documentation.*
