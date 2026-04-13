# Sign Language Recognition System

A real-time sign language recognition system that uses your webcam to detect hand gestures and build sentences letter by letter. It recognizes all 26 letters of the alphabet plus SPACE and DELETE — 28 gestures in total.

Built with MediaPipe (hand detection), scikit-learn (RandomForest classifier), and Flask (web interface).

---

## How It Works

1. Your webcam captures a live feed
2. MediaPipe detects 21 landmarks on your hand (fingertips, joints, wrist)
3. Those 21 landmarks × 3 coordinates (x, y, z) = 63 features are extracted per frame
4. A trained RandomForest classifier predicts which letter you're signing
5. Predictions are smoothed over 5 frames to avoid flickering
6. Once a letter is held confidently for 1 second, it's added to your sentence and a beep plays
7. Show a different sign to detect the next letter — no need to remove your hand

---

## Requirements

- Python 3.9 or higher
- A working webcam
- Windows, Mac, or Linux

---

## Setup — Follow These Steps Exactly

### Step 1 — Download the MediaPipe Hand Model

This file is required for hand detection. It's too large to include in the repository so you must download it manually.

1. Go to this link: https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
2. The file will download automatically — it's called `hand_landmarker.task`
3. Move it into the project folder (same folder as `server.py`)

Your project folder should look like this after this step:
```
Sign-Language-Recognition/
├── config.py
├── data.pickle
├── hand_landmarker.task   ← this is what you just downloaded
├── index.html
├── model.p
├── requirements.txt
├── server.py
├── utils.py
└── ...
```

### Step 2 — Clone the Repository

```bash
git clone https://github.com/manav-shah18/Sign-Language-Recognition.git
cd Sign-Language-Recognition
```

### Step 3 — Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4 — Activate the Virtual Environment

On Windows:
```bash
venv\Scripts\activate
```

On Mac/Linux:
```bash
source venv/bin/activate
```

You should see `(venv)` appear at the start of your terminal line. This means it's active.

### Step 5 — Install Dependencies

```bash
pip install -r requirements.txt
```

This installs all required packages: Flask, OpenCV, MediaPipe, scikit-learn, and NumPy. It may take 2-3 minutes.

### Step 6 — Run the App

```bash
python server.py
```

The terminal will print several lines as it loads. **Do not open the browser yet.** Wait until you see ALL of the following printed:

```
OK Classifier loaded
OK MediaPipe loaded
 Sign Language Recognition - Web Dashboard
--------------------------------------------------
Open: http://localhost:5000
--------------------------------------------------
 * Running on http://0.0.0.0:5000
 * Running on http://127.0.0.1:5000
```

Only open the browser once you see the `Running on` lines at the bottom. If you open it too early the page may not load correctly.

### Step 7 — Open in Browser

Open your browser and go to:
```
http://localhost:5000
```

### Step 8 — Start the Camera

Click the **Start** button on the page.

> ⚠️ **The camera feed will take 10–30 seconds to appear after clicking Start.** This is normal — MediaPipe is initializing in the background. Do not click Start multiple times. Just wait and the feed will appear on its own.

---

## Using the App

### Signing Letters
- Hold a sign steady in front of your webcam
- After **1 second** of confident detection, the letter is added to your sentence and you'll hear a beep
- Move to a different sign immediately — you do **not** need to remove your hand between letters
- The current detected letter and confidence score are shown on screen in real time

### Controls (buttons in the web UI)

**Start** — Begin camera and detection

**Stop** — Stop the camera

**Space** — Add a space to the sentence

**Delete** — Remove the last character

**Clear** — Clear the entire sentence

**Save** — Save the sentence to a .txt file

### Tips for Best Detection
- Use **good lighting** — avoid shadows on your hand
- Keep your **full hand visible** in the frame
- Stay roughly **40–80 cm** from the camera
- Hold signs **steady** — moving too fast lowers confidence
- The bounding box turns **green** when detection is confident, **red** when it's not

---

## Project Structure

```
Sign-Language-Recognition/
├── server.py               # Flask server + camera loop + inference logic
├── utils.py                # Feature extraction, prediction smoothing, helpers
├── config.py               # All configurable parameters
├── index.html              # Web UI served by Flask
├── model.p                 # Trained RandomForest classifier (28 classes)
├── data.pickle             # Extracted landmark features dataset (backup)
├── train.py                # Script to retrain the model (only if needed)
├── requirements.txt        # Python dependencies
└── hand_landmarker.task    # MediaPipe model (download separately — see setup)
```

---

## Tuning / Configuration

All tunable parameters are at the top of `server.py`:

```python
CONFIDENCE_THRESHOLD = 0.6   # Minimum confidence to accept a prediction (0.0–1.0)
SMOOTHING_WINDOW     = 5     # Frames used for majority voting (higher = smoother)
CONFIRMATION_DELAY   = 1.0   # Seconds to hold a sign before it's committed
```

- If you're getting **too many wrong letters**: increase `CONFIDENCE_THRESHOLD` to `0.7` or `0.8`
- If detection feels **too slow**: reduce `CONFIRMATION_DELAY` to `0.7`
- If letters are **flickering**: increase `SMOOTHING_WINDOW` to `7`

---

## Retraining the Model (Optional)

The trained `model.p` is included and ready to use. You only need to retrain if you want to improve accuracy with your own data.

> ⚠️ You will need to collect your own image dataset to retrain. This takes 1–2 hours.

If you want to retrain:

```bash
python collect_imgs.py    # collect ~100 images per gesture (28 gestures)
python dataset.py         # extract features from images → data.pickle
python train.py           # train RandomForest → model.p
```

---

## Troubleshooting

**"ModuleNotFoundError" when running server.py**
```bash
pip install -r requirements.txt
```

**"hand_landmarker.task not found"**
Download it from the link in Step 1 of setup and place it in the project folder.

**"Cannot open camera"**
- Make sure no other app is using the webcam
- Try changing the camera ID in `server.py`: find `cv2.VideoCapture(0)` and change `0` to `1`

**Hand not being detected**
- Improve lighting
- Make sure your full hand is visible in the frame
- Keep hand centered, not at the edges

**Low accuracy / wrong letters**
- Increase `CONFIDENCE_THRESHOLD` to `0.7` in `server.py`
- Make sure lighting is consistent
- Hold signs more steadily

**No sound on letter detection**
- On Windows this works automatically via `winsound`
- On Linux install `paplay`: `sudo apt install pulseaudio-utils`
- On Mac the beep may not play — this is a known limitation

---

## Tech Stack

- **MediaPipe** — detects 21 hand landmarks per frame
- **scikit-learn (RandomForest)** — predicts which letter is being signed
- **Flask** — serves the web UI and streams the camera feed
- **OpenCV** — handles camera capture and frame processing
- **NumPy** — feature extraction and normalization

---

## License

This project is open source. Feel free to use, modify, and distribute it.
