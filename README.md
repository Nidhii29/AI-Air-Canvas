# AI Air-Canvas & Interactive Presentation Controller

A real-time computer vision air-drawing, laser pointer, and PDF annotation tool built with **Python**, **OpenCV**, **MediaPipe Hands**, and **PyMuPDF**.

### Key Features
* **Gesture Control & Smoothing:** Uses speed-adaptive landmark smoothing and gesture debouncing for laser pointing, air-drawing, erasing, pinch-to-click HUD buttons, two-hand pinch-to-zoom (up to 8x), and open-palm slide swiping.
* **Smart Shape & Text Snapping:** Automatically turns rough freehand sketches into clean lines, rectangles, triangles, circles, or ellipses, and snaps highlights/underlines directly onto PDF text lines.
* **PDF & Slide Annotation:** Opens multi-page PDFs or image decks with in-app text search, sticky notes, undo/redo history, and annotated PDF export.

### Gesture Controls
* **Index finger up:** Laser pointer (with optional OS mouse cursor tracking)
* **Index + Middle up:** Air-draw / highlight / underline (hold still ~0.7s to snap to clean shapes)
* **Index + Middle + Ring up:** Eraser (also removes sticky notes)
* **Thumb + Index pinch:** Click toolbar buttons, drag sliders, or pan when zoomed
* **Both hands, index only:** Two-hand pinch-to-zoom and pan
* **Open palm swipe left / right:** Previous / next PDF page or slide
* **Open palm held 4s / Fist held 3s:** Save screenshot / Clear current page

### Tech Stack
* Python, OpenCV, MediaPipe Hands, NumPy, PyMuPDF, PyAutoGUI, Pillow

### How to Run
1. Clone the repository:
   git clone https://github.com/Nidhii29/AI-Air-Canvas.git
   cd AI-Air-Canvas

2. Install dependencies:
   pip install opencv-python mediapipe numpy pyautogui pymupdf Pillow

3. Start the app:
   python air_canvas.py --camera-only
   python air_canvas.py --doc slides.pdf
