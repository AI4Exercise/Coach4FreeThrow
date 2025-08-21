# Coach4FreeThrow 🏀

An open-source multimodal AI system for basketball free throw analysis and coaching. This tool uses computer vision and AI to automatically track shots, detect human pose, and provide personalized coaching feedback. 

## Features Implemented ✅

1) **Functionality 1: Ball Counting**
   - Automatically counts basketball shots/throws
   - Displays a nice counter box at the top left of the video
   - Uses YOLO object detection to track the basketball
   - Detects throws based on ball trajectory analysis

2) **Functionality 2: Coaching Instructions**
   - AI-powered coaching advice displayed at the bottom of the video
   - Supports multiple vision language models:
     - **Local Models** (no API key required):
       - Qwen2-VL 2B (fast, lightweight)
       - Qwen2-VL 7B (more accurate, requires more GPU memory)
     - **API Models** (requires API keys):
       - OpenAI GPT-4 Vision
       - Google Gemini 2.0 Flash
       - Anthropic Claude 3.5 Sonnet
   - Provides specific, actionable feedback on technique

3) **Functionality 3: Human Keypoints Detection**
   - Real-time pose estimation overlay on the video
   - Displays skeleton visualization with joints and connections
   - Uses YOLO-Pose for accurate human pose detection

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/Coach4FreeThrow.git
cd Coach4FreeThrow
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. (Optional) Set up API keys for closed-source models:
```bash
# Copy the example environment file
cp .env.example .env

# Edit .env and add your API keys:
# - OPENAI_API_KEY for GPT-4 Vision
# - GOOGLE_API_KEY for Gemini
# - ANTHROPIC_API_KEY for Claude
```

4. Download YOLO models (will auto-download on first run):
   - YOLOv8m for basketball detection
   - YOLOv8m-pose for human pose estimation

## Usage

### Basic Usage with Local Model
```bash
# Using default Qwen2-VL 2B model (no API key needed)
python free_throw_coach.py
```

### Using Different Models
```python
from free_throw_coach import FreeThrowCoachProcessor

# Local models (no API key required)
coach = FreeThrowCoachProcessor(model_name="qwen-2b")  # Fast, lightweight
coach = FreeThrowCoachProcessor(model_name="qwen-7b")  # More accurate

# API models (requires API keys in environment)
coach = FreeThrowCoachProcessor(model_name="gpt-4o")  # OpenAI GPT-4 Vision
coach = FreeThrowCoachProcessor(model_name="gemini-2.0-flash-exp")  # Google Gemini
coach = FreeThrowCoachProcessor(model_name="claude-3-5-sonnet-20241022")  # Anthropic Claude

# Process a video
results = coach.process_video("your_basketball_video.mp4")
```

### Process Your Own Video
```bash
python example_usage.py your_basketball_video.mp4
```

### Example Output
The processed video will include:
- **Top Left**: Shot counter showing "Shots: X"
- **Bottom**: AI coaching advice overlay
- **On Person**: Green skeleton overlay showing body keypoints
- **On Basketball**: Orange bounding box tracking

## How It Works

1. **Basketball Detection & Tracking**
   - Uses YOLO to detect basketballs in each frame
   - ByteTrack algorithm for consistent tracking across frames
   - Analyzes trajectory to detect when a shot is made

2. **Pose Estimation**
   - Detects 17 key body points (shoulders, elbows, wrists, hips, knees, ankles)
   - Draws skeleton connections for form visualization
   - Helps visualize body alignment and shooting mechanics

3. **AI Coaching Analysis**
   - Samples frames throughout the video
   - Uses selected vision-language model to analyze shooting technique
   - Generates personalized coaching advice based on:
     - Shooting form and release
     - Body alignment and balance
     - Follow-through technique
     - Consistency and rhythm

## Requirements

- Python 3.8+
- CUDA-capable GPU (recommended) or CPU
- FFmpeg installed on system
- At least 8GB RAM (16GB recommended for 7B model)
- API keys for closed-source models (optional)

## Models Comparison

| Model | Type | Speed | Accuracy | Requirements |
|-------|------|-------|----------|--------------|
| Qwen2-VL 2B | Local | Fast | Good | 4GB GPU RAM |
| Qwen2-VL 7B | Local | Medium | Better | 16GB GPU RAM |
| GPT-4 Vision | API | Fast | Excellent | OpenAI API key |
| Gemini 2.0 | API | Fast | Excellent | Google API key |
| Claude 3.5 | API | Fast | Excellent | Anthropic API key |

## Output

The script generates a new video file with suffix `_freethrow_coached.mp4` containing all the overlays and coaching elements.

## Gradio Web Interface 🌐

For an easy-to-use web interface, run the Gradio demo:

```bash
python gradio_demo.py
```

This will start a web server at `http://localhost:7860` where you can:
- Upload videos through a web browser
- Select from different AI models
- See real-time processing progress
- View results with statistics and coaching advice
- Download the processed video

### Gradio Features:
- 📹 Drag-and-drop video upload
- 🤖 Model selection dropdown
- ⚡ Real-time processing status
- 📊 Interactive results display
- 💾 One-click download of processed video
- 🎯 Shot statistics and AI coaching advice

To make the interface accessible from other devices on your network, the demo runs on `0.0.0.0:7860`.

## API Keys Setup

For closed-source models, you need to set up API keys:

1. **OpenAI (GPT-4 Vision)**:
   - Get your key from: https://platform.openai.com/api-keys
   - Set environment variable: `export OPENAI_API_KEY=your-key`

2. **Google (Gemini)**:
   - Get your key from: https://makersuite.google.com/app/apikey
   - Set environment variable: `export GOOGLE_API_KEY=your-key`

3. **Anthropic (Claude)**:
   - Get your key from: https://console.anthropic.com/account/keys
   - Set environment variable: `export ANTHROPIC_API_KEY=your-key`

Or add them to a `.env` file in the project directory (see `.env.example`).