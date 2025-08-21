# FreeThrowCoach - Basketball free throw coaching with AI vision
import cv2
import numpy as np
import torch
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from typing import Dict, List, Tuple, Optional, Set
import logging
from pathlib import Path
import tempfile
import ffmpeg
from moviepy.editor import VideoFileClip, TextClip, CompositeVideoClip, concatenate_videoclips, ColorClip, clips_array, ImageClip
import os
from tqdm import tqdm
from PIL import Image, ImageDraw, ImageFont
import json
from datetime import datetime
from ultralytics import YOLO
import supervision as sv
from collections import deque
import base64
from io import BytesIO

# API clients for closed-source models
try:
    import openai
except ImportError:
    openai = None
    
try:
    import google.generativeai as genai
except ImportError:
    try:
        import google_generativeai as genai
    except ImportError:
        genai = None
    
try:
    import anthropic
except ImportError:
    anthropic = None

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

logger = logging.getLogger('FreeThrowCoach')


class FreeThrowCoachProcessor:
    """Processes basketball free throw videos with coaching analysis."""
    
    def __init__(self, model_name: str = "qwen-2b", api_key: Optional[str] = None):
        """
        Initialize the free throw coach processor.
        
        Args:
            model_name: Model to use. Options:
                - "qwen-2b": Qwen2-VL 2B (local)
                - "qwen-7b": Qwen2-VL 7B (local)
                - "gpt-4o": OpenAI GPT-4 Vision
                - "gemini-2.0-flash-exp": Google Gemini 2.0 Flash
                - "claude-3-5-sonnet-20241022": Anthropic Claude 3.5 Sonnet
            api_key: API key for closed-source models (optional, can use env vars)
        """
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Enable verbose debug logging
        logger.setLevel(logging.DEBUG)
        
        # Model type detection
        self.is_local_model = model_name.startswith("qwen")
        self.model = None
        self.processor = None
        self.api_client = None
        
        # Initialize based on model type
        if self.is_local_model:
            self._init_local_model(model_name)
        else:
            self._init_api_model(model_name, api_key)
        
        # Load YOLO models (same for all)
        logger.info("Loading YOLO models for object detection and pose estimation...")
        self.yolo_detector = YOLO('yolov8m.pt')  # For basketball detection
        self.pose_detector = YOLO('yolov8m-pose.pt')  # For human pose detection

        # Basketball tracking
        self.basketball_tracker = sv.ByteTrack()
        self.basketball_count = 0
        self.throw_detection_state = {
            'ball_positions': deque(maxlen=30),  # Track last 30 frames (30 seconds at 1 FPS)
            'last_throw_frame': 0,
            'throw_cooldown': 5  # Frames to wait before detecting next throw (5 seconds at 1 FPS)
        }
        
        # Video processing parameters
        self.target_fps = 1  # Downsample to 1 FPS for shot detection
        self.chunk_size = 80  # 80 seconds at 1 fps
        self.frames_per_analysis = 8
        self.max_chunks = 6
        self.shot_detection_frames = 2  # 2 frames for shot detection (2 seconds real-time)
        
        # Shot tracking
        self.shot_count = 0
        self.made_count = 0
        self.missed_count = 0
        self.unknown_count = 0
        
        # Shot state machine
        self.shot_state = {
            'is_in_shot': False,  # Are we currently tracking a shot?
            'consecutive_shot_frames': 0,  # How many consecutive frames with shot detected
            'consecutive_no_shot_frames': 0,  # How many consecutive frames without shot
            'outcomes_this_shot': [],  # A list of all outcomes recorded during the shot
            'shot_start_frame': -1  # When did the current shot start
        }
        
        # Detailed debug logging
        self.debug_log = []
        
        # Coaching prompt for free throw specific advice
        self.coaching_prompt = """You are an expert basketball coach specializing in free throw technique.
        Analyze this free throw video segment and provide specific coaching advice.
        Focus on:
        1. Shooting form and release
        2. Body alignment and balance
        3. Follow-through technique
        4. Consistency and rhythm
        Keep your response concise and practical (max 3 key points).
        Format: Provide direct advice in 2-3 short sentences."""
        
        # Shot detection prompt
        self.shot_detection_prompt = """You are analyzing a basketball free throw video clip.
        Look at these 2 consecutive frames (2 seconds) and determine:
        1. Is a shot being attempted? (YES/NO)
        2. If YES, what is the outcome? (MADE/MISSED/UNKNOWN)
        
        A shot is attempted when the ball leaves the player's hands upward toward the basket.
        A shot is MADE if the ball goes through the hoop.
        A shot is MISSED if the ball clearly misses the hoop.
        A shot is UNKNOWN if you cannot see the outcome in these frames.
        
        Respond ONLY with:
        SHOT: YES/NO
        OUTCOME: MADE/MISSED/UNKNOWN"""
        
        # Keypoint connections for skeleton drawing
        self.skeleton_connections = [
            (5, 6),   # shoulders
            (5, 7),   # left shoulder to elbow
            (7, 9),   # left elbow to wrist
            (6, 8),   # right shoulder to elbow
            (8, 10),  # right elbow to wrist
            (5, 11),  # left shoulder to hip
            (6, 12),  # right shoulder to hip
            (11, 12), # hips
            (11, 13), # left hip to knee
            (13, 15), # left knee to ankle
            (12, 14), # right hip to knee
            (14, 16)  # right knee to ankle
        ]
    
    def _init_local_model(self, model_name: str):
        """Initialize local Qwen model."""
        model_mapping = {
            "qwen-2b": "Qwen/Qwen2-VL-2B-Instruct",
            "qwen-7b": "Qwen/Qwen2-VL-7B-Instruct"
        }
        
        model_path = model_mapping.get(model_name)
        if not model_path:
            raise ValueError(f"Unknown local model: {model_name}")
            
        logger.info(f"Loading Qwen2-VL model: {model_path}")
        
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True
        )
        
        if not torch.cuda.is_available():
            self.model = self.model.to(self.device)
    
    def _init_api_model(self, model_name: str, api_key: Optional[str]):
        """Initialize API-based model."""
        if model_name.startswith("gpt"):
            if openai is None:
                raise ImportError("OpenAI package not installed. Run: pip install openai")
            
            # Get API key from parameter or environment
            key = api_key or os.getenv("OPENAI_API_KEY")
            if not key:
                raise ValueError("OpenAI API key required. Set OPENAI_API_KEY env var or pass api_key parameter.")
            
            self.api_client = openai.OpenAI(api_key=key)
            logger.info(f"Initialized OpenAI client for model: {model_name}")
            
        elif model_name.startswith("gemini"):
            if genai is None:
                raise ImportError("Google GenerativeAI package not installed. Run: pip install google-generativeai")
            
            # Get API key from parameter or environment
            key = api_key or os.getenv("GOOGLE_API_KEY")
            if not key:
                raise ValueError("Google API key required. Set GOOGLE_API_KEY env var or pass api_key parameter.")
            
            genai.configure(api_key=key)
            self.api_client = genai.GenerativeModel(model_name)
            logger.info(f"Initialized Gemini client for model: {model_name}")
            
        elif model_name.startswith("claude"):
            if anthropic is None:
                raise ImportError("Anthropic package not installed. Run: pip install anthropic")
            
            # Get API key from parameter or environment
            key = api_key or os.getenv("ANTHROPIC_API_KEY")
            if not key:
                raise ValueError("Anthropic API key required. Set ANTHROPIC_API_KEY env var or pass api_key parameter.")
            
            self.api_client = anthropic.Anthropic(api_key=key)
            logger.info(f"Initialized Claude client for model: {model_name}")
            
        else:
            raise ValueError(f"Unknown model: {model_name}")
    
    def _encode_image_to_base64(self, image: Image.Image) -> str:
        """Encode PIL image to base64 string."""
        buffered = BytesIO()
        image.save(buffered, format="JPEG")
        return base64.b64encode(buffered.getvalue()).decode('utf-8')
    
    def _call_openai_vision(self, prompt: str, images: List[Image.Image]) -> str:
        """Call OpenAI GPT-4 Vision API."""
        # Prepare image data
        image_contents = []
        for img in images:
            base64_image = self._encode_image_to_base64(img)
            image_contents.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{base64_image}"
                }
            })
        
        # Create message
        messages = [
            {
                "role": "system",
                "content": prompt
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Analyze these frames:"}
                ] + image_contents
            }
        ]
        
        # Call API
        response = self.api_client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=150,
            temperature=0.7
        )
        
        return response.choices[0].message.content
    
    def _call_gemini_vision(self, prompt: str, images: List[Image.Image]) -> str:
        """Call Google Gemini Vision API."""
        # Prepare the prompt with images
        prompt_parts = [prompt, "Analyze these frames:"] + images
        
        # Generate response
        response = self.api_client.generate_content(prompt_parts)
        return response.text
    
    def _call_claude_vision(self, prompt: str, images: List[Image.Image]) -> str:
        """Call Anthropic Claude Vision API."""
        # Prepare image data
        image_contents = []
        for img in images:
            base64_image = self._encode_image_to_base64(img)
            image_contents.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": base64_image
                }
            })
        
        # Create message
        message = self.api_client.messages.create(
            model=self.model_name,
            max_tokens=150,
            temperature=0.7,
            system=prompt,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Analyze these frames:"}
                    ] + image_contents
                }
            ]
        )
        
        return message.content[0].text
    
    def _analyze_with_vision_model(self, prompt: str, images: List[Image.Image]) -> str:
        """Analyze images with the configured vision model."""
        if self.is_local_model:
            # Use local Qwen model
            messages = [
                {
                    "role": "system", 
                    "content": prompt
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Analyze these frames:"},
                    ] + [{"type": "image"} for _ in images]
                }
            ]
            
            # Prepare the input
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(
                text=text,
                images=images,
                return_tensors="pt",
                padding=True
            ).to(self.device)
            
            # Generate response
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=150,
                    temperature=0.7,
                    do_sample=True,
                    top_p=0.9
                )
            
            # Decode the response
            response = self.processor.decode(outputs[0], skip_special_tokens=True)
            
            # Extract the relevant part
            if "Analyze these frames:" in response:
                response = response.split("Analyze these frames:")[-1].strip()
            
            return response
        
        else:
            # Use API model
            if self.model_name.startswith("gpt") or self.model_name == "o4":
                return self._call_openai_vision(prompt, images)
            elif self.model_name.startswith("gemini"):
                return self._call_gemini_vision(prompt, images)
            elif self.model_name.startswith("claude"):
                return self._call_claude_vision(prompt, images)
            else:
                raise ValueError(f"Unknown model type: {self.model_name}")
    
    def detect_shot_with_vision(self, frames: List[np.ndarray]) -> Tuple[bool, str, str]:
        """
        Detect if a shot is attempted and its outcome using vision model.
        
        Args:
            frames: List of 2 consecutive frames (2 seconds at 1 FPS)
            
        Returns:
            Tuple of (shot_detected, outcome, raw_response)
        """
        if len(frames) != self.shot_detection_frames:
            return False, "UNKNOWN", ""
        
        # Convert frames to PIL images
        pil_frames = []
        for frame in frames:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_frames.append(Image.fromarray(frame_rgb))
        
        # Get response from vision model
        response = self._analyze_with_vision_model(self.shot_detection_prompt, pil_frames)
        logger.debug(f"detect_shot_with_vision: response={response.strip()[:200]}")
        
        # Parse the response
        shot_detected = False
        outcome = "UNKNOWN"
        
        # Parse shot detection
        if "SHOT: YES" in response.upper():
            shot_detected = True
            
            # Parse outcome
            if "OUTCOME: MADE" in response.upper():
                outcome = "MADE"
            elif "OUTCOME: MISSED" in response.upper():
                outcome = "MISSED"
            else:
                outcome = "UNKNOWN"
        
        return shot_detected, outcome, response
    
    def update_shot_state(self, shot_detected: bool, outcome: str, frame_number: int, raw_response: str = "") -> bool:
        """
        Update shot state machine and determine if a new shot should be counted.
        
        Args:
            shot_detected: Whether a shot was detected in current analysis
            outcome: Outcome of the shot (MADE/MISSED/UNKNOWN)
            frame_number: Current frame number
            raw_response: Raw response from the vision model for debugging
            
        Returns:
            True if a new shot should be counted
        """
        new_shot_counted = False
        
        # Log current state BEFORE any changes
        log_entry = {
            'frame': frame_number,
            'shot_detected_input': shot_detected,
            'outcome_input': outcome,
            'raw_model_response': raw_response,
            'state_before': self.shot_state.copy()
        }
        
        logger.debug(f"update_shot_state frame={frame_number} shot_detected={shot_detected} outcome={outcome} state={self.shot_state}")
        
        if shot_detected:
            self.shot_state['consecutive_shot_frames'] += 1
            self.shot_state['consecutive_no_shot_frames'] = 0
            
            # Add outcome to the list for this shot
            if outcome != 'UNKNOWN':
                self.shot_state['outcomes_this_shot'].append(outcome)
            
            # Start tracking a new shot after 2 consecutive YES detections (reduces false starts)
            if not self.shot_state['is_in_shot'] and self.shot_state['consecutive_shot_frames'] >= 2:
                self.shot_state['is_in_shot'] = True
                self.shot_state['shot_start_frame'] = frame_number - 1  # first YES was previous frame
                logger.info(f"Shot tracking started at frame {self.shot_state['shot_start_frame']}")
        else:
            self.shot_state['consecutive_no_shot_frames'] += 1
            self.shot_state['consecutive_shot_frames'] = 0
            
            # End shot tracking after 2 consecutive non-detections (more responsive)
            if self.shot_state['is_in_shot'] and self.shot_state['consecutive_no_shot_frames'] >= 2:
                # Shot has ended - determine final outcome and count it
                final_outcome = 'UNKNOWN'
                if 'MADE' in self.shot_state['outcomes_this_shot']:
                    final_outcome = 'MADE'
                elif 'MISSED' in self.shot_state['outcomes_this_shot']:
                    final_outcome = 'MISSED'
                
                self.shot_count += 1
                
                # Update made/missed counts
                if final_outcome in ('MADE', 'UNKNOWN'):
                    self.made_count += 1
                elif final_outcome == 'MISSED':
                    self.missed_count += 1
                
                logger.info(f"Shot ended at frame {frame_number-1}: Final outcome: {final_outcome}")
                logger.info(f"Total shots: {self.shot_count}, Made: {self.made_count}, Missed: {self.missed_count}")
                
                # Reset state
                self.shot_state['is_in_shot'] = False
                self.shot_state['outcomes_this_shot'] = []
                self.shot_state['shot_start_frame'] = -1
                new_shot_counted = True
        
        # Log state AFTER changes and add to main log
        log_entry['state_after'] = self.shot_state.copy()
        self.debug_log.append(log_entry)
        
        return new_shot_counted
    
    def add_pose_overlay(self, frame: np.ndarray) -> np.ndarray:
        """
        Add pose skeleton overlay to frame.
        
        Args:
            frame: Input frame
            
        Returns:
            Frame with pose overlay
        """
        annotated_frame = frame.copy()
        
        # Detect human pose
        pose_results = self.pose_detector(frame)
        
        if len(pose_results[0].keypoints) > 0:
            keypoints = pose_results[0].keypoints.xy[0].cpu().numpy()  # Get first person's keypoints
            
            # Draw skeleton
            for connection in self.skeleton_connections:
                pt1_idx, pt2_idx = connection
                if pt1_idx < len(keypoints) and pt2_idx < len(keypoints):
                    pt1 = keypoints[pt1_idx]
                    pt2 = keypoints[pt2_idx]
                    
                    # Only draw if both points are valid
                    if pt1[0] > 0 and pt1[1] > 0 and pt2[0] > 0 and pt2[1] > 0:
                        cv2.line(annotated_frame, 
                               (int(pt1[0]), int(pt1[1])), 
                               (int(pt2[0]), int(pt2[1])), 
                               (0, 255, 0), 2)  # Green skeleton
            
            # Draw keypoints
            for kp in keypoints:
                if kp[0] > 0 and kp[1] > 0:  # Valid keypoint
                    cv2.circle(annotated_frame, (int(kp[0]), int(kp[1])), 5, (0, 0, 255), -1)  # Red joints
        
        return annotated_frame
    
    def detect_throw(self, ball_positions: deque, current_frame: int) -> bool:
        """
        Detect if a throw has occurred based on ball trajectory.
        
        Args:
            ball_positions: Deque of recent ball positions
            current_frame: Current frame number
            
        Returns:
            True if a throw is detected
        """
        if len(ball_positions) < 2:  # Need at least 2 frames (2 seconds) for trajectory
            return False
        
        # Check if enough frames have passed since last throw
        if current_frame - self.throw_detection_state['last_throw_frame'] < self.throw_detection_state['throw_cooldown']:
            return False
        
        # Get recent positions
        recent_positions = list(ball_positions)[-2:]  # Last 2 frames (2 seconds)
        
        # Calculate vertical movement
        y_positions = [pos[1] for pos in recent_positions if pos is not None]
        if len(y_positions) < 2:  # Need at least 2 positions
            return False
        
        # Detect upward motion
        if len(y_positions) >= 2:
            # Check if ball moved up significantly over the 2-second window
            height_change = y_positions[0] - y_positions[-1]  # Negative means going up
            
            if height_change > 30:  # Significant upward motion (30 pixels)
                self.throw_detection_state['last_throw_frame'] = current_frame
                return True
        
        return False
    
    def process_frame_detections(self, frame: np.ndarray, frame_number: int) -> Tuple[np.ndarray, Dict]:
        """
        Process a single frame for basketball and pose detection.
        
        Args:
            frame: Input frame (BGR)
            frame_number: Current frame number
            
        Returns:
            Annotated frame and detection data
        """
        height, width = frame.shape[:2]
        annotated_frame = frame.copy()
        detection_data = {
            'basketball_detected': False,
            'basketball_position': None,
            'pose_keypoints': None,
            'throw_detected': False
        }
        
        # Detect basketball
        ball_results = self.yolo_detector(frame, classes=[32])  # Basketball class ID is 32
        
        if len(ball_results[0].boxes) > 0:
            # Get basketball detections
            detections = sv.Detections.from_ultralytics(ball_results[0])
            
            # Track basketballs
            detections = self.basketball_tracker.update_with_detections(detections)
            
            if len(detections) > 0:
                # Get the first basketball detection
                box = detections.xyxy[0]
                center_x = int((box[0] + box[2]) / 2)
                center_y = int((box[1] + box[3]) / 2)
                
                detection_data['basketball_detected'] = True
                detection_data['basketball_position'] = (center_x, center_y)
                
                # Update ball positions for throw detection
                self.throw_detection_state['ball_positions'].append((center_x, center_y))
                
                # Draw basketball bounding box
                cv2.rectangle(annotated_frame, 
                            (int(box[0]), int(box[1])), 
                            (int(box[2]), int(box[3])), 
                            (255, 140, 0), 2)  # Orange color for basketball
                
                # Check for throw
                if self.detect_throw(self.throw_detection_state['ball_positions'], frame_number):
                    self.basketball_count += 1
                    detection_data['throw_detected'] = True
        else:
            # No basketball detected
            self.throw_detection_state['ball_positions'].append(None)
        
        # Detect human pose
        pose_results = self.pose_detector(frame)
        
        if len(pose_results[0].keypoints) > 0:
            keypoints = pose_results[0].keypoints.xy[0].cpu().numpy()  # Get first person's keypoints
            detection_data['pose_keypoints'] = keypoints
            
            # Draw skeleton
            for connection in self.skeleton_connections:
                pt1_idx, pt2_idx = connection
                if pt1_idx < len(keypoints) and pt2_idx < len(keypoints):
                    pt1 = keypoints[pt1_idx]
                    pt2 = keypoints[pt2_idx]
                    
                    # Only draw if both points are valid
                    if pt1[0] > 0 and pt1[1] > 0 and pt2[0] > 0 and pt2[1] > 0:
                        cv2.line(annotated_frame, 
                               (int(pt1[0]), int(pt1[1])), 
                               (int(pt2[0]), int(pt2[1])), 
                               (0, 255, 0), 2)  # Green skeleton
            
            # Draw keypoints
            for kp in keypoints:
                if kp[0] > 0 and kp[1] > 0:  # Valid keypoint
                    cv2.circle(annotated_frame, (int(kp[0]), int(kp[1])), 5, (0, 0, 255), -1)  # Red joints
        
        # Draw ball counter
        self.draw_ball_counter(annotated_frame, self.basketball_count)
        
        return annotated_frame, detection_data

    def draw_ball_counter(self, frame: np.ndarray, count: int) -> None:
        """
        Draw the ball counter on the frame.
        
        Args:
            frame: Frame to draw on
            count: Current ball count
        """
        # Create a semi-transparent box for the counter
        overlay = frame.copy()
        cv2.rectangle(overlay, (20, 20), (220, 120), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Draw the counter text
        cv2.putText(frame, f"Shots: {self.shot_count}", (30, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(frame, f"Made: {self.made_count}", (30, 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(frame, f"Missed: {self.missed_count}", (30, 110), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    def draw_ball_counter_hd(self, frame: np.ndarray, shot_count: int, made_count: int, missed_count: int, frame_width: int, frame_height: int) -> None:
        """
        Draw the ball counter on HD frame with scaling.
        
        Args:
            frame: Frame to draw on
            shot_count: Total shots
            made_count: Made shots  
            missed_count: Missed shots
            frame_width: Width of frame for scaling
            frame_height: Height of frame for scaling
        """
        # Scale counter size based on resolution
        scale_factor = min(frame_width / 1920, frame_height / 1080) if frame_width > 640 else 1.0
        
        # Counter box dimensions (scaled)
        box_width = int(220 * scale_factor)
        box_height = int(100 * scale_factor)
        margin = int(20 * scale_factor)
        
        # Create a semi-transparent box for the counter
        overlay = frame.copy()
        cv2.rectangle(overlay, (margin, margin), (margin + box_width, margin + box_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Text properties (scaled)
        font_scale = 0.6 * scale_factor
        thickness = max(1, int(2 * scale_factor))
        
        # Draw the counter text
        cv2.putText(frame, f"Shots: {shot_count}", 
                   (margin + int(10 * scale_factor), margin + int(25 * scale_factor)), 
                   cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)
        cv2.putText(frame, f"Made: {made_count}", 
                   (margin + int(10 * scale_factor), margin + int(50 * scale_factor)), 
                   cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), thickness)
        cv2.putText(frame, f"Missed: {missed_count}", 
                   (margin + int(10 * scale_factor), margin + int(75 * scale_factor)), 
                   cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255), thickness)
    
    def analyze_free_throw_form(self, frames: List[np.ndarray]) -> str:
        """
        Analyze free throw form using AI vision model.
        
        Args:
            frames: List of frames to analyze
            
        Returns:
            Coaching advice text
        """
        # Convert frames to PIL images
        pil_frames = []
        for frame in frames:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_frames.append(Image.fromarray(frame_rgb))
        
        # Get coaching advice from vision model
        advice = self._analyze_with_vision_model(self.coaching_prompt, pil_frames)
        
        # Clean up the response
        advice = advice.replace("Assistant:", "").replace("assistant\n", "").replace("assistant", "").strip()
        
        return advice
    
    def create_instruction_overlay(self, frame_width: int, frame_height: int, instruction_text: str, duration: float) -> VideoFileClip:
        """
        Create bottom instruction overlay.
        
        Args:
            frame_width: Width of the video frame
            frame_height: Height of the video frame
            instruction_text: Text to display
            duration: Duration of the clip
            
        Returns:
            VideoFileClip with instruction overlay
        """
        # Create transparent overlay for bottom text
        overlay_height = 100
        overlay_img = Image.new('RGBA', (frame_width, overlay_height), (0, 0, 0, 180))
        draw = ImageDraw.Draw(overlay_img)
        
        # Load font
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", 20)
        except:
            font = ImageFont.load_default()
        
        # Wrap text
        words = instruction_text.split()
        lines = []
        current_line = ""
        max_width = frame_width - 40  # 20px margin on each side
        
        for word in words:
            test_line = current_line + " " + word if current_line else word
            bbox = draw.textbbox((0, 0), test_line, font=font)
            
            if bbox[2] <= max_width:
                current_line = test_line
            else:
                if current_line:
                    lines.append(current_line)
                current_line = word
        
        if current_line:
            lines.append(current_line)
        
        # Draw centered text
        y_offset = 10
        for line in lines[:3]:  # Max 3 lines
            bbox = draw.textbbox((0, 0), line, font=font)
            text_width = bbox[2] - bbox[0]
            x = (frame_width - text_width) // 2
            draw.text((x, y_offset), line, fill=(255, 255, 255), font=font)
            y_offset += 25
        
        # Convert to numpy array with alpha channel
        overlay_array = np.array(overlay_img)
        
        # Create video clip
        return ImageClip(overlay_array, duration=duration).set_position(('center', frame_height - overlay_height))
    
    def process_video(self, video_path: str) -> Dict:
        """
        Process basketball free throw video with all overlays.
        
        Args:
            video_path: Path to input video
            
        Returns:
            Dictionary with processing results
        """
        logger.info(f"Processing free throw video: {video_path}")
        
        # Reset counters
        self.shot_count = 0
        self.made_count = 0
        self.missed_count = 0
        self.unknown_count = 0
        self.basketball_count = 0  # Keep for compatibility
        self.throw_detection_state = {
            'ball_positions': deque(maxlen=30),
            'last_throw_frame': 0,
            'throw_cooldown': 15
        }
        
        # Reset shot state machine
        self.shot_state = {
            'is_in_shot': False,  # Are we currently tracking a shot?
            'consecutive_shot_frames': 0,  # How many consecutive frames with shot detected
            'consecutive_no_shot_frames': 0,  # How many consecutive frames without shot
            'outcomes_this_shot': [],  # A list of all outcomes recorded during the shot
            'shot_start_frame': -1  # When did the current shot start
        }
        
        # Reset debug log
        self.debug_log = []
        
        with tempfile.TemporaryDirectory() as temp_dir:
            # Step 1: Downsample video to 3 FPS for analysis only
            downsampled_path = os.path.join(temp_dir, "downsampled.mp4")
            logger.info("Downsampling video to 3 FPS for analysis...")
            self.downsample_video(video_path, downsampled_path, self.target_fps)
            
            # Get original video info
            original_cap = cv2.VideoCapture(video_path)
            original_fps = original_cap.get(cv2.CAP_PROP_FPS)
            original_width = int(original_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            original_height = int(original_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            original_total_frames = int(original_cap.get(cv2.CAP_PROP_FRAME_COUNT))
            original_cap.release()
            
            # Get downsampled video info for processing
            cap = cv2.VideoCapture(downsampled_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # Calculate frame mapping from downsampled to original
            frame_ratio = original_fps / fps
            
            # Process video
            logger.info("Processing downsampled video for shot detection...")
            
            # Storage for pose data and shot analysis
            frame_annotations = {}  # frame_number -> pose_keypoints
            frame_counts = {}  # frame_number -> (shots, made, missed, unknown)
            
            # Process frames
            frame_buffer = []  # Buffer for shot detection
            frame_number = 0
            frames_for_coaching = []
            last_analysis_frame = -6  # Track when we last analyzed
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Detect pose and store keypoints
                pose_results = self.pose_detector(frame)
                if len(pose_results[0].keypoints) > 0:
                    keypoints = pose_results[0].keypoints.xy[0].cpu().numpy()
                    frame_annotations[frame_number] = keypoints
                
                # Add frame to buffer
                frame_buffer.append(frame)
                if len(frame_buffer) > 2:
                    frame_buffer.pop(0)  # Keep only last 2 frames
                
                # Analyze for shot detection if we have 2 frames and haven't analyzed recently
                shot_detected = False
                outcome = 'UNKNOWN'
                
                if len(frame_buffer) >= 2 and frame_number - last_analysis_frame >= 1:
                    # Analyze the current 2-frame window (2 seconds)
                    shot_detected, outcome, raw_response = self.detect_shot_with_vision(frame_buffer)
                    logger.debug(f"Frame {frame_number}: shot_detected={shot_detected} outcome={outcome}")
                    last_analysis_frame = frame_number
                    
                    # Update shot state for this frame
                    self.update_shot_state(shot_detected, outcome, frame_number, raw_response)
                else:
                    # No analysis this frame - assume no shot
                    self.update_shot_state(False, 'UNKNOWN', frame_number, "Analysis skipped")
                
                # Store current counts for this frame
                frame_counts[frame_number] = (
                    self.shot_count,
                    self.made_count,
                    self.missed_count,
                    self.unknown_count,
                )
                
                # Collect frames for coaching analysis
                if total_frames > 0 and frame_number % max(1, total_frames // 8) == 0:
                    frames_for_coaching.append(frame)
                
                frame_number += 1
            
            cap.release()
            
            # Handle any shot still in progress at end of video
            if self.shot_state['is_in_shot']:
                # Determine final outcome for the last shot
                final_outcome = 'UNKNOWN'
                if 'MADE' in self.shot_state['outcomes_this_shot']:
                    final_outcome = 'MADE'
                elif 'MISSED' in self.shot_state['outcomes_this_shot']:
                    final_outcome = 'MISSED'
                
                # Force end the current shot
                self.shot_count += 1
                if final_outcome in ('MADE', 'UNKNOWN'):
                    self.made_count += 1
                elif final_outcome == 'MISSED':
                    self.missed_count += 1
                logger.info(f"Final shot ended at video end: {final_outcome}")
            
            # Get AI coaching advice
            logger.info("Analyzing free throw form with AI...")
            coaching_advice = self.analyze_free_throw_form(frames_for_coaching[:8])
            
            # Create the final video with overlays on original quality
            logger.info("Creating final video with overlays on original quality...")
            
            # Open original video for processing
            original_cap = cv2.VideoCapture(video_path)
            
            # Create output video writer with original quality
            temp_annotated_path = os.path.join(temp_dir, "annotated_hq.mp4")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out_writer = cv2.VideoWriter(temp_annotated_path, fourcc, original_fps, (original_width, original_height))
            
            # Process original video and apply annotations
            original_frame_number = 0
            last_known_counts = (0, 0, 0, 0) # (shots, made, missed, unknown)
            
            while True:
                ret, frame = original_cap.read()
                if not ret:
                    break
                
                # Calculate corresponding downsampled frame number
                downsampled_frame = int(original_frame_number / frame_ratio)
                
                # Get the most up-to-date counts for the current frame
                if downsampled_frame in frame_counts:
                    last_known_counts = frame_counts[downsampled_frame]
                
                # Check if this frame is part of the final shot that was counted after the main loop.
                # If so, use the final, correct counts for the overlay.
                if self.shot_state['shot_start_frame'] != -1 and downsampled_frame >= self.shot_state['shot_start_frame']:
                    shots = self.shot_count
                    made = self.made_count
                    missed = self.missed_count
                else:
                    shots, made, missed, _ = last_known_counts

                # Apply pose overlay if we have annotations for this timestamp
                if downsampled_frame in frame_annotations:
                    keypoints = frame_annotations[downsampled_frame]
                    # Scale keypoints to original resolution
                    scale_x = original_width / width
                    scale_y = original_height / height
                    scaled_keypoints = keypoints.copy()
                    scaled_keypoints[:, 0] *= scale_x
                    scaled_keypoints[:, 1] *= scale_y
                    
                    # Draw skeleton on frame
                    for connection in self.skeleton_connections:
                        pt1_idx, pt2_idx = connection
                        if pt1_idx < len(scaled_keypoints) and pt2_idx < len(scaled_keypoints):
                            pt1 = scaled_keypoints[pt1_idx]
                            pt2 = scaled_keypoints[pt2_idx]
                            
                            # Only draw if both points are valid
                            if pt1[0] > 0 and pt1[1] > 0 and pt2[0] > 0 and pt2[1] > 0:
                                cv2.line(frame, 
                                       (int(pt1[0]), int(pt1[1])), 
                                       (int(pt2[0]), int(pt2[1])), 
                                       (0, 255, 0), 3)  # Green skeleton, thicker for HD
                    
                    # Draw keypoints
                    for kp in scaled_keypoints:
                        if kp[0] > 0 and kp[1] > 0:  # Valid keypoint
                            cv2.circle(frame, (int(kp[0]), int(kp[1])), 7, (0, 0, 255), -1)  # Red joints, bigger for HD
                
                # Draw shot counter on frame using the determined counts
                self.draw_ball_counter_hd(frame, shots, made, missed, original_width, original_height)
                
                # Write frame to output
                out_writer.write(frame)
                original_frame_number += 1
            
            original_cap.release()
            out_writer.release()
            
            # Create instruction overlay - COMMENTED OUT FOR NOW
            # instruction_overlay = self.create_instruction_overlay(original_width, original_height, coaching_advice, video_clip.duration)
            
            # Composite the video with instruction overlay - COMMENTED OUT FOR NOW
            # final_video = CompositeVideoClip([video_clip, instruction_overlay])
            
            # For now, just use the annotated video directly
            logger.info("Finalizing video...")
            
            # Load the high quality annotated video
            video_clip = VideoFileClip(temp_annotated_path)
            
            # Save final video
            base_path, _ = os.path.splitext(video_path)
            output_path = f"{base_path}_freethrow_coached.mp4"
            video_clip.write_videofile(
                output_path,
                fps=original_fps,
                codec='libx264',
                audio_codec='aac' if video_clip.audio is not None else None,
                temp_audiofile=os.path.join(temp_dir, 'temp-audio.m4a'),
                remove_temp=True,
                logger=None,
                preset='fast',
                verbose=False
            )
            
            # Clean up
            video_clip.close()
            # instruction_overlay.close()  # COMMENTED OUT
            # final_video.close()  # COMMENTED OUT
            
            # Calculate percentage
            made_percentage = (self.made_count / self.shot_count * 100) if self.shot_count > 0 else 0
            
            # Save detailed debug log to JSON
            base_name = os.path.splitext(os.path.basename(video_path))[0]
            log_filename = f"{base_name}_debug_log.json"
            log_filepath = os.path.join(os.path.dirname(output_path), log_filename)
            with open(log_filepath, 'w') as f:
                json.dump(self.debug_log, f, indent=2)
            logger.info(f"Detailed debug log saved to: {log_filepath}")
            
            # Prepare results
            results = {
                'status': 'success',
                'video_info': {
                    'duration_seconds': original_total_frames / original_fps,
                    'fps': original_fps,
                    'resolution': (original_width, original_height),
                    'total_frames': original_total_frames
                },
                'basketball_stats': {
                    'total_shots': self.shot_count,
                    'shots_made': self.made_count,
                    'shots_missed': self.missed_count,
                    'shooting_percentage': made_percentage,
                    'shots_per_minute': (self.shot_count / (original_total_frames / original_fps)) * 60 if original_total_frames > 0 else 0
                },
                'coaching_advice': coaching_advice,
                'output_video_path': output_path,
                'debug_log_path': log_filepath
            }
            
            logger.info(f"Free throw coaching complete. Output saved to: {output_path}")
            logger.info(f"Shot statistics: {self.shot_count} total, {self.made_count} made, {self.missed_count} missed")
            
            return results

    def downsample_video(self, input_path: str, output_path: str, target_fps: int = 1) -> str:
        """
        Downsample video to target FPS using ffmpeg.
        
        Args:
            input_path: Path to input video
            output_path: Path to output video
            target_fps: Target frames per second (default 1)
            
        Returns:
            Path to downsampled video
        """
        try:
            (
                ffmpeg
                .input(input_path)  # Process the entire video
                .filter('fps', fps=target_fps)
                .output(output_path, video_bitrate='2M')
                .overwrite_output()
                .run(quiet=True)
            )
            logger.info(f"Video downsampled to {target_fps} FPS")
            return output_path
        except Exception as e:
            logger.error(f"Error downsampling video: {e}")
            raise
