#!/usr/bin/env python3
"""
Gradio Demo Interface for FreeThrowCoach
"""
import os
from pathlib import Path

# Create a local temporary directory for Gradio before importing it
repo_root = Path(__file__).parent
temp_dir = repo_root / "tmp_gradio"
temp_dir.mkdir(exist_ok=True)
os.environ['GRADIO_TEMP_DIR'] = str(temp_dir)


import gradio as gr
import logging
from free_throw_coach import FreeThrowCoachProcessor
import tempfile
import shutil

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

# Initialize the coach processor (will be loaded when needed)
coach_processor = None
current_model = None

def load_processor(model_name: str):
    """Load the processor if not already loaded or if model changed."""
    global coach_processor, current_model
    
    if coach_processor is None or current_model != model_name:
        gr.Info(f"Loading AI model... This may take a moment.")
        
        try:
            coach_processor = FreeThrowCoachProcessor(model_name=model_name)
            current_model = model_name
        except Exception as e:
            error_msg = str(e)
            if "API key" in error_msg:
                gr.Error(f"API key required. Please set the appropriate environment variable.")
            else:
                gr.Error(f"Failed to load AI model.")
            raise
            
    return coach_processor

def process_video(video_path, model_name="qwen-2b", progress=gr.Progress()):
    """
    Process the uploaded video with FreeThrowCoach.
    
    Args:
        video_path: Path to the uploaded video
        model_name: Model to use for analysis (default: qwen-2b for local processing)
        progress: Gradio progress tracker
        
    Returns:
        Tuple of (output_video_path, stats_html)
    """
    if video_path is None:
        return None, "Please upload a video first!", None, None
    
    try:
        # Update progress
        progress(0.1, desc="Loading AI models...")
        
        # Load processor with selected model
        coach = load_processor(model_name)
        
        # Create a temporary copy of the input video with a proper extension
        video_ext = os.path.splitext(video_path)[1]
        if not video_ext:
            video_ext = '.mp4'
        
        with tempfile.NamedTemporaryFile(suffix=video_ext, delete=False) as tmp_input:
            shutil.copy2(video_path, tmp_input.name)
            temp_input_path = tmp_input.name
        
        # Update progress
        progress(0.3, desc="Processing video... This may take a few minutes.")
        
        # Process the video
        results = coach.process_video(temp_input_path)
        
        # Clean up temporary input
        os.unlink(temp_input_path)
        
        if results['status'] != 'success':
            return None, "❌ Processing failed!", None, None
        
        # Update progress
        progress(0.9, desc="Preparing results...")
        
        # Format statistics
        stats_html = f"""
        <div style="padding: 20px; background-color: #f0f0f0; border-radius: 10px;">
            <h3>📊 Video Statistics</h3>
            <ul style="list-style-type: none; padding-left: 0;">
                <li>⏱️ <b>Duration:</b> {results['video_info']['duration_seconds']:.1f} seconds</li>
                <li>📐 <b>Resolution:</b> {results['video_info']['resolution'][0]}x{results['video_info']['resolution'][1]}</li>
                <li>🎬 <b>FPS:</b> {results['video_info']['fps']:.1f}</li>
            </ul>
            
            <h3>🏀 Basketball Statistics</h3>
            <ul style="list-style-type: none; padding-left: 0;">
                <li>🎯 <b>Total Shots:</b> {results['basketball_stats']['total_shots']}</li>
                <li>✅ <b>Shots Made:</b> {results['basketball_stats'].get('shots_made', 0)}</li>
                <li>❌ <b>Shots Missed:</b> {results['basketball_stats'].get('shots_missed', 0)}</li>
                <li>📈 <b>Shooting %:</b> {results['basketball_stats'].get('shooting_percentage', 0):.1f}%</li>
                <li>⚡ <b>Shots per Minute:</b> {results['basketball_stats']['shots_per_minute']:.1f}</li>
            </ul>
        </div>
        """
        
        # Format coaching advice
        coaching_html = f"""
        <div style="padding: 20px; background-color: #e8f4f8; border-radius: 10px;">
            <h3>💪 AI Coaching Advice</h3>
            <p style="font-size: 16px; line-height: 1.6;">{results['coaching_advice']}</p>
        </div>
        """
        
        # Update progress
        progress(1.0, desc="Complete!")
        
        return results['output_video_path'], stats_html, coaching_html, results['debug_log_path']
        
    except Exception as e:
        logging.error(f"Error processing video: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, f"❌ Error: {str(e)}", None, None

# Create the Gradio interface
with gr.Blocks(title="FreeThrowCoach - AI Basketball Training Assistant") as demo:
    gr.Markdown("""
    # 🏀 FreeThrowCoach - Basketball Shot Counter
    
    Upload a basketball free throw video to get:
    - **Automatic shot counting** with made/missed tracking
    - **Human pose detection** with skeleton overlay
    - **Shot statistics** for your practice session
    """)
    
    with gr.Row():
        with gr.Column():
            # Input section
            gr.Markdown("### 📹 Upload Your Video")
            input_video = gr.Video(
                label="Input Video",
                show_label=True,
                height=400
            )
            
            model_dropdown = gr.Dropdown(
                choices=[
                    ("Qwen2-VL 2B (Local, Fast)", "qwen-2b"),
                    ("Qwen2-VL 7B (Local, Accurate)", "qwen-7b"),
                    ("GPT-4 Vision (API Key Required)", "gpt-4o"),
                    ("Gemini 2.0 Flash (API Key Required)", "gemini-2.0-flash-exp"),
                    ("Claude 3.5 Sonnet (API Key Required)", "claude-3-5-sonnet-20241022"),
                ],
                value="qwen-2b",
                label="Select AI Model",
                info="Local models work without API keys"
            )
            
            process_btn = gr.Button(
                "🚀 Analyze Free Throws",
                variant="primary",
                size="lg"
            )
            
            gr.Markdown("""
            **Tips for best results:**
            - Use good lighting
            - Keep the full body in frame
            - Film from the side or at an angle
            - Videos under 30 seconds work best
            
            **Note:** API keys required for non-local models. See .env.example file.
            """)
        
        with gr.Column():
            # Output section
            gr.Markdown("### 🎯 Analysis Results")
            output_video = gr.Video(
                label="Processed Video",
                show_label=True,
                height=400
            )
            
            # Statistics display
            stats_display = gr.HTML(
                label="Statistics",
                value="<p style='text-align: center; color: gray;'>Results will appear here after processing</p>"
            )
            
            # Coaching advice display
            coaching_display = gr.HTML(label="Coaching Advice")
            
            # Debug log download
            debug_log_file = gr.File(label="Download Debug Log")
            
    # Footer
    gr.Markdown("""
    ---
    ### Features Implemented:
    - ✅ **Shot Counter** (top-left) - Automatically counts made/missed shots
    - ✅ **Pose Skeleton** (on person) - 17-point body tracking
    - ✅ **Shot Detection** - AI-powered shot detection with temporal tracking
    
    Powered by YOLOv8 for detection and advanced AI vision for shot analysis.
    """)
    
    # Connect the processing function
    process_btn.click(
        fn=process_video,
        inputs=[input_video, model_dropdown],
        outputs=[output_video, stats_display, coaching_display, debug_log_file]
    )

# Launch the demo
if __name__ == "__main__":
    
    print("Starting Coach4FreeThrow Gradio Demo...")
    print("AI-powered basketball coaching analysis")
    print("\nNote: API key configuration may be required.")
    
    # Check for port configuration
    port = int(os.environ.get('GRADIO_SERVER_PORT', 0))  # 0 means auto-select
    
    if port == 0:
        print("Auto-selecting available port...")
        demo.queue().launch(
            server_name="0.0.0.0",  # Allow external access
            share=True,  # Set to True to create a public link
            show_error=True
        )
    else:
        print(f"Using port {port}...")
        demo.queue().launch(
            server_name="0.0.0.0",  # Allow external access
            server_port=port,
            share=True,  # Set to True to create a public link
            show_error=True
        ) 