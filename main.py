# Install required packages and system dependencies
!pip install transformers torch gradio gtts PyPDF2 python-docx pillow speechrecognition edge-tts -q

# Install system dependencies for audio processing
!apt-get update -qq
!apt-get install -y espeak espeak-data libespeak1 libespeak-dev -qq
!apt-get install -y festival festvox-kallpc16k -qq
!apt-get install -y flite -qq
!apt-get install -y ffmpeg -qq

import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from gtts import gTTS
import io
import base64
import os
import json
import tempfile
from datetime import datetime
import PyPDF2
import docx
from PIL import Image
import speech_recognition as sr
from pathlib import Path
import threading
import queue
import asyncio
import subprocess

# Global flags for TTS engines
PYTTSX3_AVAILABLE = False
EDGE_TTS_AVAILABLE = False

# Check for pyttsx3 availability
try:
    import pyttsx3
    PYTTSX3_AVAILABLE = True
    print("✅ pyttsx3 available")
except Exception as e:
    print(f"⚠ pyttsx3 not available: {e}")

# Check for edge-tts availability  
try:
    import edge_tts
    EDGE_TTS_AVAILABLE = True
    print("✅ edge-tts available")
except Exception as e:
    print(f"⚠ edge-tts not available: {e}")

class GraniteAIApp:
    def _init_(self):
        self.model_name = "ibm-granite/granite-3.2-2b-instruct"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.history = []
        self.available_voices = []
        self.tts_engines = ["Google TTS (gTTS)"]
        
        print("🔄 Initializing Granite AI App...")
        self.init_tts_engines()
        self.load_model()
        
    def init_tts_engines(self):
        """Initialize available TTS engines"""
        print("🔄 Initializing TTS engines...")
        
        # Always available
        self.tts_engines = ["Google TTS (gTTS)", "System TTS (espeak)"]
        
        # Add Edge TTS if available
        if EDGE_TTS_AVAILABLE:
            self.tts_engines.append("Microsoft Edge TTS")
            print("✅ Microsoft Edge TTS added")
            
        # Add pyttsx3 if available
        if PYTTSX3_AVAILABLE:
            try:
                self.tts_engine = pyttsx3.init()
                voices = self.tts_engine.getProperty('voices')
                if voices:
                    for voice in voices:
                        self.available_voices.append({
                            'id': voice.id,
                            'name': voice.name,
                            'gender': 'Female' if 'female' in voice.name.lower() else 'Male'
                        })
                    self.tts_engines.append("System TTS (pyttsx3)")
                    print("✅ pyttsx3 TTS added")
            except Exception as e:
                print(f"⚠ pyttsx3 initialization failed: {e}")
        
        print(f"📋 Available TTS engines: {self.tts_engines}")
        
    def load_model(self):
        """Load the Granite model and tokenizer"""
        print("🔄 Loading Granite model...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            print("✅ Granite model loaded successfully!")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise e
    
    def generate_text(self, prompt, max_length=512, temperature=0.7, top_p=0.9):
        """Generate text using Granite model"""
        try:
            # Format prompt for instruction following
            formatted_prompt = f"<|system|>\nYou are a helpful AI assistant.\n<|user|>\n{prompt}\n<|assistant|>\n"
            
            inputs = self.tokenizer(
                formatted_prompt,
                return_tensors="pt",
                truncation=True,
                max_length=512
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_length,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.1
                )
            
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            # Extract only the assistant's response
            if "<|assistant|>" in generated_text:
                response = generated_text.split("<|assistant|>")[-1].strip()
            else:
                response = generated_text[len(formatted_prompt):].strip()
            
            return response
        except Exception as e:
            return f"Error generating text: {str(e)}"
    
    def extract_text_from_file(self, file_path):
        """Extract text from various file formats"""
        try:
            file_extension = Path(file_path).suffix.lower()
            
            if file_extension == '.txt':
                with open(file_path, 'r', encoding='utf-8') as f:
                    return f.read()
            
            elif file_extension == '.pdf':
                text = ""
                with open(file_path, 'rb') as f:
                    pdf_reader = PyPDF2.PdfReader(f)
                    for page in pdf_reader.pages:
                        text += page.extract_text() + "\n"
                return text
            
            elif file_extension in ['.docx', '.doc']:
                doc = docx.Document(file_path)
                text = ""
                for paragraph in doc.paragraphs:
                    text += paragraph.text + "\n"
                return text
            
            else:
                return "Unsupported file format. Please upload .txt, .pdf, or .docx files."
                
        except Exception as e:
            return f"Error reading file: {str(e)}"
    
    def process_input(self, text_input, file_input, audio_input):
        """Process different types of input"""
        content = ""
        
        # Handle text input
        if text_input and text_input.strip():
            content = text_input.strip()
        
        # Handle file input
        elif file_input is not None:
            content = self.extract_text_from_file(file_input.name)
        
        # Handle audio input (speech recognition)
        elif audio_input is not None:
            try:
                r = sr.Recognizer()
                with sr.AudioFile(audio_input) as source:
                    audio_data = r.record(source)
                    content = r.recognize_google(audio_data)
            except Exception as e:
                content = f"Error processing audio: {str(e)}"
        
        if not content:
            return "Please provide some input (text, file, or audio).", "", ""
        
        # Generate AI response
        ai_response = self.generate_text(content)
        
        # Add to history
        self.history.append({
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'input': content[:100] + "..." if len(content) > 100 else content,
            'output': ai_response
        })
        
        return ai_response, content, self.format_history()
    
    def text_to_speech_gtts(self, text, voice_style="en"):
        """Convert text to speech using gTTS"""
        try:
            # Language mapping for different styles
            lang_map = {
                "en": "en",
                "british": "en-uk", 
                "australian": "en-au",
                "indian": "en-in"
            }
            
            lang = lang_map.get(voice_style, "en")
            tts = gTTS(text=text, lang=lang, slow=False)
            
            # Save to temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as tmp_file:
                tts.save(tmp_file.name)
                return tmp_file.name
                
        except Exception as e:
            print(f"gTTS Error: {e}")
            return None
    
    def text_to_speech_edge(self, text, voice="en-US-AriaNeural"):
        """Convert text to speech using Edge TTS"""
        try:
            if not EDGE_TTS_AVAILABLE:
                return None
            
            async def create_speech():
                communicate = edge_tts.Communicate(text, voice)
                with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as tmp_file:
                    await communicate.save(tmp_file.name)
                    return tmp_file.name
            
            # Run async function
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    # Create new event loop for nested async call
                    import threading
                    result = [None]
                    exception = [None]
                    
                    def run_in_thread():
                        try:
                            new_loop = asyncio.new_event_loop()
                            asyncio.set_event_loop(new_loop)
                            result[0] = new_loop.run_until_complete(create_speech())
                            new_loop.close()
                        except Exception as e:
                            exception[0] = e
                    
                    thread = threading.Thread(target=run_in_thread)
                    thread.start()
                    thread.join()
                    
                    if exception[0]:
                        raise exception[0]
                    return result[0]
                else:
                    return loop.run_until_complete(create_speech())
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                result = loop.run_until_complete(create_speech())
                loop.close()
                return result
                
        except Exception as e:
            print(f"Edge TTS Error: {e}")
            return None
    
    def text_to_speech_espeak(self, text, voice_options=""):
        """Convert text to speech using espeak"""
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                # Escape text properly for shell
                escaped_text = text.replace('"', '\\"').replace('', '\\').replace('$', '\\$')
                cmd = f'espeak -w {tmp_file.name} {voice_options} "{escaped_text}"'
                
                result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
                
                if result.returncode == 0 and os.path.exists(tmp_file.name) and os.path.getsize(tmp_file.name) > 0:
                    return tmp_file.name
                else:
                    print(f"espeak error: {result.stderr}")
                    return None
        except Exception as e:
            print(f"espeak Error: {e}")
            return None
    
    def text_to_speech_pyttsx3(self, text, voice_id=None, rate=200, volume=0.9):
        """Convert text to speech using pyttsx3"""
        try:
            if not PYTTSX3_AVAILABLE:
                return None
                
            engine = pyttsx3.init()
            
            if voice_id and voice_id != "Default":
                engine.setProperty('voice', voice_id)
            
            engine.setProperty('rate', int(rate))
            engine.setProperty('volume', float(volume))
            
            # Save to temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                engine.save_to_file(text, tmp_file.name)
                engine.runAndWait()
                
                if os.path.exists(tmp_file.name) and os.path.getsize(tmp_file.name) > 0:
                    return tmp_file.name
                else:
                    return None
                
        except Exception as e:
            print(f"pyttsx3 Error: {e}")
            return None
    
    def convert_to_speech(self, text, voice_style, voice_engine, speech_rate, volume):
        """Main text-to-speech function"""
        if not text or not text.strip():
            return None, "Please provide text to convert to speech."
        
        # Limit text length to prevent timeouts
        if len(text) > 1000:
            text = text[:1000] + "..."
        
        audio_file = None
        engine_used = voice_engine
        
        try:
            if voice_engine == "Google TTS (gTTS)":
                audio_file = self.text_to_speech_gtts(text, voice_style)
                
            elif voice_engine == "Microsoft Edge TTS" and EDGE_TTS_AVAILABLE:
                voice_map = {
                    "Female (Aria)": "en-US-AriaNeural",
                    "Male (Guy)": "en-US-GuyNeural", 
                    "Female (Jenny)": "en-US-JennyNeural",
                    "Male (Davis)": "en-US-DavisNeural"
                }
                voice = voice_map.get(voice_style, "en-US-AriaNeural")
                audio_file = self.text_to_speech_edge(text, voice)
                
            elif voice_engine == "System TTS (espeak)":
                voice_options = ""
                if voice_style == "Female": 
                    voice_options = "-v en+f3 -s 150"
                elif voice_style == "Male": 
                    voice_options = "-v en+m3 -s 150"
                elif voice_style == "Slow": 
                    voice_options = "-s 120"
                elif voice_style == "Fast": 
                    voice_options = "-s 200"
                else:
                    voice_options = "-s 150"
                    
                audio_file = self.text_to_speech_espeak(text, voice_options)
                
            elif voice_engine == "System TTS (pyttsx3)" and PYTTSX3_AVAILABLE:
                voice_id = voice_style if voice_style != "Default" else None
                audio_file = self.text_to_speech_pyttsx3(text, voice_id, speech_rate, volume)
            
            # Check if audio file was created successfully
            if audio_file and os.path.exists(audio_file) and os.path.getsize(audio_file) > 0:
                return audio_file, f"✅ Speech generated successfully using {engine_used}!\n\n📝 Text: {text[:100]}{'...' if len(text) > 100 else ''}"
            else:
                # Try fallback to Google TTS
                print(f"Primary engine {engine_used} failed, trying Google TTS fallback...")
                audio_file = self.text_to_speech_gtts(text, "en")
                if audio_file and os.path.exists(audio_file):
                    return audio_file, f"✅ Speech generated using Google TTS (fallback)!\n\n⚠ Primary engine ({engine_used}) failed\n📝 Text: {text[:100]}{'...' if len(text) > 100 else ''}"
                
        except Exception as e:
            print(f"Error with {engine_used}: {e}")
            # Final fallback to Google TTS
            try:
                audio_file = self.text_to_speech_gtts(text, "en")
                if audio_file:
                    return audio_file, f"✅ Speech generated using Google TTS (error fallback)!\n\n❌ Error with {engine_used}: {str(e)}"
            except Exception as fallback_error:
                return None, f"❌ All TTS engines failed!\n\nPrimary error: {str(e)}\nFallback error: {str(fallback_error)}"
        
        return None, f"❌ Failed to generate speech with {engine_used}. Please try again or select a different engine."
    
    def get_voice_options(self, engine):
        """Get available voice options based on engine"""
        if engine == "Google TTS (gTTS)":
            return ["en", "british", "australian", "indian"]
        elif engine == "Microsoft Edge TTS":
            return ["Female (Aria)", "Male (Guy)", "Female (Jenny)", "Male (Davis)"]
        elif engine == "System TTS (espeak)":
            return ["Default", "Female", "Male", "Slow", "Fast"]
        elif engine == "System TTS (pyttsx3)" and PYTTSX3_AVAILABLE:
            voice_names = ["Default"] + [voice['id'] for voice in self.available_voices]
            return voice_names[:10]  # Limit to first 10 voices
        else:
            return ["Default"]
    
    def format_history(self):
        """Format history for display"""
        if not self.history:
            return "No history available."
        
        formatted = "## 📚 History\n\n"
        for i, entry in enumerate(reversed(self.history[-10:])):  # Show last 10 entries
            formatted += f"{entry['timestamp']}\n"
            formatted += f"📝 Input: {entry['input']}\n"
            formatted += f"🤖 Output: {entry['output'][:200]}{'...' if len(entry['output']) > 200 else ''}\n"
            formatted += "---\n"
        
        return formatted
    
    def clear_history(self):
        """Clear conversation history"""
        self.history = []
        return "✅ History cleared!", ""

# Initialize the app
print("🚀 Initializing Granite AI Application...")
app = GraniteAIApp()

# Define CSS themes
themes = {
    "Default": "",
    "Dark Mode": """
        .gradio-container {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        }
        .gr-box {
            background: rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.2);
        }
    """,
    "Ocean Blue": """
        .gradio-container {
            background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        }
        .gr-box {
            background: rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(10px);
        }
    """,
    "Sunset": """
        .gradio-container {
            background: linear-gradient(135deg, #ff6b6b 0%, #ffa726 100%);
        }
        .gr-box {
            background: rgba(255, 255, 255, 0.15);
            backdrop-filter: blur(10px);
        }
    """,
    "Forest": """
        .gradio-container {
            background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        }
        .gr-box {
            background: rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(10px);
        }
    """
}

# Update voice options based on engine selection
def update_voice_options(engine):
    options = app.get_voice_options(engine)
    return gr.Dropdown(choices=options, value=options[0] if options else "Default")

# Create Gradio interface
with gr.Blocks(title="🎯 Granite AI Text-to-Speech App", theme=gr.themes.Soft()) as demo:
    
    # Header
    gr.Markdown(f"""
    # 🎯 Granite AI Text-to-Speech Application
    
    ### Powered by IBM Granite 3.2-2B Instruct Model
    
    *Available TTS Engines:* {', '.join(app.tts_engines)}
    
    This application combines AI text generation with advanced text-to-speech capabilities. 
    Upload files, speak, or type your input and get AI-generated responses converted to speech!
    """)
    
    # Theme selector
    with gr.Row():
        theme_dropdown = gr.Dropdown(
            choices=list(themes.keys()),
            value="Default",
            label="🎨 Select Theme",
            scale=1
        )
    
    with gr.Tabs():
        
        # Tab 1: Input Processing
        with gr.TabItem("📝 Input & Generation"):
            with gr.Row():
                with gr.Column(scale=2):
                    gr.Markdown("### 📥 Input Options")
                    
                    text_input = gr.Textbox(
                        label="💬 Text Input",
                        placeholder="Enter your text here or use file/audio input below...",
                        lines=4
                    )
                    
                    with gr.Row():
                        file_input = gr.File(
                            label="📁 Upload Document",
                            file_types=['.txt', '.pdf', '.docx'],
                            type="filepath"
                        )
                        
                        audio_input = gr.Audio(
                            label="🎤 Audio Input",
                            type="filepath"
                        )
                    
                    process_btn = gr.Button("🚀 Process Input", variant="primary", size="lg")
                
                with gr.Column(scale=2):
                    gr.Markdown("### 🤖 AI Response")
                    
                    ai_output = gr.Textbox(
                        label="Generated Response",
                        lines=8,
                        interactive=False
                    )
                    
                    input_display = gr.Textbox(
                        label="Processed Input",
                        lines=3,
                        interactive=False
                    )
        
        # Tab 2: Text-to-Speech
        with gr.TabItem("🔊 Text-to-Speech"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 🎙 Speech Settings")
                    
                    tts_text = gr.Textbox(
                        label="Text to Convert",
                        placeholder="Enter text or it will auto-populate from AI response...",
                        lines=6
                    )
                    
                    voice_engine = gr.Dropdown(
                        choices=app.tts_engines,
                        value=app.tts_engines[0],
                        label="🎵 TTS Engine"
                    )
                    
                    voice_style = gr.Dropdown(
                        choices=app.get_voice_options(app.tts_engines[0]),
                        value=app.get_voice_options(app.tts_engines[0])[0],
                        label="🗣 Voice Style"
                    )
                    
                    speech_rate = gr.Slider(
                        minimum=50,
                        maximum=300,
                        value=200,
                        label="⚡ Speech Rate",
                        visible=False
                    )
                    
                    volume = gr.Slider(
                        minimum=0.1,
                        maximum=1.0,
                        value=0.9,
                        label="🔊 Volume",
                        visible=False
                    )
                    
                    convert_btn = gr.Button("🎯 Convert to Speech", variant="primary", size="lg")
                
                with gr.Column(scale=1):
                    gr.Markdown("### 🎵 Audio Output")
                    
                    audio_output = gr.Audio(
                        label="Generated Speech",
                        type="filepath"
                    )
                    
                    tts_status = gr.Textbox(
                        label="Status",
                        lines=4,
                        interactive=False
                    )
        
        # Tab 3: History
        with gr.TabItem("📚 History"):
            with gr.Column():
                gr.Markdown("### 📋 Conversation History")
                
                history_display = gr.Markdown("No history available.")
                
                with gr.Row():
                    refresh_history_btn = gr.Button("🔄 Refresh History", variant="secondary")
                    clear_history_btn = gr.Button("🗑 Clear History", variant="stop")
    
    # Event handlers
    process_btn.click(
        fn=app.process_input,
        inputs=[text_input, file_input, audio_input],
        outputs=[ai_output, input_display, history_display]
    ).then(
        lambda x: x,  # Pass AI output to TTS text
        inputs=[ai_output],
        outputs=[tts_text]
    )
    
    voice_engine.change(
        fn=update_voice_options,
        inputs=[voice_engine],
        outputs=[voice_style]
    ).then(
        lambda engine: [
            gr.update(visible=(engine in ["System TTS (pyttsx3)"])),
            gr.update(visible=(engine in ["System TTS (pyttsx3)"]))
        ],
        inputs=[voice_engine],
        outputs=[speech_rate, volume]
    )
    
    convert_btn.click(
        fn=app.convert_to_speech,
        inputs=[tts_text, voice_style, voice_engine, speech_rate, volume],
        outputs=[audio_output, tts_status]
    )
    
    refresh_history_btn.click(
        fn=lambda: app.format_history(),
        outputs=[history_display]
    )
    
    clear_history_btn.click(
        fn=app.clear_history,
        outputs=[tts_status, history_display]
    )

# Launch the application
if _name_ == "_main_":
    print("🚀 Launching Granite AI Text-to-Speech Application...")
    print("📱 The app will be available at the provided URL")
    print("🎯 Features: Multi-input processing, AI text generation, TTS with voice options, history tracking")
    
    demo.launch(
        share=True,
        debug=True,
        server_name="0.0.0.0",
        server_port=7860,
        show_error=True
    )