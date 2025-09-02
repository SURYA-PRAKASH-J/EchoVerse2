# Install packages
!pip install transformers torch gradio gtts PyPDF2 python-docx pillow speechrecognition edge-tts pydub -q
!apt-get update -qq && apt-get install -y espeak ffmpeg -qq

import gradio as gr, torch, os, tempfile, shutil, asyncio, threading, subprocess
from transformers import AutoTokenizer, AutoModelForCausalLM
from gtts import gTTS
from datetime import datetime
import PyPDF2, docx, speech_recognition as sr
from pathlib import Path
from pydub import AudioSegment

try: import edge_tts; EDGE_AVAILABLE = True
except: EDGE_AVAILABLE = False

class GraniteApp:
    def _init_(self):
        self.history = []
        self.tokenizer = AutoTokenizer.from_pretrained("ibm-granite/granite-3.2-2b-instruct")
        self.model = AutoModelForCausalLM.from_pretrained("ibm-granite/granite-3.2-2b-instruct", torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
        if not self.tokenizer.pad_token: self.tokenizer.pad_token = self.tokenizer.eos_token
        os.makedirs("/tmp/downloads", exist_ok=True)
        
    def generate_text(self, prompt):
        try:
            inputs = self.tokenizer(f"<|system|>\nYou are helpful.\n<|user|>\n{prompt}\n<|assistant|>\n", return_tensors="pt", truncation=True, max_length=512)
            with torch.no_grad():
                outputs = self.model.generate(**inputs, max_new_tokens=256, temperature=0.7, do_sample=True, pad_token_id=self.tokenizer.eos_token_id)
            return self.tokenizer.decode(outputs[0], skip_special_tokens=True).split("<|assistant|>")[-1].strip()
        except Exception as e: return f"Generation error: {e}"
    
    def extract_text(self, file_path):
        try:
            if not file_path or not os.path.exists(file_path): return ""
            ext = Path(file_path).suffix.lower()
            if ext == '.txt': return open(file_path, 'r', encoding='utf-8').read()
            elif ext == '.pdf': return "\n".join([page.extract_text() for page in PyPDF2.PdfReader(file_path).pages])
            elif ext == '.docx': return "\n".join([p.text for p in docx.Document(file_path).paragraphs])
        except Exception as e: return f"File error: {e}"
        return ""
    
    def process_audio(self, audio_file):
        try:
            if not audio_file: return ""
            audio = AudioSegment.from_file(audio_file)
            wav_file = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
            audio.export(wav_file.name, format="wav")
            r = sr.Recognizer()
            with sr.AudioFile(wav_file.name) as source:
                r.adjust_for_ambient_noise(source, duration=0.5)
                return r.recognize_google(r.record(source))
        except Exception as e: return f"Audio error: {e}"
    
    def process_input(self, text, file, audio):
        content = text.strip() if text else (self.extract_text(file.name) if file else (self.process_audio(audio) if audio else ""))
        if not content: return "No input provided", "", "No history"
        if content.startswith("error"): return content, content, self.format_history()
        response = self.generate_text(content)
        self.history.append({'time': datetime.now().strftime("%H:%M"), 'input': content[:50] + "..." if len(content) > 50 else content, 'output': response[:100] + "..." if len(response) > 100 else response})
        return response, content, self.format_history()
    
    def tts_gtts(self, text, lang="en", tone="neutral"):
        try:
            if tone == "suspenseful": text = f"... {text} ..."
            elif tone == "inspiring": text = f"{text}!"
            tts = gTTS(text=text[:800], lang=lang, slow=(tone == "suspenseful"))
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.mp3')
            tts.save(tmp.name)
            return tmp.name
        except Exception as e: print(f"gTTS error: {e}"); return None
    
    def tts_edge(self, text, voice="en-US-AriaNeural", tone="neutral"):
        if not EDGE_AVAILABLE: return None
        try:
            if tone == "suspenseful": text = f'<speak><prosody rate="slow" pitch="-10%">{text}</prosody></speak>'
            elif tone == "inspiring": text = f'<speak><prosody rate="medium" pitch="+5%" volume="loud">{text}</prosody></speak>'
            
            def run_async():
                async def create():
                    tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.mp3')
                    await edge_tts.Communicate(text[:800], voice).save(tmp.name)
                    return tmp.name
                return asyncio.run(create())
            
            result = [None]
            def thread_func(): result[0] = run_async()
            thread = threading.Thread(target=thread_func)
            thread.start(); thread.join()
            return result[0]
        except Exception as e: print(f"Edge error: {e}"); return None
    
    def tts_espeak(self, text, voice="", tone="neutral"):
        try:
            opts = "-v en"
            if tone == "suspenseful": opts += " -p 20 -s 120"
            elif tone == "inspiring": opts += " -p 60 -s 180"
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
            subprocess.run(f'espeak -w {tmp.name} {opts} "{text[:500].replace(chr(34), chr(39))}"', shell=True, check=True)
            return tmp.name if os.path.getsize(tmp.name) > 0 else None
        except: return None
    
    def convert_speech(self, text, style, engine, tone):
        if not text.strip(): return None, None, "No text provided"
        text = text[:1000]
        
        voices = {
            "Google TTS": {"en": "en", "british": "en-uk", "australian": "en-au", "indian": "en-in"},
            "Microsoft Edge": {"Allison": "en-US-AriaNeural", "Michael": "en-US-GuyNeural", "Lisa": "en-US-JennyNeural", "David": "en-US-DavisNeural", "Emma": "en-GB-EmmaNeural"},
            "System espeak": {"Female": "-v en+f3", "Male": "-v en+m3", "Default": "-v en"}
        }
        
        audio = None
        if engine == "Google TTS": audio = self.tts_gtts(text, voices[engine].get(style, "en"), tone)
        elif engine == "Microsoft Edge": audio = self.tts_edge(text, voices[engine].get(style, "en-US-AriaNeural"), tone)
        elif engine == "System espeak": audio = self.tts_espeak(text, voices[engine].get(style, ""), tone)
        
        if not audio: audio = self.tts_gtts(text, "en", tone)  # Fallback
        
        if audio and os.path.exists(audio) and os.path.getsize(audio) > 0:
            download = f"/tmp/downloads/speech_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp3"
            shutil.copy(audio, download)
            return audio, download, f"✅ {engine} - {style} - {tone} tone"
        return None, None, "❌ All TTS failed"
    
    def format_history(self): return "\n\n".join([f"{h['time']}** {h['input']} → {h['output']}" for h in self.history[-5:]]) if self.history else "No history"
    def clear_history(self): self.history.clear(); return "", "History cleared"

app = GraniteApp()

# Working themes with proper CSS injection
def apply_theme(theme):
    themes = {
        "Light": """<style>.gradio-container{background:#fff !important;color:#000 !important}</style>""",
        "Dark": """<style>.gradio-container{background:linear-gradient(135deg,#1a1a2e,#16213e) !important;color:#fff !important}.gr-box{background:rgba(255,255,255,0.1) !important;backdrop-filter:blur(10px) !important}</style>""",
        "Ocean": """<style>.gradio-container{background:linear-gradient(135deg,#1e3c72,#2a5298) !important;color:#fff !important}</style>""",
        "Sunset": """<style>.gradio-container{background:linear-gradient(135deg,#ff6b6b,#ffa726) !important;color:#fff !important}</style>""",
        "Forest": """<style>.gradio-container{background:linear-gradient(135deg,#11998e,#38ef7d) !important;color:#fff !important}</style>"""
    }
    return gr.HTML(themes.get(theme, themes["Light"]))

def update_voices(engine):
    voices = {
        "Google TTS": ["en", "british", "australian", "indian"],
        "Microsoft Edge": ["Allison", "Michael", "Lisa", "David", "Emma"],
        "System espeak": ["Default", "Female", "Male"]
    }
    options = voices.get(engine, ["Default"])
    return gr.Dropdown(choices=options, value=options[0])

# Create interface
with gr.Blocks(title="🎯 Granite AI TTS") as demo:
    theme_css = gr.HTML("""<style>.gradio-container{background:linear-gradient(135deg,#1a1a2e,#16213e);color:#fff}.gr-box{background:rgba(255,255,255,0.1);backdrop-filter:blur(10px)}</style>""")
    
    gr.Markdown("# 🎯 Granite AI Text-to-Speech\n### AI Generation + Multi-Engine Voice Synthesis with Download")
    
    with gr.Row():
        theme_selector = gr.Dropdown(["Light", "Dark", "Ocean", "Sunset", "Forest"], value="Dark", label="🎨 Theme", scale=1)
        status_info = gr.Textbox(value="Ready", label="Status", scale=2, interactive=False)
    
    with gr.Tabs():
        with gr.TabItem("📝 Input & AI Generation"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### Input Options")
                    text_input = gr.Textbox(label="💬 Text Input", placeholder="Type here...", lines=3)
                    file_input = gr.File(label="📁 Upload Document", file_types=['.txt', '.pdf', '.docx'])
                    audio_input = gr.Audio(label="🎤 Record/Upload Audio", sources=["microphone", "upload"])
                    process_btn = gr.Button("🚀 Process Input", variant="primary", size="lg")
                with gr.Column(scale=1):
                    gr.Markdown("### AI Response")
                    ai_output = gr.Textbox(label="🤖 Generated Response", lines=8, interactive=False)
                    input_display = gr.Textbox(label="📝 Processed Input", lines=3, interactive=False)
        
        with gr.TabItem("🔊 Text-to-Speech & Download"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### Voice Settings")
                    tts_text = gr.Textbox(label="Text to Convert", placeholder="Auto-fills from AI response", lines=4)
                    with gr.Row():
                        engine = gr.Dropdown(["Google TTS", "Microsoft Edge", "System espeak"] if EDGE_AVAILABLE else ["Google TTS", "System espeak"], value="Google TTS", label="🎵 Engine")
                        voice = gr.Dropdown(["en"], label="🗣 Voice Style")
                    tone = gr.Dropdown(["neutral", "suspenseful", "inspiring"], value="neutral", label="🎭 Tone")
                    convert_btn = gr.Button("🎯 Convert to Speech", variant="primary", size="lg")
                with gr.Column(scale=1):
                    gr.Markdown("### Audio Output & Download")
                    audio_output = gr.Audio(label="🎵 Generated Speech", show_download_button=True)
                    download_file = gr.File(label="⬇ Download MP3", interactive=False)
                    tts_status = gr.Textbox(label="TTS Status", lines=3, interactive=False)
        
        with gr.TabItem("📚 History"):
            gr.Markdown("### Conversation History")
            history_display = gr.Markdown("No history available")
            with gr.Row():
                refresh_btn = gr.Button("🔄 Refresh", variant="secondary")
                clear_btn = gr.Button("🗑 Clear History", variant="stop")
    
    # Event handlers
    theme_selector.change(apply_theme, theme_selector, theme_css)
    process_btn.click(app.process_input, [text_input, file_input, audio_input], [ai_output, input_display, history_display]).then(lambda x: x, ai_output, tts_text)
    engine.change(update_voices, engine, voice)
    convert_btn.click(app.convert_speech, [tts_text, voice, engine, tone], [audio_output, download_file, tts_status])
    refresh_btn.click(lambda: app.format_history(), outputs=history_display)
    clear_btn.click(app.clear_history, outputs=[tts_status, history_display])

demo.launch(share=True, debug=True, server_name="0.0.0.0", show_error=True)
