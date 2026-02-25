# TTS Batch - Kokoro Text-to-Speech Batch Processor

Batch process text files into high-quality speech using the Kokoro TTS model with GPU acceleration support.

## Features

- 🚀 GPU acceleration (NVIDIA CUDA, AMD ROCm, Apple MPS)
- 📝 Batch processing of multiple text files
- 🎵 Direct MP3 output with high quality encoding
- 🔧 Automatic text preprocessing (scene markers, emphasis removal)
- 📊 Real-time progress tracking with chunk information
- 🧹 Automatic cleanup of temporary files

## Prerequisites

- **Python 3.9-3.12** (PyTorch currently supports up to 3.12, not 3.13+)
- **uv** - Fast Python package installer
- **ffmpeg** - For audio concatenation and MP3 encoding

### Installing Prerequisites

#### Install uv

**Linux/macOS:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**Or with package managers:**
```bash
# Windows with Scoop
scoop install uv

# macOS with Homebrew
brew install uv
```

#### Install ffmpeg

**Ubuntu/Debian:**
```bash
sudo apt-get install ffmpeg
```

**Fedora:**
```bash
sudo dnf install ffmpeg
```

**Windows with Scoop:**
```bash
scoop install ffmpeg
```

**macOS:**
```bash
brew install ffmpeg
```

## Installation

### From Source Package

1. **Extract the package:**
```bash
tar -xzf tts-batch-0.1.0.tar.gz
cd tts-batch-0.1.0
```

2. **Create a virtual environment:**
```bash
uv venv --python 3.12
source .venv/bin/activate  # Linux/macOS
# or
source .venv/Scripts/activate  # Windows Git Bash
```

3. **Install the package:**
```bash
uv pip install -e .
```

4. **Install PyTorch with GPU support:**

**NVIDIA GPU (CUDA):**
```bash
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**AMD GPU (ROCm) - Linux:**
```bash
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.2
```

**AMD GPU (ROCm) - Windows (Python 3.12 only):**
```bash
uv pip install --no-cache-dir \
  https://repo.radeon.com/rocm/windows/rocm-rel-7.1.1/torch-2.9.0+rocmsdk20251116-cp312-cp312-win_amd64.whl \
  https://repo.radeon.com/rocm/windows/rocm-rel-7.1.1/torchaudio-2.9.0+rocmsdk20251116-cp312-cp312-win_amd64.whl \
  https://repo.radeon.com/rocm/windows/rocm-rel-7.1.1/torchvision-0.24.0+rocmsdk20251116-cp312-cp312-win_amd64.whl
```

**Apple Silicon (MPS already included in base torch):**
```bash
# Already included with the base installation
```

5. **Verify GPU detection:**
```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Usage

### Basic Usage

**Process all .txt files in current directory:**
```bash
tts-batch
```

**Process specific files:**
```bash
tts-batch file1.txt file2.txt
```

**Use a different voice:**
```bash
tts-batch --voice af_bella
```

**Run as a module:**
```bash
python -m tts_batch
```

### Available Voices

American English voices include:
- `af_heart` - Female (default)
- `af_bella` - Female
- `af_sarah` - Female
- `af_nicole` - Female
- `am_adam` - Male
- `am_michael` - Male

British English voices:
- `bf_emma` - Female
- `bm_george` - Male
- `bm_lewis` - Male

To see all available voices:
```bash
python -c "from kokoro import KPipeline; p = KPipeline('a'); print([v for v in dir(p) if v.startswith('af_') or v.startswith('am_')])"
```

## Text Processing

The script automatically:
- Replaces `- o -` scene markers with paragraph breaks
- Removes `*` emphasis markers
- Saves processed text to `.log` files for reference

## Output

For each input file `example.txt`, the script creates:
- `example.log` - Processed text for reference
- `example-chunks/` - Temporary directory with WAV chunks (auto-deleted on success)
- `example.mp3` - Final high-quality MP3 audio (192 kbps VBR)

## Performance Notes

### GPU vs CPU Performance

- **NVIDIA GPU (CUDA):** ~8-10x faster than CPU
- **AMD GPU (ROCm):** ~6-8x faster than CPU  
- **Apple MPS:** ~4-6x faster than CPU
- **CPU only:** Still functional (~3-5 seconds per chunk)

### ROCm on Windows

AMD ROCm support on Windows is now available as a preview for:
- Radeon RX 7000 and 9000 series GPUs
- Select Ryzen AI 300 and AI Max APUs

For full compatibility, check: https://rocm.docs.amd.com/projects/radeon-ryzen/

## Troubleshooting

### Python Version Error
```
ERROR: No solution found... Python ABI tags: cp39, cp310, cp311, cp312
```
**Solution:** You're using Python 3.13+. Install Python 3.12:
```bash
uv venv --python 3.12
```

### GPU Not Detected
```
⚠ No GPU detected, using CPU
```
**Solutions:**
- **NVIDIA:** Install CUDA-capable PyTorch (see installation section)
- **AMD:** Install ROCm PyTorch (see installation section)
- **Check drivers:** Ensure GPU drivers are installed and up to date
- **Verify:** Run `python -c "import torch; print(torch.cuda.is_available())"`

### FFmpeg Not Found
```
Error running ffmpeg: [Errno 2] No such file or directory: 'ffmpeg'
```
**Solution:** Install ffmpeg (see Prerequisites section)

### Import Error: kokoro
```
ModuleNotFoundError: No module named 'kokoro'
```
**Solution:** Make sure virtual environment is activated:
```bash
source .venv/bin/activate  # Linux/macOS
source .venv/Scripts/activate  # Windows Git Bash
```

### Model Download Issues
```
WARNING: Defaulting repo_id to hexgrad/Kokoro-82M
```
This is normal on first run. The model (327MB) will be downloaded and cached.

## Technical Details

- **Model:** Kokoro-82M (82 million parameters)
- **Sample Rate:** 24 kHz
- **Output Format:** MP3, 192 kbps VBR (high quality)
- **Architecture:** StyleTTS 2 + ISTFTNet vocoder
- **License:** Apache 2.0

## Development

To contribute or modify:

1. Clone/extract the source
2. Install in editable mode: `uv pip install -e .`
3. Make your changes
4. Test: `python -m tts_batch`

## Credits

- Kokoro TTS model by [hexgrad](https://huggingface.co/hexgrad/Kokoro-82M)
- Built with PyTorch and the kokoro Python library

## License

This script is provided as-is for personal use. The Kokoro model is licensed under Apache 2.0.
