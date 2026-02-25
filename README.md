# TTS Batch - Kokoro Text-to-Speech Batch Processor

Batch process text files into high-quality speech using the Kokoro TTS model with GPU acceleration, resume capability, and progress tracking.

## Features

- 🚀 GPU acceleration (NVIDIA CUDA, AMD ROCm, Apple MPS)
- 📝 Batch processing of multiple text files
- 🎵 Direct MP3 output with high quality encoding
- 🔧 Automatic text preprocessing (markdown stripping, scene markers)
- 📊 Real-time progress bar with ETA
- 💾 **Resume capability** - automatically resume interrupted jobs
- 🔒 **Atomic operations** - crash-safe chunk writing
- 🔄 **Auto-regeneration** - detects source file changes
- 📋 **Clean logging** - detailed logs saved to chunk directories
- ✅ **Validation mode** - verify chunk integrity
- 🧹 Automatic cleanup of temporary files

## Prerequisites

- **Python 3.10-3.12** (PyTorch doesn't support 3.13+)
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

**Apple Silicon (MPS):**
```bash
# MPS support is included with base PyTorch installation
```

5. **Verify GPU detection:**
```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

6. **Add system-wide alias (optional but recommended):**
```bash
echo "alias tts-batch='$HOME/tts-batch/.venv/bin/tts-batch'" >> ~/.bashrc
source ~/.bashrc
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
tts-batch --voice af_bella input.txt
```

**Disable text normalization:**
```bash
tts-batch --no-normalize input.txt
```

**Run as a module:**
```bash
python -m tts_batch
```

### Advanced Options

**Resume capability (automatic by default):**
```bash
# If interrupted (Ctrl+C), just run again - it resumes automatically
tts-batch input.txt
```

**Force regenerate all chunks:**
```bash
tts-batch --force input.txt
```

**Validate existing chunks:**
```bash
tts-batch --validate input.txt
```

**Quiet mode (minimal output):**
```bash
tts-batch -q input.txt
```

**Verbose mode (detailed console output):**
```bash
tts-batch -v input.txt
```

### Available Voices

**American English:**
- `af_heart` - Female (default)
- `af_bella` - Female
- `af_sarah` - Female
- `af_nicole` - Female
- `am_adam` - Male
- `am_michael` - Male

**British English:**
- `bf_emma` - Female
- `bm_george` - Male
- `bm_lewis` - Male

To see all available voices:
```bash
python -c "from kokoro import KPipeline; p = KPipeline('a'); print([v for v in dir(p) if v.startswith('af_') or v.startswith('am_')])"
```

## Text Processing

The script automatically normalizes text (can be disabled with `--no-normalize`):

- Strips `*emphasis*` markers → `emphasis`
- Strips `## Heading` markdown → `Heading`
- Removes `====` underlines
- Strips `+ item` list markers → `item`
- Replaces `- o -` scene markers with paragraph breaks

**Why strip emphasis instead of capitalizing?**
Testing showed that CAPITALIZATION doesn't create emphasis in TTS and sometimes causes the engine to spell out short uppercase words. Simple stripping is the cleanest approach.

## Output Structure

For each input file `example.txt`, the script creates:

```
example.txt                  # Source file
example.log                  # Processed/normalized text
example.mp3                  # Final audio output
example-chunks/              # Working directory (kept for resume)
├── chunk-0000.txt           # Text for each chunk
├── chunk-0000.wav           # Audio for each chunk
├── chunk-0001.txt
├── chunk-0001.wav
├── ...
├── filelist.txt            # ffmpeg concatenation list
└── generation.log          # Detailed processing log
```

## Resume Capability

The tool automatically resumes interrupted jobs:

1. **Automatic Resume**: Just run the same command again after interruption
2. **Chunk Validation**: Validates existing chunks (size > 1KB, duration > 0.1s)
3. **Source Change Detection**: Auto-regenerates if source file is newer than chunks
4. **Atomic Writes**: Writes to `.tmp` files, renames on success (crash-safe)
5. **Progress Tracking**: Shows how many chunks were resumed vs. newly generated

**Example:**
```bash
# Start processing
tts-batch long-book.txt

# [Interrupted at chunk 50/200]

# Resume automatically
tts-batch long-book.txt
# Output: "Resuming from chunk 50/200 (25%)"
```

## Performance Notes

### GPU vs CPU Performance

- **NVIDIA GPU (CUDA):** ~8-10x faster than CPU
- **AMD GPU (ROCm):** ~6-8x faster than CPU  
- **Apple MPS:** ~4-6x faster than CPU
- **CPU only:** Still functional (~3-5 seconds per chunk)

### Typical Processing Times

- **100 chunks with GPU:** ~5-8 minutes
- **100 chunks with CPU:** ~40-50 minutes
- **Resume overhead:** Minimal (just validates existing chunks)

### ROCm on Windows

AMD ROCm support on Windows is now available as a preview for:
- Radeon RX 7000 and 9000 series GPUs
- Select Ryzen AI 300 and AI Max APUs

For full compatibility, check: https://rocm.docs.amd.com/projects/radeon-ryzen/

## Important Technical Details

### GPU Support (CRITICAL!)

This project requires **PyTorch with GPU support** (CUDA/ROCm/MPS). The standard PyTorch installation will NOT enable GPU acceleration.

**Problem**: Running `uv pip install -e .` will install CPU-only PyTorch by default.

**Solution**: Always reinstall PyTorch with GPU support after package updates:

```bash
# For AMD (most common issue)
uv pip uninstall torch torchvision torchaudio triton pytorch-triton-rocm
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.2

# For NVIDIA
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**Symptoms of wrong PyTorch:**
- `No GPU detected` message
- `AttributeError: module 'triton' has no attribute 'language'`
- `torchvision::nms does not exist` error
- Extremely slow generation (CPU fallback)

### Chunk Generation Details

1. Text split into chunks by Kokoro (~512 tokens each)
2. Each chunk saved as `chunk-NNNN.txt` (enables resume)
3. Audio generated to `chunk-NNNN.wav.tmp` (atomic write)
4. Validated (size, duration) then renamed to `chunk-NNNN.wav`
5. All chunks concatenated with ffmpeg to final MP3

**Why this approach?**
- Long-running jobs need resumability
- Partial files from crashes would corrupt output
- Text files allow manual inspection/debugging
- Atomic renames prevent corruption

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

1. **Verify PyTorch installation:**
```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```

2. **If False, reinstall PyTorch with GPU support** (see GPU Support section above)

3. **Check GPU drivers:**
   - NVIDIA: Install CUDA toolkit and drivers
   - AMD: Install ROCm drivers (Linux) or preview drivers (Windows)
   - Apple: MPS should work automatically on M1/M2/M3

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

### No module named pip

```
/home/user/.venv/bin/python3: No module named pip
```

**Solution:** The `kokoro` library requires `pip` for model downloads. This should be automatically installed as a dependency, but if not:
```bash
uv pip install pip
```

### Chunks Not Resuming

- Source file modified? (auto-regenerates if newer)
- Use `--validate` to check chunk integrity
- Use `--force` to regenerate all chunks
- Check `{basename}-chunks/generation.log` for details

### Model Download Issues

```
WARNING: Defaulting repo_id to hexgrad/Kokoro-82M
```

This is normal on first run. The model (327MB) will be downloaded and cached.

### triton/torch Import Errors

Usually means PyTorch version mismatch. Reinstall with proper GPU index (see GPU Support section).

## Technical Details

- **Model:** Kokoro-82M (82 million parameters)
- **Sample Rate:** 24 kHz
- **Output Format:** MP3, 192 kbps VBR (high quality)
- **Architecture:** StyleTTS 2 + ISTFTNet vocoder
- **Chunk Validation:** File size > 1KB, duration > 0.1s
- **Atomic Operations:** All writes to `.tmp` files first
- **Logging:** Detailed logs in `{basename}-chunks/generation.log`
- **License:** Apache 2.0

## Development

### Project Structure

```
tts-batch/
├── src/
│   └── tts_batch/
│       ├── __init__.py      # Main implementation
│       └── __main__.py      # Module entry point
├── scripts/
│   ├── test_simple.py       # Test suite
│   └── test.sh             # Test runner
├── data/                    # Test data
├── pyproject.toml          # Package configuration
├── README.md               # This file
└── .gitignore
```

### Running Tests

```bash
# Simple tests
./scripts/test.sh

# Or directly
python scripts/test_simple.py
```

### Contributing

To contribute or modify:

1. Clone/extract the source
2. Install in editable mode: `uv pip install -e .`
3. Make your changes
4. Test: `python -m tts_batch`
5. Run tests: `./scripts/test.sh`

## Credits

- Kokoro TTS model by [hexgrad](https://huggingface.co/hexgrad/Kokoro-82M)
- Built with PyTorch and the kokoro Python library
- Developed for processing long-form fiction and audiobooks

## License

This script is provided as-is for personal use. The Kokoro model is licensed under Apache 2.0.
