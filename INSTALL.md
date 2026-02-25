# Installation Instructions for Ubuntu 24.04 with AMD GPU

This guide is specifically for installing tts-batch on Ubuntu 24.04 with AMD GPU (ROCm) support.

## Prerequisites Check

1. **Verify your GPU:**
```bash
lspci | grep -i vga
# Should show your AMD GPU (e.g., RX 6800, RX 7900 XTX, etc.)
```

2. **Check kernel version:**
```bash
uname -r
# Should be 5.15 or newer for ROCm support
```

## Step-by-Step Installation

### 1. Install System Dependencies

```bash
sudo apt update
sudo apt install -y \
    ffmpeg \
    python3.12 \
    python3.12-venv \
    python3-pip \
    curl
```

### 2. Install uv (Python Package Manager)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
# Add to PATH
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc
```

### 3. Install ROCm (if not already installed)

Check if ROCm is installed:
```bash
rocm-smi
```

If not installed, follow AMD's official guide:
https://rocm.docs.amd.com/projects/install-on-linux/en/latest/how-to/native-install/ubuntu.html

Quick install for Ubuntu 24.04:
```bash
# Add ROCm repository
wget https://repo.radeon.com/amdgpu-install/6.2.4/ubuntu/noble/amdgpu-install_6.2.60204-1_all.deb
sudo apt install ./amdgpu-install_6.2.60204-1_all.deb

# Install ROCm
sudo amdgpu-install --usecase=rocm

# Verify installation
rocm-smi
```

### 4. Extract and Install tts-batch

```bash
# Extract the package
tar -xzf tts-batch-0.1.0.tar.gz
cd tts-batch-0.1.0

# Create virtual environment with Python 3.12
uv venv --python 3.12
source .venv/bin/activate

# Install the package
uv pip install -e .

# Install PyTorch with ROCm support
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.2
```

### 5. Verify GPU Detection

```bash
python -c "import torch; print('ROCm available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Expected output:
```
ROCm available: True
GPU: AMD Radeon RX 6800
```

### 6. Test the Installation

```bash
# Create a test file
echo "Hello world, this is a test of the Kokoro TTS system." > test.txt

# Run tts-batch
tts-batch --voice af_heart

# Check output
ls -lh test.mp3
```

## Troubleshooting Ubuntu-Specific Issues

### ROCm Not Detecting GPU

**Check if GPU is visible to ROCm:**
```bash
rocm-smi
```

**Verify user is in video and render groups:**
```bash
groups
# Should include 'video' and 'render'

# If not, add yourself:
sudo usermod -a -G video,render $USER
# Log out and back in for changes to take effect
```

### PyTorch Not Using GPU

**Check PyTorch ROCm version:**
```bash
python -c "import torch; print(torch.__version__)"
# Should show something like: 2.x.x+rocm6.2
```

**If wrong version:**
```bash
uv pip uninstall torch torchvision torchaudio
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.2
```

### Permission Issues with /dev/kfd

```bash
ls -l /dev/kfd
# Should show: crw-rw---- 1 root render

# If not accessible:
sudo chmod 666 /dev/kfd  # Temporary fix
# Or properly add to render group (see above)
```

### Out of Memory Errors

**Check GPU VRAM:**
```bash
rocm-smi --showmeminfo vram
```

**For large texts, process files individually:**
```bash
tts-batch single-file.txt
```

## Performance Tips

1. **Monitor GPU usage:**
```bash
watch -n 1 rocm-smi
```

2. **Close other GPU applications** (games, browsers with hardware acceleration)

3. **Increase chunk size** if you have lots of VRAM (modify the script)

## Making tts-batch Available System-Wide

```bash
# Option 1: Symlink to a directory in PATH
sudo ln -s ~/.local/bin/tts-batch /usr/local/bin/tts-batch

# Option 2: Add venv bin to PATH
echo 'export PATH="$HOME/tts-batch-0.1.0/.venv/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc
```

Now you can run `tts-batch` from anywhere without activating the venv!

## Next Steps

- Read the main README.md for usage instructions
- Try different voices with `--voice` flag
- Process your text files!

## Getting Help

If you encounter issues:
1. Check ROCm installation: `rocm-smi`
2. Verify PyTorch sees GPU: `python -c "import torch; print(torch.cuda.is_available())"`
3. Check system logs: `dmesg | grep -i amd`
4. Consult AMD ROCm documentation: https://rocm.docs.amd.com/
