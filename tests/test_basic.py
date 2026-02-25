"""
Basic tests for tts-batch package.
"""
import os
import subprocess
import tempfile
from pathlib import Path

import pytest


@pytest.fixture
def sample_text():
    """Sample text for testing."""
    return "Hello world, this is a test of the text to speech system with GPU acceleration."


@pytest.fixture
def temp_output_dir():
    """Create a temporary directory for test outputs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


def test_imports():
    """Test that the package can be imported."""
    import tts_batch
    assert tts_batch is not None


def test_basic_generation(sample_text, temp_output_dir):
    """Test basic audio generation from text."""
    # Create input file
    input_file = temp_output_dir / "input.txt"
    output_file = temp_output_dir / "input.mp3"

    input_file.write_text(sample_text)

    # Run tts-batch
    result = subprocess.run(
        ["tts-batch", str(input_file)],
        capture_output=True,
        text=True
    )

    # Check it succeeded
    assert result.returncode == 0, f"tts-batch failed: {result.stderr}"

    # Check output file exists
    assert output_file.exists(), "Output MP3 file was not created"
    
    # Check file has content
    file_size = output_file.stat().st_size
    assert file_size > 1000, f"Output file too small: {file_size} bytes"


def test_output_format(sample_text, temp_output_dir):
    """Test that output is a valid MP3 file."""
    input_file = temp_output_dir / "input.txt"
    output_file = temp_output_dir / "input.mp3"

    input_file.write_text(sample_text)

    # Generate audio
    subprocess.run(
        ["tts-batch", str(input_file)],
        capture_output=True,
        check=True
    )

    # Use ffprobe to check format
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", str(output_file)],
        capture_output=True,
        text=True
    )
    
    assert result.returncode == 0, "ffprobe failed to read output file"
    assert "mp3" in result.stdout.lower(), "Output is not MP3 format"
    assert "audio" in result.stdout.lower(), "Output does not contain audio stream"


def test_voice_selection(sample_text, temp_output_dir):
    """Test that different voices can be selected."""
    input_file = temp_output_dir / "input.txt"
    output_file = temp_output_dir / "input.mp3"

    input_file.write_text(sample_text)

    # Test with different voice
    result = subprocess.run(
        ["tts-batch", "--voice", "af_bella", str(input_file)],
        capture_output=True,
        text=True
    )

    assert result.returncode == 0, f"Voice selection failed: {result.stderr}"
    assert output_file.exists(), "Output file not created with voice selection"


def test_log_file_creation(sample_text, temp_output_dir):
    """Test that processed text log file is created."""
    input_file = temp_output_dir / "input.txt"
    output_file = temp_output_dir / "output.mp3"
    log_file = temp_output_dir / "input.log"
    
    input_file.write_text(sample_text)
    
    # Generate audio
    subprocess.run(
        ["tts-batch", str(input_file), str(output_file)],
        capture_output=True,
        check=True
    )
    
    # Check log file exists
    assert log_file.exists(), "Processed text log file not created"
    
    # Check log contains the text
    log_content = log_file.read_text()
    assert len(log_content) > 0, "Log file is empty"


def test_gpu_detection():
    """Test that GPU detection works (if available)."""
    try:
        import torch
        has_cuda = torch.cuda.is_available()
        
        if has_cuda:
            # If GPU is available, verify it's detected
            gpu_name = torch.cuda.get_device_name(0)
            assert len(gpu_name) > 0, "GPU name is empty"
            print(f"\n✓ GPU detected: {gpu_name}")
        else:
            pytest.skip("No GPU available for testing")
    except ImportError:
        pytest.skip("PyTorch not available")


def test_multiple_files(sample_text, temp_output_dir):
    """Test processing multiple input files."""
    # Create multiple input files
    files = []
    for i in range(3):
        input_file = temp_output_dir / f"input{i}.txt"
        input_file.write_text(f"{sample_text} File {i}.")
        files.append(input_file)
    
    # Process all files
    result = subprocess.run(
        ["tts-batch"] + [str(f) for f in files],
        capture_output=True,
        text=True
    )
    
    assert result.returncode == 0, f"Multiple file processing failed: {result.stderr}"
    
    # Check all output files exist
    for i in range(3):
        output_file = temp_output_dir / f"input{i}.mp3"
        assert output_file.exists(), f"Output file {i} not created"


def test_text_preprocessing(temp_output_dir):
    """Test that text preprocessing works correctly."""
    input_file = temp_output_dir / "input.txt"
    output_file = temp_output_dir / "output.mp3"
    log_file = temp_output_dir / "input.log"
    
    # Text with markers that should be removed/replaced
    test_text = "This is *emphasized* text.\n\n- o -\n\nThis is after the marker."
    input_file.write_text(test_text)
    
    # Generate audio
    subprocess.run(
        ["tts-batch", str(input_file), str(output_file)],
        capture_output=True,
        check=True
    )
    
    # Check log file for preprocessing
    log_content = log_file.read_text()
    assert "*" not in log_content, "Asterisks not removed from processed text"
    assert "- o -" not in log_content, "Scene markers not replaced in processed text"
