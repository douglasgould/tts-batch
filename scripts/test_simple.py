#!/usr/bin/env python3
"""Simple test script for tts-batch without pytest dependencies."""

import subprocess
import sys
import tempfile
from pathlib import Path


def test_basic_generation():
    """Test basic audio generation."""
    print("Testing basic audio generation...")
    
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        
        # Create test input
        input_file = tmpdir / "test_input.txt"
        input_file.write_text("Hello world, this is a test.")
        
        # Expected output file (auto-generated from input name)
        output_file = tmpdir / "test_input.mp3"
        
        # Run tts-batch (only provide input, output is auto-generated)
        result = subprocess.run(
            ["tts-batch", str(input_file)],
            capture_output=True,
            text=True
        )
        
        if result.returncode != 0:
            print(f"❌ FAILED: tts-batch returned error")
            print(f"stderr: {result.stderr}")
            return False
        
        # Check output exists
        if not output_file.exists():
            print(f"❌ FAILED: Output file not created")
            return False
        
        # Check output has content
        if output_file.stat().st_size < 1000:
            print(f"❌ FAILED: Output file too small ({output_file.stat().st_size} bytes)")
            return False
        
        print(f"✓ PASSED: Generated {output_file.stat().st_size} byte audio file")
        return True


def test_normalization():
    """Test text normalization."""
    print("\nTesting text normalization...")
    
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        
        # Create test input with asterisks
        input_file = tmpdir / "test_normalize.txt"
        input_file.write_text("This is *very important* text.")
        
        output_file = tmpdir / "test_normalize.mp3"
        log_file = tmpdir / "test_normalize.log"
        
        # Run with normalization (default)
        result = subprocess.run(
            ["tts-batch", str(input_file)],
            capture_output=True,
            text=True
        )
        
        if result.returncode != 0:
            print(f"❌ FAILED: tts-batch returned error")
            return False
        
        # Check log file was created and asterisks removed
        if not log_file.exists():
            print(f"❌ FAILED: Log file not created")
            return False
        
        log_content = log_file.read_text()
        # Check asterisks are stripped (not present)
        if "*" not in log_content and "very important" in log_content:
            print(f"✓ PASSED: Text normalization working (*text* → text)")
        else:
            print(f"⚠ WARNING: Expected asterisks removed, got: {log_content[:50]}...")
            return False
        
        return True


def test_no_normalization():
    """Test disabling text normalization."""
    print("\nTesting --no-normalize flag...")
    
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        
        # Create test input with asterisks
        input_file = tmpdir / "test_no_normalize.txt"
        input_file.write_text("This is *very important* text.")
        
        output_file = tmpdir / "test_no_normalize.mp3"
        log_file = tmpdir / "test_no_normalize.log"
        
        # Run WITHOUT normalization
        result = subprocess.run(
            ["tts-batch", "--no-normalize", str(input_file), str(output_file)],
            capture_output=True,
            text=True
        )
        
        if result.returncode != 0:
            print(f"❌ FAILED: tts-batch with --no-normalize returned error")
            return False
        
        # Check log file contains original asterisks
        if not log_file.exists():
            print(f"❌ FAILED: Log file not created")
            return False
        
        log_content = log_file.read_text()
        if "*very important*" in log_content:
            print(f"✓ PASSED: --no-normalize preserves original text")
        else:
            print(f"⚠ WARNING: Expected '*very important*' in log, got: {log_content[:50]}...")
            return False
        
        return True


def test_voice_selection():
    """Test different voice selection."""
    print("\nTesting voice selection...")
    
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        
        input_file = tmpdir / "test_voice.txt"
        input_file.write_text("Testing voice selection.")
        
        output_file = tmpdir / "test_voice.mp3"
        
        # Run with different voice
        result = subprocess.run(
            ["tts-batch", "--voice", "af_bella", str(input_file), str(output_file)],
            capture_output=True,
            text=True
        )
        
        if result.returncode != 0:
            print(f"❌ FAILED: Voice selection failed")
            print(f"stderr: {result.stderr}")
            return False
        
        if not output_file.exists():
            print(f"❌ FAILED: Output not created with voice selection")
            return False
        
        print(f"✓ PASSED: Voice selection works")
        return True


def test_gpu_detection():
    """Test GPU detection."""
    print("\nTesting GPU detection...")
    
    try:
        import torch
        has_cuda = torch.cuda.is_available()
        
        if has_cuda:
            gpu_name = torch.cuda.get_device_name(0)
            print(f"✓ PASSED: GPU detected - {gpu_name}")
        else:
            print(f"⚠ SKIPPED: No GPU available")
        
        return True
    except ImportError:
        print(f"⚠ SKIPPED: PyTorch not available")
        return True


def main():
    """Run all tests."""
    print("=" * 60)
    print("Running tts-batch tests")
    print("=" * 60)
    
    tests = [
        test_gpu_detection,
        test_basic_generation,
        test_normalization,
        test_no_normalization,
        test_voice_selection,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"❌ FAILED: {test.__name__} raised exception: {e}")
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
    
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
