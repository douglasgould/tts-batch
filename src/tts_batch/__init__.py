#!/usr/bin/env python3
"""Batch TTS generation using Kokoro with GPU acceleration."""

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List

import soundfile as sf
import torch
from kokoro import KPipeline


def check_gpu():
    """Check for available GPU acceleration."""
    if torch.cuda.is_available():
        device = torch.cuda.get_device_name(0)
        print(f"✓ CUDA GPU detected: {device}")
        return True
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        print("✓ Apple MPS GPU detected")
        return True
    else:
        print("⚠ No GPU detected, using CPU (will be slower)")
        return False


def process_text(text: str, normalize: bool = True) -> str:
    """Process text by removing scene markers and handling emphasis.
    
    Args:
        text: Input text to process
        normalize: If True, apply text normalization (remove/replace special markers)
    
    Returns:
        Processed text
    """
    if not normalize:
        return text
    
    # Replace scene breaks with paragraph breaks
    text = text.replace('- o -', '\n\n')
    
    # Handle asterisk emphasis: *word* -> WORD (capitalization for emphasis)
    # This preserves the intent of emphasis without TTS saying "asterisk"
    import re
    text = re.sub(r'\*([^*]+)\*', lambda m: m.group(1).upper(), text)
    
    return text


def generate_audio_chunks(
    pipeline: KPipeline, 
    text: str, 
    voice: str,
    output_dir: Path
) -> List[Path]:
    """Generate audio chunks for the text."""
    chunk_files = []
    
    print(f"Generating audio chunks...")
    for i, (graphemes, phonemes, audio) in enumerate(pipeline(text, voice=voice)):
        chunk_file = output_dir / f"chunk-{i:04d}.wav"
        sf.write(str(chunk_file), audio, 24000)
        chunk_files.append(chunk_file)
        
        # Log chunk info
        text_preview = graphemes[:100] + '...' if len(graphemes) > 100 else graphemes
        print(f"\nChunk {i}:")
        print(f"  Text: {text_preview}")
        print(f"  Length: {len(graphemes)} chars")
    
    print(f"\nGenerated {len(chunk_files)} chunks total")
    return chunk_files


def concatenate_with_ffmpeg(chunk_files: List[Path], output_file: Path) -> bool:
    """Concatenate audio chunks using ffmpeg."""
    # Create file list
    filelist_path = chunk_files[0].parent / "filelist.txt"
    with open(filelist_path, 'w') as f:
        for chunk in chunk_files:
            f.write(f"file '{chunk.name}'\n")
    
    # Run ffmpeg
    cmd = [
        'ffmpeg',
        '-f', 'concat',
        '-safe', '0',
        '-i', str(filelist_path),
        '-codec:a', 'libmp3lame',
        '-qscale:a', '2',
        str(output_file),
        '-y'
    ]
    
    try:
        subprocess.run(cmd, check=True, capture_output=True, cwd=str(chunk_files[0].parent))
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error running ffmpeg: {e}")
        return False


def process_file(txt_file: Path, voice: str = 'af_heart', normalize: bool = True):
    """Process a single text file."""
    print(f"\n{'='*60}")
    print(f"Processing {txt_file.name}...")
    print(f"{'='*60}")
    
    # Read and process text
    text = txt_file.read_text(encoding='utf-8')
    text = process_text(text, normalize=normalize)
    
    # Save processed text
    log_file = txt_file.with_suffix('.log')
    log_file.write_text(text, encoding='utf-8')
    print(f"Saved processed text to {log_file.name}")
    
    # Setup output
    base_name = txt_file.stem
    output_file = txt_file.parent / f"{base_name}.mp3"
    chunks_dir = txt_file.parent / f"{base_name}-chunks"
    chunks_dir.mkdir(exist_ok=True)
    
    # Initialize pipeline
    pipeline = KPipeline(lang_code='a')  # 'a' for American English
    
    # Generate audio chunks
    chunk_files = generate_audio_chunks(pipeline, text, voice, chunks_dir)
    
    # Concatenate with ffmpeg
    print(f"\nConcatenating chunks into {output_file.name}...")
    if concatenate_with_ffmpeg(chunk_files, output_file):
        print(f"✓ Successfully created {output_file.name}")
        
        # Clean up chunks
        for chunk in chunk_files:
            chunk.unlink()
        (chunks_dir / "filelist.txt").unlink()
        chunks_dir.rmdir()
    else:
        print(f"✗ Failed to create {output_file.name}")
        print(f"  Chunks saved in {chunks_dir}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Batch TTS generation using Kokoro'
    )
    parser.add_argument(
        'files',
        nargs='*',
        type=Path,
        help='Text files to process (defaults to all .txt in current directory)'
    )
    parser.add_argument(
        '--voice',
        default='af_heart',
        help='Voice to use (default: af_heart)'
    )
    parser.add_argument(
        '--normalize',
        action='store_true',
        default=True,
        help='Apply text normalization (enabled by default)'
    )
    parser.add_argument(
        '--no-normalize',
        dest='normalize',
        action='store_false',
        help='Disable text normalization'
    )
    
    args = parser.parse_args()
    
    # Check GPU
    check_gpu()
    
    # Get files to process
    if args.files:
        txt_files = [f for f in args.files if f.suffix == '.txt']
    else:
        txt_files = list(Path.cwd().glob('*.txt'))
    
    if not txt_files:
        print("No .txt files found!")
        return 1
    
    print(f"\nFound {len(txt_files)} file(s) to process")
    if args.normalize:
        print("Text normalization: ENABLED")
    else:
        print("Text normalization: DISABLED")
    
    # Process each file
    for txt_file in txt_files:
        try:
            process_file(txt_file, voice=args.voice, normalize=args.normalize)
        except Exception as e:
            print(f"Error processing {txt_file.name}: {e}")
            continue
    
    print("\nDone!")
    return 0


if __name__ == '__main__':
    sys.exit(main())
