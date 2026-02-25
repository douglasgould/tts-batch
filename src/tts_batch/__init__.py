#!/usr/bin/env python3
"""Batch TTS generation using Kokoro with GPU acceleration."""

import argparse
import logging
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import List, Tuple

import soundfile as sf
import torch
from kokoro import KPipeline


def setup_logging(log_file: Path, verbose: bool = False, quiet: bool = False):
    """Setup logging to file and optionally console."""
    # File handler - always detailed
    file_handler = logging.FileHandler(log_file, mode='a')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    
    # Console handler - depends on verbosity
    console_handler = logging.StreamHandler()
    if quiet:
        console_handler.setLevel(logging.ERROR)
    elif verbose:
        console_handler.setLevel(logging.DEBUG)
    else:
        console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(logging.Formatter('%(message)s'))
    
    # Root logger
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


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
    
    # Strip asterisk emphasis markers: *word* -> word
    import re
    text = re.sub(r'\*([^*]+)\*', r'\1', text)
    # Also strip any remaining standalone asterisks
    text = text.replace('*', '')
    
    # Strip hash marks (markdown headers): ## Header -> Header
    text = re.sub(r'^#+\s*', '', text, flags=re.MULTILINE)
    
    # Strip equals underlines (markdown headers): ====== -> (removed)
    text = re.sub(r'^=+\s*$', '', text, flags=re.MULTILINE)
    
    # Strip plus signs (markdown list markers)
    text = re.sub(r'^\+\s+', '', text, flags=re.MULTILINE)
    
    return text


def validate_wav_file(wav_path: Path) -> bool:
    """Check if WAV file is valid and has content."""
    if not wav_path.exists():
        return False
    
    # Check file size (should be at least 1KB)
    if wav_path.stat().st_size < 1024:
        return False
    
    # Try to read audio info
    try:
        info = sf.info(str(wav_path))
        # Check it has some duration (at least 0.1 seconds)
        if info.duration < 0.1:
            return False
        return True
    except Exception:
        return False


def get_existing_chunks(chunks_dir: Path) -> Tuple[int, List[int]]:
    """Get list of valid existing chunks.
    
    Returns:
        Tuple of (total_chunks_found, list_of_valid_chunk_numbers)
    """
    if not chunks_dir.exists():
        return 0, []
    
    valid_chunks = []
    chunk_files = sorted(chunks_dir.glob("chunk-*.txt"))
    
    for txt_file in chunk_files:
        chunk_num = int(txt_file.stem.split('-')[1])
        wav_file = txt_file.with_suffix('.wav')
        
        # Check both files exist and WAV is valid
        if txt_file.exists() and validate_wav_file(wav_file):
            valid_chunks.append(chunk_num)
    
    return len(chunk_files), valid_chunks


def validate_chunks(chunks_dir: Path) -> Tuple[int, int, List[int]]:
    """Validate all chunks in directory.
    
    Returns:
        Tuple of (total_chunks, valid_chunks, missing_chunk_numbers)
    """
    total, valid = get_existing_chunks(chunks_dir)
    if total == 0:
        return 0, 0, []
    
    expected_chunks = set(range(total))
    valid_set = set(valid)
    missing = sorted(expected_chunks - valid_set)
    
    return total, len(valid), missing


def format_time(seconds: float) -> str:
    """Format seconds as human-readable time."""
    return str(timedelta(seconds=int(seconds)))


def progress_bar(current: int, total: int, width: int = 20) -> str:
    """Generate a progress bar string."""
    if total == 0:
        return ""
    
    filled = int(width * current / total)
    bar = '█' * filled + '░' * (width - filled)
    percent = int(100 * current / total)
    return f"{bar} {percent}%"


def generate_audio_chunks(
    pipeline: KPipeline,
    text: str,
    voice: str,
    chunks_dir: Path,
    force: bool = False,
    quiet: bool = False
) -> List[Path]:
    """Generate audio chunks for the text with resume capability."""
    logger = logging.getLogger()
    chunk_files = []
    
    # Generate all chunks first to get total count
    logger.info("Splitting text into chunks...")
    all_chunks = list(pipeline(text, voice=voice))
    total_chunks = len(all_chunks)
    
    # Check for existing valid chunks
    _, valid_chunks = get_existing_chunks(chunks_dir)
    resume_count = len(valid_chunks) if not force else 0
    
    if resume_count > 0 and not quiet:
        print(f"Resuming from chunk {resume_count}/{total_chunks} ({int(100*resume_count/total_chunks)}%)")
    
    # Track timing
    start_time = time.time()
    generated_count = 0
    
    for i, (graphemes, phonemes, audio) in enumerate(all_chunks):
        chunk_file = chunks_dir / f"chunk-{i:04d}.wav"
        txt_file = chunks_dir / f"chunk-{i:04d}.txt"
        temp_file = chunks_dir / f"chunk-{i:04d}.wav.tmp"
        
        # Skip if valid chunk exists and not forcing
        if not force and i in valid_chunks:
            chunk_files.append(chunk_file)
            continue
        
        # Save chunk text
        txt_file.write_text(graphemes, encoding='utf-8')
        logger.debug(f"Chunk {i}: {len(graphemes)} chars")
        
        # Generate audio to temp file
        try:
            # Explicitly specify format and subtype for .tmp file
            sf.write(str(temp_file), audio, 24000, format='WAV', subtype='PCM_16')
            
            # Validate temp file
            if not validate_wav_file(temp_file):
                logger.error(f"Generated invalid WAV for chunk {i}")
                if temp_file.exists():
                    temp_file.unlink()
                continue
            
            # Atomic rename
            temp_file.rename(chunk_file)
            chunk_files.append(chunk_file)
            generated_count += 1
            
        except Exception as e:
            logger.error(f"Error generating chunk {i}: {e}")
            if temp_file.exists():
                temp_file.unlink()
            continue
        
        # Show progress
        if not quiet:
            completed = resume_count + generated_count
            elapsed = time.time() - start_time
            
            if generated_count > 0:
                avg_time = elapsed / generated_count
                remaining = total_chunks - completed
                eta_seconds = avg_time * remaining
                eta_str = format_time(eta_seconds)
            else:
                eta_str = "calculating..."
            
            bar = progress_bar(completed, total_chunks)
            print(f"\rGenerating chunks: {bar} ({completed}/{total_chunks}) | ETA: {eta_str}", end='', flush=True)
    
    if not quiet and total_chunks > 0:
        print()  # New line after progress
    
    logger.info(f"Generated {len(chunk_files)} chunks total")
    return chunk_files


def concatenate_with_ffmpeg(chunk_files: List[Path], output_file: Path) -> bool:
    """Concatenate audio chunks using ffmpeg."""
    logger = logging.getLogger()
    
    # Create file list with absolute paths
    filelist_path = chunk_files[0].parent / "filelist.txt"
    with open(filelist_path, 'w') as f:
        for chunk in chunk_files:
            # Use absolute paths so ffmpeg can run from anywhere
            f.write(f"file '{chunk.absolute()}'\n")
    
    # Run ffmpeg
    cmd = [
        'ffmpeg',
        '-f', 'concat',
        '-safe', '0',
        '-i', str(filelist_path.absolute()),
        '-codec:a', 'libmp3lame',
        '-qscale:a', '2',
        str(output_file.absolute()),
        '-y',
        '-loglevel', 'error'  # Only show errors
    ]
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        if result.stderr:
            logger.warning(f"ffmpeg warnings: {result.stderr}")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Error running ffmpeg: {e}")
        if e.stderr:
            logger.error(f"ffmpeg stderr: {e.stderr}")
        return False


def get_audio_duration(file_path: Path) -> float:
    """Get duration of audio file in seconds."""
    try:
        info = sf.info(str(file_path))
        return info.duration
    except Exception:
        return 0.0


def format_size(bytes: int) -> str:
    """Format bytes as human-readable size."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if bytes < 1024:
            return f"{bytes:.1f} {unit}"
        bytes /= 1024
    return f"{bytes:.1f} TB"


def process_file(
    txt_file: Path,
    voice: str = 'af_heart',
    normalize: bool = True,
    force: bool = False,
    validate: bool = False,
    quiet: bool = False,
    verbose: bool = False
):
    """Process a single text file."""
    start_time = time.time()
    
    # Setup paths
    base_name = txt_file.stem
    output_file = txt_file.parent / f"{base_name}.mp3"
    chunks_dir = txt_file.parent / f"{base_name}-chunks"
    log_file = chunks_dir / "generation.log"
    
    # Create chunks directory
    chunks_dir.mkdir(exist_ok=True)
    
    # Setup logging
    logger = setup_logging(log_file, verbose=verbose, quiet=quiet)
    
    # Check for source file changes
    source_mtime = txt_file.stat().st_mtime
    if chunks_dir.exists() and not force:
        # Check if any chunk is older than source
        chunk_files = list(chunks_dir.glob("chunk-*.txt"))
        if chunk_files:
            oldest_chunk = min(f.stat().st_mtime for f in chunk_files)
            if source_mtime > oldest_chunk:
                if not quiet:
                    print(f"Source file modified, regenerating all chunks...")
                force = True
    
    # Print header
    if not quiet:
        file_size = format_size(txt_file.stat().st_size)
        mod_time = time.strftime('%Y-%m-%d %H:%M', time.localtime(source_mtime))
        print(f"\n{'='*60}")
        print(f"Processing {txt_file.name} ({file_size}, modified {mod_time})")
        print(f"Text normalization: {'ENABLED' if normalize else 'DISABLED'}")
        print(f"{'='*60}")
    
    # Validate mode
    if validate:
        total, valid, missing = validate_chunks(chunks_dir)
        if total == 0:
            print("No chunks found to validate")
            return
        
        if missing:
            print(f"✗ Validation failed: {len(missing)}/{total} chunks invalid")
            print(f"Missing/invalid chunks: {missing[:10]}")
            if len(missing) > 10:
                print(f"... and {len(missing)-10} more")
        else:
            print(f"✓ All {total} chunks valid")
        return
    
    # Read and process text
    text = txt_file.read_text(encoding='utf-8')
    text = process_text(text, normalize=normalize)
    
    # Save processed text
    processed_log = txt_file.with_suffix('.log')
    processed_log.write_text(text, encoding='utf-8')
    logger.info(f"Saved processed text to {processed_log.name}")
    
    # Initialize pipeline
    logger.info("Initializing TTS pipeline...")
    pipeline = KPipeline(lang_code='a')  # 'a' for American English
    
    # Generate audio chunks
    if not quiet:
        print()
    chunk_files = generate_audio_chunks(
        pipeline, text, voice, chunks_dir, force=force, quiet=quiet
    )
    
    if not chunk_files:
        logger.error("No chunks generated!")
        print("✗ Failed to generate audio chunks")
        return
    
    # Concatenate with ffmpeg
    if not quiet:
        print(f"Concatenating {len(chunk_files)} chunks...")
    
    concat_start = time.time()
    if concatenate_with_ffmpeg(chunk_files, output_file):
        concat_time = time.time() - concat_start
        
        # Calculate statistics
        total_time = time.time() - start_time
        audio_duration = get_audio_duration(output_file)
        output_size = format_size(output_file.stat().st_size)
        
        # Count resumed vs generated
        _, valid_before = get_existing_chunks(chunks_dir) if not force else (0, [])
        resumed = len(valid_before) if not force else 0
        generated = len(chunk_files) - resumed
        
        if not quiet:
            print(f"✓ Successfully created {output_file.name}")
            print(f"\nSummary:")
            print(f"  Total time: {format_time(total_time)}")
            print(f"  Chunks: {len(chunk_files)}", end='')
            if resumed > 0:
                print(f" ({resumed} resumed, {generated} generated)")
            else:
                print()
            if audio_duration > 0:
                print(f"  Audio length: {format_time(audio_duration)}")
            print(f"  Output: {output_file.name} ({output_size})")
        
        logger.info(f"Successfully created {output_file.name} in {format_time(total_time)}")
        
        # Clean up temp files
        for temp_file in chunks_dir.glob("*.tmp"):
            temp_file.unlink()
    else:
        print(f"✗ Failed to create {output_file.name}")
        print(f"  Chunks saved in {chunks_dir}")
        logger.error(f"Failed to concatenate chunks")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Batch TTS generation using Kokoro with resume capability'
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
    parser.add_argument(
        '--force',
        action='store_true',
        help='Regenerate all chunks, ignoring existing ones'
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume from existing chunks (default behavior, flag not needed)'
    )
    parser.add_argument(
        '--validate',
        action='store_true',
        help='Validate existing chunks without generating'
    )
    parser.add_argument(
        '--quiet',
        '-q',
        action='store_true',
        help='Minimal output (errors and summary only)'
    )
    parser.add_argument(
        '--verbose',
        '-v',
        action='store_true',
        help='Detailed output to console'
    )
    
    args = parser.parse_args()
    
    # Check GPU (unless quiet)
    if not args.quiet:
        check_gpu()
        print()
    
    # Get files to process
    if args.files:
        txt_files = [f for f in args.files if f.suffix == '.txt']
    else:
        txt_files = list(Path.cwd().glob('*.txt'))
    
    if not txt_files:
        print("No .txt files found!")
        return 1
    
    if not args.quiet:
        print(f"Found {len(txt_files)} file(s) to process")
    
    # Process each file
    for txt_file in txt_files:
        try:
            process_file(
                txt_file,
                voice=args.voice,
                normalize=args.normalize,
                force=args.force,
                validate=args.validate,
                quiet=args.quiet,
                verbose=args.verbose
            )
        except KeyboardInterrupt:
            print("\n\n✗ Interrupted by user")
            print(f"  Progress saved in {txt_file.stem}-chunks/")
            print(f"  Run again to resume from last chunk")
            return 130
        except Exception as e:
            print(f"✗ Error processing {txt_file.name}: {e}")
            if args.verbose:
                import traceback
                traceback.print_exc()
            continue
    
    if not args.quiet:
        print("\nDone!")
    return 0


if __name__ == '__main__':
    sys.exit(main())
