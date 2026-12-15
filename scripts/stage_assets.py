"""Provision missing assets and reuse any complete local model files."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

WHISPER_REQUIRED = ("config.json", "model.bin", "tokenizer.json", "vocabulary.*")
WHISPER_FILES = [*WHISPER_REQUIRED, "preprocessor_config.json"]
VOICE = "ar/ar_JO/kareem/low/ar_JO-kareem-low.onnx"
JAIS = "IFM/Jais-3-3.7B-GGUF"
JAIS_FILE = "Jais-3-3.7B-Q4_K_M.gguf"


def present(*paths):
    return all(path.is_file() and path.stat().st_size > 0 for path in paths)


def stage(repo, target, patterns, required=None):
    def complete():
        return all(any(present(path) for path in target.glob(name))
                   for name in (required or patterns))

    if complete():
        return
    from huggingface_hub import HfApi, snapshot_download

    revisions = target / ".staged-revision"
    revision = revisions.read_text(encoding="ascii").strip() if revisions.is_file() else HfApi().model_info(repo).sha
    if not revision:
        raise RuntimeError(f"could not resolve a revision for {repo}")
    snapshot_download(repo, revision=revision, local_dir=target, allow_patterns=patterns)
    if not complete():
        raise RuntimeError(f"missing files after provisioning {repo}")
    revisions.write_text(revision + "\n", encoding="ascii")


def import_jais(cache, assets):
    cache = cache.expanduser().resolve()
    manifest = cache / "manifests/hf.co/IFM/Jais-3-3.7B-GGUF/Q4_K_M"
    layers = json.loads(manifest.read_text(encoding="utf-8"))["layers"]
    layer = next(layer for layer in layers if layer["mediaType"] == "application/vnd.ollama.image.model")
    source = cache / "blobs" / layer["digest"].replace(":", "-")
    if source.stat().st_size != layer["size"]:
        raise ValueError("cached Jais GGUF size differs from Ollama manifest")
    target = assets / "jais.gguf"
    if target.is_file():
        if target.stat().st_size != source.stat().st_size:
            raise ValueError("existing assets/jais.gguf differs in size from Ollama cache")
        return
    try:
        os.link(source, target)
    except OSError:
        temporary = target.with_suffix(".part")
        shutil.copyfile(source, temporary)
        temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument("--ollama-cache", type=Path)
    parser.add_argument("--silma", action="store_true")
    parser.add_argument("--medium", action="store_true")
    args = parser.parse_args()
    assets = args.assets.resolve()
    assets.mkdir(parents=True, exist_ok=True)
    silero = assets / "silero_vad.onnx"
    if not present(silero):
        spec = find_spec("silero_vad")
        if spec is None:
            raise SystemExit("Install the pinned silero-vad staging package first.")
        shutil.copyfile(Path(spec.origin).parent / "data/silero_vad.onnx", silero)

    jobs = [(f"Systran/faster-whisper-{size}", assets / "whisper" / size,
             WHISPER_FILES, WHISPER_REQUIRED)
            for size in (["small", "base", "medium"] if args.medium else ["small", "base"])]
    piper = assets / "piper"
    voices = (VOICE, VOICE + ".json")
    needs_piper = not present(*(piper / Path(voice).name for voice in voices))
    needs_tokenizer = not present(assets / "jais-tokenizer.json")
    needs_jais = not present(assets / "jais.gguf")
    if needs_piper:
        jobs.append(("rhasspy/piper-voices", assets / ".piper-source", voices))
    if needs_tokenizer:
        jobs.append(("inception42/Jais-3-3.7B", assets / ".jais-tokenizer", ["tokenizer.json"]))
    if needs_jais and not args.ollama_cache:
        jobs.append((JAIS, assets / ".jais-source", [JAIS_FILE]))
    if args.silma:
        jobs.extend([
            ("silma-ai/silma-tts", assets / "silma", ["model.pt", "vocab.txt"]),
            ("charactr/vocos-mel-24khz", assets / "silma/vocos", ["config.yaml", "pytorch_model.bin"]),
        ])

    if needs_jais and args.ollama_cache:
        import_jais(args.ollama_cache, assets)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for task in [pool.submit(stage, *job) for job in jobs]:
            task.result()

    if not present(assets / "jais.gguf"):
        (assets / ".jais-source" / JAIS_FILE).replace(assets / "jais.gguf")
    if needs_tokenizer:
        shutil.copyfile(assets / ".jais-tokenizer" / "tokenizer.json", assets / "jais-tokenizer.json")
    if needs_piper:
        piper.mkdir(exist_ok=True)
        for voice in voices:
            target = piper / Path(voice).name
            if not present(target):
                shutil.copyfile(assets / ".piper-source" / voice, target)
    print(f"Local assets ready at {assets}")


if __name__ == "__main__":
    main()
