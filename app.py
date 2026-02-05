import io
import os
import re
import tempfile
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import gradio as gr
import numpy as np
from pydub import AudioSegment
from pydub.effects import normalize
from kokoro import KPipeline

MODEL_ID = os.environ.get("KOKORO_MODEL_ID", "hexgrad/Kokoro-82M")
DEFAULT_SAMPLE_RATE = 24000
MAX_CHARS_PER_CHUNK = 800

VOICE_OPTIONS = [
    "br_alex",
    "br_santa",
    "br_clara",
    "br_joao",
]

ENGLISH_WORDS = {
    "the",
    "and",
    "for",
    "you",
    "with",
    "this",
    "that",
    "from",
    "have",
    "are",
    "can",
    "will",
    "just",
    "like",
    "not",
    "your",
    "but",
    "about",
    "hello",
    "world",
}


def preprocess_markdown(text: str) -> str:
    text = re.sub(r"```[\s\S]*?```", " ", text)
    text = re.sub(r"`[^`]*`", " ", text)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*([-*+]\s+|\d+\.\s+)", "", text, flags=re.MULTILINE)
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r":[a-zA-Z0-9_+-]+:", " ", text)
    text = re.sub(r"[\*_~>#]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize_with_punctuation(text: str) -> List[str]:
    return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)


def detect_language_token(token: str) -> str:
    lower = token.lower()
    if lower in ENGLISH_WORDS:
        return "en"
    if re.search(r"[a-zA-Z]", token) and re.search(r"(tion|ing|th|sh|ch)$", lower):
        return "en"
    if "'" in token and re.search(r"[a-zA-Z]", token):
        return "en"
    return "pt"


def split_by_language(text: str) -> List[Tuple[str, str]]:
    tokens = tokenize_with_punctuation(text)
    if not tokens:
        return []

    segments: List[Tuple[str, str]] = []
    current_lang = detect_language_token(tokens[0])
    current_tokens = [tokens[0]]

    for token in tokens[1:]:
        lang = detect_language_token(token)
        if lang != current_lang and re.search(r"\w", token):
            segments.append((current_lang, " ".join(current_tokens)))
            current_lang = lang
            current_tokens = [token]
        else:
            current_tokens.append(token)

    segments.append((current_lang, " ".join(current_tokens)))
    return [(lang, normalize_spacing(seg)) for lang, seg in segments]


def normalize_spacing(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return text.strip()


def sentence_split(text: str) -> List[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def chunk_text(text: str, max_chars: int) -> List[str]:
    chunks: List[str] = []
    current = ""
    for sentence in sentence_split(text):
        if len(current) + len(sentence) + 1 <= max_chars:
            current = f"{current} {sentence}".strip()
        else:
            if current:
                chunks.append(current)
            if len(sentence) <= max_chars:
                current = sentence
            else:
                for i in range(0, len(sentence), max_chars):
                    chunks.append(sentence[i : i + max_chars])
                current = ""
    if current:
        chunks.append(current)
    return chunks


@dataclass
class BlendConfig:
    voice_a: str
    voice_b: str
    weight_b: float

    @property
    def weight_a(self) -> float:
        return 1.0 - self.weight_b


class KokoroSynthesizer:
    def __init__(self, model_id: str) -> None:
        self.pipeline = KPipeline(model_id=model_id)

    def synthesize(self, text: str, voice: str, lang: str) -> Tuple[np.ndarray, int]:
        result = self.pipeline(text, voice=voice, lang=lang)
        if isinstance(result, tuple) and len(result) == 2:
            audio, sample_rate = result
        else:
            audio = result
            sample_rate = DEFAULT_SAMPLE_RATE
        audio = np.asarray(audio, dtype=np.float32)
        return audio, sample_rate


def mix_audio(tracks: Sequence[np.ndarray], weights: Sequence[float]) -> np.ndarray:
    max_len = max(track.shape[0] for track in tracks)
    mixed = np.zeros(max_len, dtype=np.float32)
    for track, weight in zip(tracks, weights):
        if weight <= 0:
            continue
        padded = np.pad(track, (0, max_len - track.shape[0]))
        mixed += padded * weight
    peak = np.max(np.abs(mixed))
    if peak > 1:
        mixed = mixed / peak
    return mixed


def audio_to_segment(audio: np.ndarray, sample_rate: int) -> AudioSegment:
    pcm = np.int16(np.clip(audio, -1, 1) * 32767)
    return AudioSegment(
        pcm.tobytes(),
        frame_rate=sample_rate,
        sample_width=2,
        channels=1,
    )


def generate_audio(
    text: str,
    voice_a: str,
    voice_b: str,
    blend_pct: float,
    progress: gr.Progress,
) -> Tuple[str, str]:
    if not text.strip():
        raise gr.Error("Digite algum texto para gerar o áudio.")

    cleaned = preprocess_markdown(text)
    if not cleaned:
        raise gr.Error("O texto resultou vazio após a limpeza do Markdown.")

    blend = BlendConfig(voice_a=voice_a, voice_b=voice_b, weight_b=blend_pct / 100.0)
    pipeline = KokoroSynthesizer(MODEL_ID)

    segments = split_by_language(cleaned)
    if not segments:
        raise gr.Error("Não foi possível dividir o texto por idioma.")

    output_segments: List[AudioSegment] = []
    total_chunks = sum(len(chunk_text(seg, MAX_CHARS_PER_CHUNK)) for _, seg in segments)
    processed_chunks = 0

    for lang, segment in segments:
        chunks = chunk_text(segment, MAX_CHARS_PER_CHUNK)
        for chunk in chunks:
            processed_chunks += 1
            progress(
                processed_chunks / total_chunks,
                desc=f"Gerando {processed_chunks}/{total_chunks}...",
            )
            audio_tracks = []
            weights = []
            for voice, weight in [
                (blend.voice_a, blend.weight_a),
                (blend.voice_b, blend.weight_b),
            ]:
                if weight <= 0:
                    continue
                audio, sample_rate = pipeline.synthesize(chunk, voice=voice, lang=lang)
                audio_tracks.append(audio)
                weights.append(weight)
            if not audio_tracks:
                raise gr.Error("Nenhuma voz foi selecionada para gerar áudio.")
            mixed_audio = mix_audio(audio_tracks, weights)
            output_segments.append(audio_to_segment(mixed_audio, sample_rate))

    final_audio = sum(output_segments, AudioSegment.silent(duration=0))
    final_audio = normalize(final_audio)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_file:
        final_audio.export(tmp_file.name, format="mp3", bitrate="192k")
        mp3_path = tmp_file.name

    return mp3_path, mp3_path


def build_interface() -> gr.Blocks:
    with gr.Blocks() as demo:
        gr.Markdown("# Kokoro TTS com mistura de vozes")
        with gr.Row():
            with gr.Column():
                text_input = gr.Textbox(
                    label="Texto (Markdown permitido)",
                    lines=12,
                    placeholder="Cole seu texto aqui...",
                )
                voice_a = gr.Dropdown(
                    label="Voz base",
                    choices=VOICE_OPTIONS,
                    value=VOICE_OPTIONS[0],
                )
                voice_b = gr.Dropdown(
                    label="Voz secundária",
                    choices=VOICE_OPTIONS,
                    value=VOICE_OPTIONS[1],
                )
                blend_pct = gr.Slider(
                    label="Mistura da voz secundária (%)",
                    minimum=0,
                    maximum=100,
                    value=40,
                    step=5,
                )
                generate_btn = gr.Button("Gerar áudio")
            with gr.Column():
                audio_output = gr.Audio(label="Pré-visualização", type="filepath")
                file_output = gr.File(label="Download do MP3")

        generate_btn.click(
            fn=generate_audio,
            inputs=[text_input, voice_a, voice_b, blend_pct],
            outputs=[audio_output, file_output],
            show_progress=True,
        )

    return demo


demo = build_interface()

if __name__ == "__main__":
    demo.queue().launch()
