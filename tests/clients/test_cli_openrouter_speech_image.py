"""OpenRouterClient.speech (Fish Audio voice clone) and generate_image (GPT Image)."""

from __future__ import annotations

import base64

import pytest

from app.media import probe
from app.openrouter import OpenRouterError, _split_for_tts

SPEECH = "/api/v1/audio/speech"
IMAGES = "/api/v1/images"
TRANSCRIPT = "Hi! That's a sample of the voice for voice generating pipeline. How are you?"
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


@pytest.fixture
def reference(tmp_path):
    path = tmp_path / "voice.mp3"
    path.write_bytes(b"ID3\x04fake reference voice")
    return path


# ----------------------------------------------------------------------------- speech
async def test_speech_body_clones_the_reference_voice(orc, router, reference, tmp_path):
    router.on("POST", SPEECH, router.bytes_reply(b"MP3-AUDIO", content_type="audio/mpeg"))
    out = tmp_path / "audio" / "narration.mp3"
    assert await orc.speech("The sky is blue.", out, reference_audio=reference, reference_text=TRANSCRIPT) == out
    (body,) = router.bodies("POST", SPEECH)
    expected_data = "data:audio/mpeg;base64," + base64.b64encode(reference.read_bytes()).decode()
    assert body == {
        "model": "fish-audio/s2.1-pro",
        "input": "The sky is blue.",
        "response_format": "mp3",
        "input_references": [
            {"type": "input_audio", "input_audio": {"data": expected_data, "format": "mp3"}},
            {"type": "text", "text": TRANSCRIPT},
        ],
    }
    assert "voice" not in body
    assert out.read_bytes() == b"MP3-AUDIO"


async def test_speech_wav_reference_uses_wav_mime_and_format(orc, router, tmp_path):
    ref = tmp_path / "Voice.WAV"
    ref.write_bytes(b"RIFF....WAVEfmt ")
    router.on("POST", SPEECH, router.bytes_reply(b"MP3", content_type="audio/mpeg"))
    await orc.speech("Hello.", tmp_path / "n.mp3", reference_audio=ref, reference_text=TRANSCRIPT)
    audio_ref = router.bodies("POST", SPEECH)[0]["input_references"][0]["input_audio"]
    assert audio_ref["format"] == "wav"
    assert audio_ref["data"].startswith("data:audio/wav;base64,")


async def test_speech_json_url_response_is_downloaded(orc, router, reference, tmp_path):
    router.on("POST", SPEECH, router.json_reply({"url": "https://cdn.example/tts/abc.mp3"}))
    router.on("GET", "https://cdn.example/tts/abc.mp3", router.bytes_reply(b"HOSTED-MP3", content_type="audio/mpeg"))
    out = await orc.speech("Hello.", tmp_path / "n.mp3", reference_audio=reference, reference_text=TRANSCRIPT)
    assert out.read_bytes() == b"HOSTED-MP3"
    (download,) = router.sent("GET", "https://cdn.example/tts/abc.mp3")
    assert "authorization" not in download.headers


async def test_speech_json_without_url_raises(orc, router, reference, tmp_path):
    router.on("POST", SPEECH, router.json_reply({"error": {"message": "voice reference rejected"}}))
    with pytest.raises(OpenRouterError, match="speech returned JSON without audio: voice reference rejected"):
        await orc.speech("Hello.", tmp_path / "n.mp3", reference_audio=reference, reference_text=TRANSCRIPT)
    assert not (tmp_path / "n.mp3").exists()


async def test_speech_empty_body_raises(orc, router, reference, tmp_path):
    router.on("POST", SPEECH, router.bytes_reply(b"", content_type="audio/mpeg"))
    with pytest.raises(OpenRouterError, match="speech returned an empty body"):
        await orc.speech("Hello.", tmp_path / "n.mp3", reference_audio=reference, reference_text=TRANSCRIPT)
    assert not (tmp_path / "n.mp3").exists()


async def test_speech_http_error_is_reported(orc, router, reference, tmp_path):
    router.on("POST", SPEECH, router.json_reply({"error": {"message": "text too long"}}, status=400))
    with pytest.raises(OpenRouterError, match="POST audio/speech -> HTTP 400: text too long"):
        await orc.speech("Hello.", tmp_path / "n.mp3", reference_audio=reference, reference_text=TRANSCRIPT)


async def test_long_text_is_voiced_in_chunks_and_joined(orc, router, reference, media, tmp_path):
    sentences = [f"Sentence {i:02d} adds one more small fact about sunlight and the sky." for i in range(15)]
    normal = " ".join(sentences)
    giant = " ".join(["word"] * 400) + "."  # one 2000-character sentence: needs the hard split
    text = normal + " " + giant
    assert len(normal) <= 1200 < len(giant)

    durations = [1.0, 1.5, 2.0]
    clips = [media.mp3(f"chunk{i}.mp3", seconds, freq=300 + 100 * i) for i, seconds in enumerate(durations)]
    router.on("POST", SPEECH, *[router.bytes_reply(clip.read_bytes(), content_type="audio/mpeg") for clip in clips])

    out_dir = tmp_path / "audio"
    out = await orc.speech(text, out_dir / "narration.mp3", reference_audio=reference, reference_text=TRANSCRIPT)

    bodies = router.bodies("POST", SPEECH)
    inputs = [body["input"] for body in bodies]
    assert inputs == _split_for_tts(text, 1200)
    assert len(inputs) == 3
    assert inputs[0] == normal  # sentence boundary
    assert all(len(chunk) <= 1200 for chunk in inputs)
    assert set(inputs[1].split()) == {"word"}  # the giant sentence is cut on a space, not mid-word
    assert inputs[1] + " " + inputs[2] == giant
    assert all(body["input_references"] == bodies[0]["input_references"] for body in bodies)  # same voice

    assert out.is_file()
    info = await probe(out)
    gaps = 0.25 * (len(durations) - 1)  # concat_audio pads between chunks
    assert info.duration == pytest.approx(sum(durations) + gaps, abs=0.25)
    assert sorted(p.name for p in out_dir.iterdir()) == ["narration.mp3"]  # chunk files removed


# ----------------------------------------------------------------------------- images
async def test_image_request_body(orc, router, tmp_path):
    router.on("POST", IMAGES, router.json_reply({"data": [{"b64_json": base64.b64encode(PNG).decode()}]}))
    await orc.generate_image("A lighthouse at dawn", tmp_path / "p.png")
    await orc.generate_image("A lighthouse at dawn", tmp_path / "q.png", aspect_ratio="1:1", quality="low")
    first, second = router.bodies("POST", IMAGES)
    assert first == {
        "model": "openai/gpt-image-2.5-sunburst",
        "prompt": "A lighthouse at dawn",
        "n": 1,
        "aspect_ratio": "16:9",
        "quality": "high",
        "output_format": "png",
        "response_format": "url",
    }
    assert (second["aspect_ratio"], second["quality"]) == ("1:1", "low")


async def test_image_b64_json_response_is_decoded(orc, router, tmp_path):
    router.on("POST", IMAGES, router.json_reply({"data": [{"b64_json": base64.b64encode(PNG).decode()}],
                                                "usage": {"cost": 0.19}}))
    out = tmp_path / "photos" / "p.png"
    result = await orc.generate_image("prompt", out)
    assert out.read_bytes() == PNG
    assert result == {"url": None, "expires_at": None, "cost": 0.19}
    assert len(router.requests) == 1


async def test_image_url_response_is_downloaded(orc, router, tmp_path):
    url = "https://images.example/gen/abc.png"
    router.on("POST", IMAGES, router.json_reply({"data": [{"url": url}], "expires_at": 1_900_000_000,
                                                "usage": {"cost": 0.21}}))
    router.on("GET", url, router.bytes_reply(PNG, content_type="image/png"))
    out = tmp_path / "p.png"
    result = await orc.generate_image("prompt", out)
    assert out.read_bytes() == PNG
    assert result == {"url": url, "expires_at": 1_900_000_000, "cost": 0.21}
    assert "authorization" not in router.sent("GET", url)[0].headers


async def test_image_b64_is_preferred_over_url(orc, router, tmp_path):
    url = "https://images.example/gen/abc.png"
    router.on("POST", IMAGES, router.json_reply({"data": [{"url": url, "b64_json": base64.b64encode(PNG).decode()}]}))
    result = await orc.generate_image("prompt", tmp_path / "p.png")
    assert (tmp_path / "p.png").read_bytes() == PNG
    assert result["url"] == url
    assert router.sent("GET", url) == []


async def test_image_without_data_raises(orc, router, tmp_path):
    router.on("POST", IMAGES, router.json_reply({"data": [], "error": {"message": "safety system"}}))
    with pytest.raises(OpenRouterError, match="image generation returned no image: safety system"):
        await orc.generate_image("prompt", tmp_path / "p.png")


async def test_image_item_without_url_or_b64_raises(orc, router, tmp_path):
    router.on("POST", IMAGES, router.json_reply({"data": [{"revised_prompt": "x"}]}))
    with pytest.raises(OpenRouterError, match="neither url nor b64_json"):
        await orc.generate_image("prompt", tmp_path / "p.png")


@pytest.mark.parametrize(("status", "retried"), [(429, True), (502, True), (503, True), (500, False), (504, False)])
async def test_image_retry_statuses(orc, router, clock, tmp_path, status, retried):
    router.on("POST", IMAGES, router.json_reply({"error": {"message": "busy"}}, status=status),
              router.json_reply({"data": [{"b64_json": base64.b64encode(PNG).decode()}]}))
    if retried:
        await orc.generate_image("prompt", tmp_path / "p.png")
        assert len(router.requests) == 2
    else:
        with pytest.raises(OpenRouterError, match=f"HTTP {status}"):
            await orc.generate_image("prompt", tmp_path / "p.png")
        assert len(router.requests) == 1
