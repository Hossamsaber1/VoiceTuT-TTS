import base64
import os
import time

import pytest

from voicetut_tts import server


def test_prune_outputs_removes_only_old_generated_files(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_OUT_DIR", str(tmp_path))
    old = tmp_path / "voicetut-old.wav"
    new = tmp_path / "voicetut-new.wav"
    other = tmp_path / "notes.txt"
    for f in (old, new, other):
        f.write_bytes(b"x")
    now = time.time()
    os.utime(old, (now - 7200, now - 7200))
    os.utime(other, (now - 7200, now - 7200))
    assert server.prune_outputs(max_age=3600, now=now) == 1
    assert not old.exists() and new.exists() and other.exists()


def test_basic_auth_rejects_bad_credentials():
    pytest.importorskip("starlette")
    pytest.importorskip("httpx")
    from starlette.applications import Starlette
    from starlette.middleware import Middleware
    from starlette.responses import PlainTextResponse
    from starlette.routing import Route
    from starlette.testclient import TestClient

    app = Starlette(routes=[Route("/", lambda r: PlainTextResponse("ok")),
                            Route("/healthz", lambda r: PlainTextResponse("up"))],
                    middleware=[Middleware(server.BasicAuth, credentials="hossam:s3cret")])
    client = TestClient(app)
    good = "Basic " + base64.b64encode(b"hossam:s3cret").decode()
    bad = "Basic " + base64.b64encode(b"hossam:wrong").decode()

    assert client.get("/").status_code == 401
    assert "Basic" in client.get("/").headers["www-authenticate"]
    assert client.get("/", headers={"Authorization": bad}).status_code == 401
    assert client.get("/", headers={"Authorization": good}).text == "ok"
    assert client.get("/healthz").text == "up"


@pytest.mark.parametrize("value", ["nopassword", ":x", "user:"])
def test_basic_auth_requires_user_and_password(value):
    with pytest.raises(ValueError):
        server.BasicAuth(lambda *a: None, credentials=value)


def test_web_ui_sends_every_input_the_api_expects():
    """The web UI's payload() and the server's endpoint must list the same inputs; a mismatch
    makes every generation fail with "didn't receive enough input values"."""
    import inspect
    import re
    from pathlib import Path

    api_ts = Path(__file__).resolve().parents[1] / "web" / "src" / "api.ts"
    if not api_ts.exists():
        pytest.skip("web sources not available")
    body = re.search(r"function payload\(r: SynthRequest\): unknown\[\] \{\s*return \[(.*?)\];", api_ts.read_text(encoding="utf-8"), re.S).group(1)
    # one top-level item per line ("r.text,", "r.takes ?? null, // ...")
    items = [l for l in body.splitlines() if l.strip() and not l.strip().startswith("//")]
    for fn in (server.api_synthesize, server.api_stream):
        params = [p for p in inspect.signature(fn).parameters if p != "progress"]
        assert len(items) == len(params)


class OutOfMemoryError(RuntimeError):            # same name as torch.OutOfMemoryError
    pass


@pytest.fixture
def mock_server(monkeypatch):
    pytest.importorskip("gradio")
    server.load_tts(mock=True)
    return server


ARGS = ("نص تجريبي", "arz", "speaker", None, None, "", 8, 2.0, 1.0, True, 1, 1.0, 1)


@pytest.mark.parametrize("endpoint", ["synthesize", "stream"])
@pytest.mark.parametrize("error, expected", [
    (OutOfMemoryError("CUDA out of memory. Tried to allocate 14.00 MiB"), "ذاكرة كارت الشاشة"),
    (KeyError("boom"), "KeyError"),
])
def test_generation_failures_reach_the_ui_as_a_clear_arabic_message(mock_server, monkeypatch,
                                                                     endpoint, error, expected):
    import gradio as gr

    def fail(*a, **k):
        raise error
        yield                                     # a generator for the streaming path

    target = "_gpu_synthesize" if endpoint == "synthesize" else "_gpu_stream"
    monkeypatch.setattr(server, target, fail)
    speaker = server._STATE["tts"].registry.all()[0].speaker_id if server._STATE["tts"].registry else None
    args = (ARGS[0], ARGS[1], ARGS[2], speaker) + ARGS[4:]
    with pytest.raises(gr.Error) as info:
        if endpoint == "synthesize":
            server.api_synthesize(*args)
        else:
            list(server.api_stream(*args))
    assert expected in str(info.value.message)


def test_user_errors_pass_through_unchanged(mock_server):
    import gradio as gr
    with pytest.raises(gr.Error) as info:
        server.api_synthesize("", *ARGS[1:])
    assert "اكتب النص" in str(info.value.message)


def test_status_reports_idle_busy_and_queue():
    class Q:
        queue = [object(), object()]

    class Demo:
        class _queue:
            event_queue_per_concurrency_id = {"tts": Q()}

    server.CURRENT_JOB = None
    idle = server.server_status(Demo())
    assert idle["busy"] is False and idle["queue_size"] == 2
    assert set(idle) >= {"busy", "queue_size", "job", "server_started_at"}
    job = server._new_job("stream", "abc")
    busy = server.server_status(None)
    assert busy["busy"] is True and busy["queue_size"] is None
    assert busy["job"]["id"] == job["id"] and busy["job"]["stage"] == "preparing"
    assert not any(k.startswith("_") for k in busy["job"])
    server._end_job(job, "done")
    after = server.server_status(None)
    assert after["busy"] is False and after["job"]["stage"] == "done"


def test_progress_events_drive_the_job_eta_and_the_progress_bar():
    clock = iter([0, 0, 10, 10, 20, 20, 20, 20, 21, 21])
    bars = []
    job = server._new_job("synthesize", "x" * 100)
    track = server._track(job, lambda p, desc=None: bars.append((p, desc)), now=lambda: next(clock))
    track({"stage": "planned", "chunks_total": 2, "takes": 2})
    for chunk in (1,):
        for take in (1, 2):
            track({"stage": "take", "chunk": chunk, "chunks_total": 2, "take": take, "takes": 2})
            track({"stage": "take_done", "chunk": chunk, "chunks_total": 2, "take": take, "takes": 2,
                   "score": 0.6 + take / 10})
    assert job["last_score"] == 0.8 and job["eta_seconds"] == 20.0     # 10 s per take, 2 left
    track({"stage": "checking", "chunk": 2, "chunks_total": 2, "take": 1, "takes": 2})
    track({"stage": "chunk_done", "chunk": 2, "audio_seconds": 7.5})
    track({"stage": "finishing"})
    assert job["audio_seconds_done"] == 7.5 and job["stage"] == "finishing"
    descs = [d for _, d in bars]
    assert bars[0] == ((0, 4), "بيجهّز النص")
    assert "جملة 1 من 2 · محاولة 2 من 2" in descs and "بيقارن بالصوت المرجعي" in descs
    assert bars[-1] == ((2, 4), "بيجمّع الصوت")
    server._end_job(job, "done")


def test_progress_desc_without_takes():
    assert server.progress_desc({"stage": "generating", "chunk": 3, "chunks_total": 8, "take": 1,
                                 "takes": 1}) == "جملة 3 من 8"
    assert server.progress_desc({"stage": "loading"}) == "بيحمّل الموديل"


def test_generation_reports_progress_and_ends_the_job(mock_server):
    bars = []
    tts = server._STATE["tts"]
    speaker = tts.registry.all()[0].speaker_id
    server.api_synthesize("جملة أولى. جملة تانية.", "arz", "speaker", speaker, None, "", 8, 2.0, 1.0,
                          True, 1, 1.0, 1, lambda p, desc=None: bars.append((p, desc)))
    assert bars and bars[-1][1] == "بيجمّع الصوت"
    status = server.server_status()
    assert status["busy"] is False and status["job"]["stage"] == "done"
    assert status["job"]["audio_seconds_done"] > 0


def test_a_failed_generation_ends_the_job_as_error(mock_server, monkeypatch):
    import gradio as gr
    tts = server._STATE["tts"]

    def boom(*a, **k):
        raise RuntimeError("x")
    monkeypatch.setattr(tts, "synthesize", boom)
    with pytest.raises(gr.Error):
        server.api_synthesize("نص", "arz", "speaker", tts.registry.all()[0].speaker_id, *ARGS[4:])
    assert server.server_status()["busy"] is False and server.server_status()["job"]["stage"] == "error"


def test_status_route_is_served():
    pytest.importorskip("starlette")
    pytest.importorskip("httpx")
    from starlette.applications import Starlette
    from starlette.testclient import TestClient
    app = Starlette()
    server.install_ui_routes(app)
    r = TestClient(app).get("/status")
    assert r.status_code == 200 and set(r.json()) >= {"busy", "queue_size", "job", "server_started_at"}


def test_pasted_pdf_glyphs_are_plain_letters_before_generation():
    assert server._check_text("  اﻟﺴﻼم ﻋﻠﻴﻜﻢ ") == "السلام عليكم"
