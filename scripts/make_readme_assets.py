"""Build docs/assets/gameplay.gif, the README's gameplay GIF, from a game played back in the replay viewer.

    python scripts/make_readme_assets.py [--frames 150] [--width 960]

The GIF is a real game: four built-in bots (hard) on a 14x14 Continents map, recorded with the replay recorder
and played back in polygym/viz/viewer.html, which a headless Chrome or Edge screenshots frame by frame through the
DevTools protocol. Needs Chrome or Edge, Pillow and the `websockets` package.
"""
import argparse
import asyncio
import base64
import io
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "docs", "assets")
sys.path.insert(0, ROOT)

GAME = dict(tribes=["bardur", "imperius", "xinxi", "oumaji"], seed=4, max_turns=30, map_width=14,
            map_preset="continents", difficulty="hard")
VIEWPORT = (1280, 900)


# ------------------------------------------------------------------------------------------------------------
# Headless browser through the DevTools protocol
# ------------------------------------------------------------------------------------------------------------
def find_browser():
    for p in (os.environ.get("CHROME"), shutil.which("chrome"), shutil.which("google-chrome"),
              shutil.which("chromium"), shutil.which("msedge"),
              r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"):
        if p and os.path.exists(p):
            return p
    sys.exit("Chrome or Edge not found (set CHROME=/path/to/chrome)")


class Browser:
    def __init__(self, width, height, scale=1.0, dark=True):
        self.width, self.height, self.scale, self.dark = width, height, scale, dark
        self.profile = tempfile.mkdtemp(prefix="polygym-chrome-")
        self.port = 9300 + random.randrange(600)
        self.proc = subprocess.Popen([find_browser(), "--headless=new", f"--remote-debugging-port={self.port}",
                                      f"--user-data-dir={self.profile}", "--remote-allow-origins=*",
                                      "--hide-scrollbars", "--no-first-run", "--disable-gpu",
                                      f"--window-size={width},{height}", "about:blank"],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.msg_id = 0

    async def __aenter__(self):
        import websockets
        for _ in range(100):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json/list", timeout=1) as r:
                    pages = [t for t in json.load(r) if t.get("type") == "page"]
                if pages:
                    break
            except OSError:
                pass
            time.sleep(0.1)
        else:
            raise RuntimeError("the browser did not start")
        self.ws = await websockets.connect(pages[0]["webSocketDebuggerUrl"], max_size=None)
        await self.cmd("Page.enable")
        await self.cmd("Emulation.setDeviceMetricsOverride", width=self.width, height=self.height,
                       deviceScaleFactor=self.scale, mobile=False)
        await self.cmd("Emulation.setEmulatedMedia", features=[
            {"name": "prefers-color-scheme", "value": "dark" if self.dark else "light"}])
        return self

    async def __aexit__(self, *exc):
        await self.ws.close()
        self.proc.terminate()
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        shutil.rmtree(self.profile, ignore_errors=True)

    async def cmd(self, method, **params):
        self.msg_id += 1
        mid = self.msg_id
        await self.ws.send(json.dumps({"id": mid, "method": method, "params": params}))
        while True:
            msg = json.loads(await self.ws.recv())
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})

    async def goto(self, path):
        url = "file:///" + os.path.abspath(path).replace("\\", "/")
        await self.cmd("Page.navigate", url=url)
        for _ in range(200):
            state = await self.eval("document.readyState")
            if state == "complete":
                break
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.3)

    async def eval(self, expr):
        r = await self.cmd("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in r:
            raise RuntimeError(f"JS error in {expr!r}: {r['exceptionDetails']}")
        return r.get("result", {}).get("value")

    async def screenshot(self, clip=None):
        from PIL import Image
        params = {"format": "png"}
        if clip:
            params["clip"] = dict(clip, scale=1)
        r = await self.cmd("Page.captureScreenshot", **params)
        return Image.open(io.BytesIO(base64.b64decode(r["data"]))).convert("RGB")


# ------------------------------------------------------------------------------------------------------------
# Gameplay GIF
# ------------------------------------------------------------------------------------------------------------
def record_game(path):
    from polygym.viz import play_bot_game
    rec = play_bot_game(GAME["tribes"], seed=GAME["seed"], max_turns=GAME["max_turns"],
                        map_width=GAME["map_width"], map_preset=GAME["map_preset"], difficulty=GAME["difficulty"])
    rec.save_html(path, "PolyGym: four bots on a Continents map")
    return len(rec.frames)


def sample_frames(n_frames, n_out):
    """Evenly spaced frame indices, always including the first and last."""
    if n_frames <= n_out:
        return list(range(n_frames))
    step = (n_frames - 1) / (n_out - 1)
    return sorted({round(i * step) for i in range(n_out)})


async def capture_frames(html, n_frames, n_out):
    w, h = VIEWPORT
    async with Browser(w, h) as b:
        await b.goto(html)
        await b.eval("document.querySelector('[data-tab=players]').click();"
                     "document.getElementById('speed').parentElement.style.display='none'")   # one row of controls
        rect = await b.eval("(()=>{const r=document.querySelector('main').getBoundingClientRect();"
                            "return {x:r.left,y:r.top,width:r.width,height:Math.min(r.height,%d-r.top)}})()" % h)
        images = []
        for f in sample_frames(n_frames, n_out):
            await b.eval("(async()=>{setFrame(%d);await new Promise(r=>requestAnimationFrame(()=>"
                         "requestAnimationFrame(r)));return 1})()" % f)
            images.append(await b.screenshot(clip=rect))
        return images


def save_gif(images, path, width, fps=10, hold_last=2.5):
    from PIL import Image
    scale = width / images[0].width
    size = (width, round(images[0].height * scale))
    frames = [im.resize(size, Image.LANCZOS) for im in images]
    # one palette for the whole animation keeps colours steady and the file small
    palette = frames[len(frames) // 2].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    paletted = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    durations = [round(1000 / fps)] * len(paletted)
    durations[-1] = round(hold_last * 1000)
    paletted[0].save(path, save_all=True, append_images=paletted[1:], duration=durations, loop=0,
                     optimize=True, disposal=1)
    return os.path.getsize(path)


def make_gif(n_out=150, width=960):
    os.makedirs(OUT, exist_ok=True)
    build = os.path.join(ROOT, "build", "readme_assets")
    os.makedirs(build, exist_ok=True)
    html = os.path.join(build, "game.html")
    n = record_game(html)
    images = asyncio.run(capture_frames(html, n, n_out))
    images[0].save(os.path.join(build, "first_frame.png"))
    path = os.path.join(OUT, "gameplay.gif")
    size = save_gif(images, path, width)
    print(f"gameplay.gif: {len(images)} frames from a {n}-frame game, {images[0].width}x{images[0].height} "
          f"captured, {width} px wide, {size / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=150, help="frames in the GIF")
    ap.add_argument("--width", type=int, default=960, help="GIF width in pixels")
    args = ap.parse_args()
    make_gif(args.frames, args.width)


if __name__ == "__main__":
    main()
