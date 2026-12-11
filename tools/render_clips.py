"""Render short explainer clips for Viva topics with Pillow and ffmpeg.

Manim needs pangocairo headers that are not installable here or on the app host,
so the clips are drawn directly: shapes, arrows and labels that appear in
sequence, piped into ffmpeg. Output is committed to the repo and played by the
app, which falls back to the static topic view when a clip is missing.
"""
import math
import os
import subprocess

from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1280, 720, 30
BG = (11, 11, 15)
INK = (240, 240, 245)
MUTED = (148, 148, 162)
DIM = (34, 34, 44)
ACCENT = (110, 190, 255)
GREEN = (120, 220, 160)
AMBER = (250, 200, 110)
FONT_DIR = "/usr/share/fonts/truetype/dejavu"


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(os.path.join(FONT_DIR, name), size)
    except Exception:
        return ImageFont.load_default()


def ease(t):
    return 1 - (1 - max(0.0, min(1.0, t))) ** 3


def blend(colour, alpha):
    return tuple(int(c * alpha + b * (1 - alpha)) for c, b in zip(colour, BG))


def text(draw, xy, body, size=22, colour=INK, alpha=1.0, anchor="la", bold=False):
    if alpha <= 0.01:
        return
    draw.text(xy, body, font=font(size, bold), fill=blend(colour, alpha), anchor=anchor)


def dot(draw, xy, r, colour, alpha=1.0):
    if alpha <= 0.01:
        return
    x, y = xy
    draw.ellipse((x - r, y - r, x + r, y + r), fill=blend(colour, alpha))


def box(draw, xy, outline, alpha=1.0, width=2, radius=12, fill=None):
    if alpha <= 0.01:
        return
    if fill:
        draw.rounded_rectangle(xy, radius=radius, fill=blend(fill, alpha))
    draw.rounded_rectangle(xy, radius=radius, outline=blend(outline, alpha), width=width)


def arrow(draw, start, end, colour, alpha=1.0, width=3):
    if alpha <= 0.01:
        return
    x0, y0 = start
    x1, y1 = end
    x1e, y1e = x0 + (x1 - x0) * alpha, y0 + (y1 - y0) * alpha
    draw.line([(x0, y0), (x1e, y1e)], fill=blend(colour, alpha), width=width)
    if alpha > 0.9:
        ang = math.atan2(y1 - y0, x1 - x0)
        for side in (0.5, -0.5):
            draw.line([(x1, y1), (x1 - 13 * math.cos(ang - side), y1 - 13 * math.sin(ang - side))],
                      fill=blend(colour, alpha), width=width)


class Scene:
    def __init__(self, seconds, heading, subheading, captions):
        self.seconds = seconds
        self.heading = heading
        self.subheading = subheading
        self.captions = captions
        self.beats = []

    def beat(self, start, dur, fn):
        self.beats.append((start, dur, fn))

    def frame(self, t):
        img = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(img)
        for x in range(0, W, 48):
            draw.line([(x, 0), (x, H)], fill=(16, 16, 22))
        for y in range(0, H, 48):
            draw.line([(0, y), (W, y)], fill=(16, 16, 22))
        intro = ease(min(1.0, t / 0.7))
        text(draw, (48, 42), self.heading, 36, INK, intro, bold=True)
        draw.line([(48, 96), (48 + 260 * intro, 96)], fill=blend(ACCENT, intro), width=3)
        text(draw, (48, 108), self.subheading, 19, MUTED, intro)
        for start, dur, fn in self.beats:
            if t >= start:
                fn(draw, ease(min(1.0, (t - start) / dur)), t)
        for start, end, line in self.captions:
            if start <= t < end:
                alpha = min(ease((t - start) / 0.4), ease((end - t) / 0.4))
                draw.line([(48, 636), (W - 48, 636)], fill=blend(DIM, 1.0), width=2)
                text(draw, (48, 652), line, 23, INK, alpha)
        return img


def light_reactions():
    s = Scene(24.0, "The light reactions", "In the thylakoid membrane, drawn from the material", [
        (1.0, 5.0, "Light is absorbed by chlorophyll in the membrane"),
        (5.0, 9.5, "The excited electron travels along the transport chain"),
        (9.5, 14.0, "Energy from that trip pumps protons into the thylakoid space"),
        (14.0, 19.0, "Protons flow back through ATP synthase, and ATP is made"),
        (19.0, 24.0, "Water is split to replace the electron, and oxygen leaves"),
    ])

    def bands(d, a, t):
        box(d, (80, 214, 1200, 246), ACCENT, a, width=3, fill=(26, 40, 62))
        box(d, (80, 486, 1200, 518), ACCENT, a, width=3, fill=(26, 40, 62))
        text(d, (80, 182), "thylakoid space", 18, MUTED, a)
        text(d, (80, 530), "stroma", 18, MUTED, a)

    s.beat(1.0, 0.9, bands)

    def photon(d, a, t):
        arrow(d, (232, 140), (232, 210), AMBER, a)
        text(d, (252, 148), "light", 20, AMBER, a)

    s.beat(2.0, 0.8, photon)

    def pigment(d, a, t):
        box(d, (160, 320, 390, 392), GREEN, a, width=2, fill=(24, 52, 38))
        text(d, (275, 356), "chlorophyll", 22, GREEN, a, anchor="mm")

    s.beat(2.8, 0.8, pigment)

    def electron(d, a, t):
        p = max(0.0, min(1.0, (t - 5.0) / 4.2))
        if p <= 0:
            return
        dot(d, (400 + p * 470, 356), 10, AMBER, a)
        text(d, (400, 316), "excited electron", 19, AMBER, a)

    s.beat(5.0, 0.2, electron)

    def protons(d, a, t):
        for i in range(5):
            dot(d, (940, 262 + i * 32), 7, ACCENT, a)
        text(d, (884, 196), "H+ in", 19, ACCENT, a)

    s.beat(9.5, 0.9, protons)

    def synthase(d, a, t):
        box(d, (1010, 246, 1112, 486), ACCENT, a, width=2, fill=(38, 40, 62))
        text(d, (1061, 366), "ATP", 20, INK, a, anchor="mm")
        text(d, (1061, 392), "synthase", 17, MUTED, a, anchor="mm")

    s.beat(13.0, 0.9, synthase)

    def products(d, a, t):
        box(d, (1130, 540, 1224, 590), GREEN, a, width=2, fill=(24, 52, 38))
        text(d, (1177, 565), "ATP", 20, GREEN, a, anchor="mm")
        text(d, (1130, 600), "and NADPH", 18, GREEN, a)

    s.beat(16.0, 0.9, products)

    def water(d, a, t):
        arrow(d, (232, 560), (232, 522), ACCENT, a)
        text(d, (150, 566), "water split", 19, ACCENT, a)
        text(d, (150, 592), "oxygen leaves", 19, MUTED, a)

    s.beat(19.0, 0.9, water)
    return s


def calvin_cycle():
    s = Scene(24.0, "The Calvin cycle", "In the stroma, no light needed directly", [
        (1.0, 6.0, "Carbon dioxide enters and rubisco attaches it to RuBP"),
        (6.0, 11.0, "The unstable six-carbon compound splits into two three-carbon molecules"),
        (11.0, 16.0, "ATP and NADPH from the light reactions reduce them"),
        (16.0, 20.0, "Most of the product rebuilds RuBP and keeps the cycle turning"),
        (20.0, 24.0, "A small fraction leaves as sugar"),
    ])
    cx, cy, r = 660, 360, 130

    def ring(d, a, t):
        steps = 72
        for i in range(int(steps * a)):
            ang = -math.pi / 2 + (i / steps) * 2 * math.pi
            dot(d, (cx + r * math.cos(ang), cy + r * math.sin(ang)), 4, ACCENT)

    s.beat(1.0, 1.4, ring)

    def co2(d, a, t):
        arrow(d, (200, cy), (cx - r - 18, cy), AMBER, a)
        text(d, (150, cy - 34), "CO2", 24, AMBER, a)

    s.beat(2.4, 0.9, co2)

    def rubisco(d, a, t):
        box(d, (cx - 105, cy - 40, cx + 105, cy + 40), GREEN, a, width=2, fill=(24, 52, 38))
        text(d, (cx, cy), "rubisco", 24, GREEN, a, anchor="mm")

    s.beat(3.4, 0.9, rubisco)

    def rubp(d, a, t):
        text(d, (cx, cy - r - 46), "RuBP, a five-carbon sugar", 19, MUTED, a, anchor="mm")

    s.beat(4.4, 0.9, rubp)

    def split(d, a, t):
        text(d, (cx, cy + 150), "splits into two three-carbon molecules", 19, INK, a, anchor="mm")
        for dx in (-70, 70):
            box(d, (cx + dx - 52, cy + 172, cx + dx + 52, cy + 224), ACCENT, a, width=2, fill=(32, 42, 62))
            text(d, (cx + dx, cy + 198), "3-C", 19, INK, a, anchor="mm")

    s.beat(6.0, 1.0, split)

    def atp(d, a, t):
        arrow(d, (330, 596), (cx - 210, cy + 198), GREEN, a)
        text(d, (150, 588), "ATP + NADPH", 19, GREEN, a)

    s.beat(11.0, 0.9, atp)

    def out(d, a, t):
        arrow(d, (cx + 140, cy + 198), (cx + 330, cy + 198), GREEN, a)
        text(d, (cx + 346, cy + 180), "sugar", 20, GREEN, a)
        text(d, (cx + 346, cy + 206), "leaves the cycle", 17, MUTED, a)

    s.beat(20.0, 0.9, out)
    return s


def chloroplast():
    s = Scene(22.0, "Where it happens: the chloroplast", "The organelle the material starts from", [
        (1.0, 6.0, "Two membranes wrap the whole organelle"),
        (6.0, 11.0, "Inside, thylakoids stack into grana, and chlorophyll sits in them"),
        (11.0, 16.0, "The fluid around the stacks is the stroma"),
        (16.0, 22.0, "Light reactions happen in the membrane, sugar is built in the stroma"),
    ])

    def outer(d, a, t):
        d.rounded_rectangle((150, 170, 1130, 600), radius=70, outline=blend(ACCENT, a), width=3)
        text(d, (176, 140), "outer and inner membrane", 18, MUTED, a)

    s.beat(1.0, 1.0, outer)

    def grana(d, a, t):
        for stack in range(3):
            x = 230 + stack * 150
            for i in range(6):
                box(d, (x, 230 + i * 26, x + 110, 248 + i * 26), GREEN, a, width=2, fill=(24, 52, 38))
        text(d, (230, 430), "grana: stacked thylakoids", 19, GREEN, a)
        text(d, (230, 458), "chlorophyll sits in these membranes", 17, MUTED, a)

    s.beat(6.0, 1.0, grana)

    def stroma(d, a, t):
        text(d, (760, 300), "stroma", 24, ACCENT, a)
        text(d, (760, 336), "the fluid around the stacks,", 18, MUTED, a)
        text(d, (760, 362), "where the Calvin cycle builds sugar", 18, MUTED, a)

    s.beat(11.0, 0.9, stroma)

    def split(d, a, t):
        text(d, (760, 440), "membrane: light reactions", 19, AMBER, a)
        text(d, (760, 468), "stroma: sugar", 19, GREEN, a)

    s.beat(16.0, 0.9, split)
    return s


SCENES = {"light-reactions": light_reactions, "calvin-cycle": calvin_cycle, "chloroplast": chloroplast}


def render(name, out_dir):
    scene = SCENES[name]()
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{name}.mp4")
    cmd = ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "27", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for i in range(int(scene.seconds * FPS)):
        proc.stdin.write(scene.frame(i / FPS).tobytes())
    proc.stdin.close()
    proc.wait()
    return out


if __name__ == "__main__":
    target = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static", "clips")
    for name in SCENES:
        path = render(name, target)
        print(path, round(os.path.getsize(path) / 1e6, 2), "MB")
