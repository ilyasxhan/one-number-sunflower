"""The code panel. It only shows lines that are really in sunflower.py."""
import io
import keyword
import tokenize

from PIL import Image, ImageDraw, ImageFont

from film.scene import SOURCE

SIZE, STEP, LEFT, TOP = 37, 50, 116, 1262
FONTS = "C:/Windows/Fonts/"
INK = {"plain": (214, 220, 232), "key": (240, 140, 120), "name": (128, 190, 255),
       "number": (255, 205, 105), "string": (160, 208, 140), "comment": (118, 130, 150)}


def visible_lines(start_text, count, angle=137.5):
    """Lines from the file, starting at the one that begins with start_text."""
    lines = SOURCE.splitlines()
    hits = [i for i, line in enumerate(lines) if line.startswith(start_text)]
    if len(hits) != 1:
        raise ValueError(f"{start_text!r} is not a unique line in sunflower.py")
    out = []
    for i in range(hits[0], min(hits[0] + count, len(lines))):
        line = lines[i]
        if line == "ANGLE = 137.5":
            line = f"ANGLE = {angle}"
        out.append((i + 1, line))
    return out


def colours(line):
    ink = [INK["plain"]] * len(line)
    try:
        previous = ""
        for t in tokenize.generate_tokens(io.StringIO(line.strip()).readline):
            pad = len(line) - len(line.lstrip())
            kind = None
            if t.type == tokenize.NUMBER:
                kind = "number"
            elif t.type == tokenize.STRING:
                kind = "string"
            elif t.type == tokenize.COMMENT:
                kind = "comment"
            elif t.type == tokenize.NAME and keyword.iskeyword(t.string):
                kind = "key"
            elif previous == "def":
                kind = "name"
            if kind:
                for c in range(t.start[1] + pad, t.end[1] + pad):
                    ink[c] = INK[kind]
            previous = t.string
    except (tokenize.TokenError, IndentationError):
        pass
    return ink


class Panel:
    """Typed code at one moment, plus where every character sits."""
    def __init__(self, first, count, res=1.0, number="137.5"):
        self.res, self.rows = res, visible_lines(first, count, number)
        self.font = ImageFont.truetype(FONTS + "consola.ttf", max(6, round(SIZE * res)))
        self.small = ImageFont.truetype(FONTS + "consola.ttf", max(5, round(24 * res)))
        self.wide = ImageFont.truetype(FONTS + "consola.ttf", SIZE).getlength("0")
        self.glyphs = []         # character, x, y, colour, row, in frame pixels
        for row, (_, line) in enumerate(self.rows):
            for c, (ch, ink) in enumerate(zip(line, colours(line))):
                if ch != " ":
                    self.glyphs.append((ch, LEFT + (c + .5) * self.wide, TOP + row * STEP, ink, row))

    def cursor(self, typed):
        """Position of the last typed character."""
        i = min(max(int(typed * len(self.glyphs)) - 1, 0), len(self.glyphs) - 1)
        return self.glyphs[i][1], self.glyphs[i][2], self.glyphs[i][4]

    def draw(self, layer, typed=1.0, alpha=1.0, shift=0.0, highlight=None, blink=False):
        r, pen = self.res, ImageDraw.Draw(layer)
        shown = int(round(typed * len(self.glyphs)))
        if shown == 0 or alpha <= 0:
            return
        last = self.glyphs[shown - 1]
        for row, (number, line) in enumerate(self.rows):
            y = (TOP + row * STEP + shift) * r
            if highlight and line.startswith(highlight):
                pen.rounded_rectangle([60*r, y - 25*r, 1020*r, y + 25*r], 8*r, (255, 190, 80, int(38*alpha)))
                pen.rectangle([60*r, y - 25*r, 65*r, y + 25*r], (255, 190, 80, int(255*alpha)))
            if row <= last[4] or typed >= 1:
                pen.text((100*r, y), str(number), (110, 122, 145, int(190*alpha)), self.small, anchor="rm")
        for ch, x, y, ink, _ in self.glyphs[:shown]:
            pen.text((x*r, (y + shift)*r), ch, ink + (int(238*alpha),), self.font, anchor="mm")
        if typed < 1:
            x, y = (last[1] + self.wide * .65) * r, (last[2] + shift) * r
            pen.rectangle([x, y - 19*r, x + 15*r, y + 19*r], (255, 214, 140, int(235*alpha)))
        elif blink:
            x = (LEFT + (len(self.rows[0][1]) + .1) * self.wide) * r
            pen.rectangle([x, (TOP - 19)*r, x + 3*r, (TOP + 19)*r], (255, 224, 170, int(255*alpha)))


def words(layer, text, y, size, alpha, res, weight="seguisb.ttf", colour=(250, 244, 232)):
    font = ImageFont.truetype(FONTS + weight, max(6, round(size * res)))
    if font.getlength(text) > 960 * res + 2:
        raise ValueError(f"Caption is too wide: {text!r}")
    ImageDraw.Draw(layer).text((540*res, y*res), text, colour + (int(255*alpha),), font, anchor="mm")
