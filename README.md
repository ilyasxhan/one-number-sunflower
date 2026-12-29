# One Number

A sunflower drawn with Python. One angle, **137.5°**, places all 800 seeds, 34 petals and 3 leaves.

![Three moments from the film: the flower growing from code, the finished flower at 137.5 degrees, and the broken pattern at 137.0 degrees](docs/film.jpg)

## Run it

You need Python 3.

```
pip install -r requirements.txt
python sunflower.py
```

The flower opens as a picture and is saved as `sunflower.png`.

## Break it

Open `sunflower.py`, change one line, and run it again:

```python
ANGLE = 137.0
```

![The picture sunflower.py draws at 137.5 degrees, next to the one it draws at 137.0 degrees](docs/compare.png)

Half a degree is enough. The seeds line up into arms with gaps between them, and the petals bunch together.

More to try:

| Change | What happens |
|---|---|
| `ANGLE = 120` | The seeds collapse into 3 straight lines |
| `ANGLE = 90` | 4 straight lines |
| `ANGLE = 137.6` | The seeds curl into arms again |
| `SEEDS = 200` | The same pattern, easier to follow |

## Why it works

Each new seed turns 137.5° from the last one and sits a little further out:

```python
r = np.sqrt(k / SEEDS)
x = r * np.cos(turn(k))
y = r * np.sin(turn(k))
```

An angle that divides a circle neatly, such as 90°, keeps sending seeds back to the same few directions.
The *golden angle*, about 137.508°, avoids that better than any other, so the seeds spread out evenly.
Real sunflowers grow in a very similar pattern.

## What is in here

| Path | What it is |
|---|---|
| `sunflower.py` | The whole flower in about 100 lines. Start here |
| `film/` | The code that made the video |
| `tests/` | Checks for both |

The video uses the same seed, petal, stem and leaf functions as `sunflower.py`. The code in `film/` adds the
light, shadows, movement and sound. The code typed on screen is read from the real file. The opening is a real
screen recording of VS Code.

## Make the film

This part needs Windows, because it uses the Consolas and Segoe UI fonts, and [FFmpeg](https://ffmpeg.org).

```
pip install -r requirements-film.txt
python -m film.render frames
python -m film.sound sound.wav
ffmpeg -framerate 60 -i frames/%05d.png -i sound.wav -c:v libx264 -crf 15 -pix_fmt yuv420p -c:a aac -b:a 320k film.mp4
```

All 1,440 frames need about 5 GB of space. If a render stops, run the same command and it carries on.
For a quick draft, use a separate folder:

```
python -m film.render frames/draft --res 0.5 --ss 1 --fps 30 --detail 0.6
```

Then join it with `-framerate 30` and `frames/draft/%05d.png`.

Run the checks with `python -m pytest`.

## License

[MIT](LICENSE)
