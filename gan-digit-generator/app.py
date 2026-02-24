import matplotlib
matplotlib.use("Agg")

from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os
import random

app = Flask(__name__)
app.secret_key = "gan-demo"

generator = tf.keras.models.load_model("generator.h5")
noise_dim = 100

GEN_COUNT_FILE = "gen_count.txt"
if not os.path.exists(GEN_COUNT_FILE):
    with open(GEN_COUNT_FILE, "w") as f:
        f.write("0")


def increment_count():
    with open(GEN_COUNT_FILE, "r+") as f:
        count = int(f.read())
        count += 1
        f.seek(0)
        f.write(str(count))
        f.truncate()
    return count


def save_grid(images, path):
    fig, axes = plt.subplots(3, 3, figsize=(3, 3), dpi=28)
    idx = 0
    for i in range(3):
        for j in range(3):
            axes[i, j].imshow(images[idx], cmap="gray", interpolation="nearest")
            axes[i, j].axis("off")
            idx += 1
    plt.subplots_adjust(wspace=0, hspace=0)
    plt.savefig(path, dpi=28, bbox_inches="tight", pad_inches=0)
    plt.close()


@app.route("/")
def index():
    with open(GEN_COUNT_FILE) as f:
        count = f.read()
    return render_template("index.html", image=False, count=count, seed_value="")


@app.route("/generate")
def generate():
    seed_str = request.args.get("seed", "").strip()

    # Redirect to clean URL if seed is empty (removes ?seed= from address bar)
    if "seed" in request.args and not seed_str:
        from flask import redirect
        return redirect("/generate")

    if seed_str:
        # Seeded: reproducible output
        seed_val = int(seed_str)
        tf.random.set_seed(seed_val)
        np.random.seed(seed_val)
        noise = tf.random.normal([9, noise_dim], seed=seed_val)
    else:
        # No seed: use a fresh random seed each time so output always changes
        fresh = random.randint(0, 2**31 - 1)
        tf.random.set_seed(fresh)
        np.random.seed(fresh)
        noise = tf.random.normal([9, noise_dim])

    generated = generator(noise, training=False)
    images = generated[:, :, :, 0].numpy()

    # Raw images (normalised to 0–1)
    raw = (images + 1) / 2
    raw = np.clip(raw, 0, 1)

    # Clean images (threshold + gamma)
    clean = raw.copy()
    clean[clean < 0.8] = 0.0
    clean = np.power(clean, 0.9)

    save_grid(raw, "static/generated_raw.png")
    save_grid(clean, "static/generated_clean.png")

    count = increment_count()

    return render_template(
        "index.html",
        image=True,
        count=count,
        seed_value=seed_str   # repopulate seed field if one was used
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=False)