import matplotlib
matplotlib.use("Agg")
from flask import Flask, render_template
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

app = Flask(__name__)

# Load trained generator
generator = tf.keras.models.load_model("generator.h5")
noise_dim = 100

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/generate")
def generate():
    noise = tf.random.normal([1, noise_dim])
    generated_image = generator(noise, training=False)

    # Extract image
    image = generated_image[0, :, :, 0]

    # Normalize from [-1, 1] → [0, 1]
    image = (image + 1) / 2
    image = np.clip(image, 0, 1)

    # REMOVE BACKGROUND NOISE (KEY STEP)
    image[image < 0.8] = 0.0

    # Optional: make digit brighter
    image = np.power(image, 0.7)

    # Save clean image
    plt.figure(figsize=(2, 2))
    plt.imshow(image, cmap='gray')
    plt.axis('off')
    plt.savefig(
        "static/generated.png",
        bbox_inches='tight',
        pad_inches=0
    )
    plt.close()

    return render_template("index.html", image=True)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=False)