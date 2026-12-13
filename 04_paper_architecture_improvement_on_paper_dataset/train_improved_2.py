"""Folder 04 improved CNN on AHCD with tuned augmentation.

  select --config NAME : train on the 85% split, report validation accuracy only.
  final  --config NAME --seed N : train on all 13,440 images, then read the test set once.
  report --config NAME : accuracy of every final seed and of their ensemble.

The learning rate follows a fixed cosine schedule and the last epoch is kept, so the
final run needs no validation set and nothing is chosen by looking at the test set.
"""
import argparse, io, json, zipfile
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models

CONFIGS = {
    "current": dict(rot=10, shift=1, zoom=0.05, opt="adam", batch=32),   # folder 04 settings
    "paper": dict(rot=10, shift=1, zoom=0.0, opt="nadam", batch=16),     # Wagaa et al. best
    "strong": dict(rot=10, shift=2, zoom=0.10, opt="nadam", batch=32),
}
OUT = Path(__file__).parent / "improved_2"


def load_ahcd(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        def read(part):
            name, = [n for n in z.namelist() if part in n and n.endswith(".csv")]
            return np.loadtxt(io.BytesIO(z.read(name)), delimiter=",", dtype="float32")
        images = lambda part: read(part).reshape(-1, 32, 32).transpose(0, 2, 1)[..., None] / 255.0
        xt, xe = images("csvTrainImages"), images("csvTestImages")
        yt = read("csvTrainLabel").astype("int64") - 1
        ye = read("csvTestLabel").astype("int64") - 1
    assert len(xt) == 13440 and len(xe) == 3360 and set(yt) == set(range(28))
    return xt, yt, xe, ye


def build(cfg, seed):
    fill = dict(fill_mode="constant", fill_value=0.0, interpolation="bilinear")
    seq = [layers.Input((32, 32, 1)),
           layers.RandomRotation(cfg["rot"] / 360, seed=seed + 1, **fill),
           layers.RandomTranslation(cfg["shift"] / 32, cfg["shift"] / 32, seed=seed + 2, **fill)]
    if cfg["zoom"]:
        seq.append(layers.RandomZoom((-cfg["zoom"], cfg["zoom"]), seed=seed + 3, **fill))
    reg = tf.keras.regularizers.l2(1e-4)
    for filters in (32, 64, 128):
        for _ in range(2):
            seq += [layers.Conv2D(filters, 3, padding="same", kernel_regularizer=reg),
                    layers.BatchNormalization(), layers.Activation("relu")]
        seq += [layers.MaxPooling2D(2), layers.Dropout(0.25)]
    seq += [layers.GlobalAveragePooling2D(), layers.Dense(128, activation="relu", kernel_regularizer=reg),
            layers.Dropout(0.3), layers.Dense(28, activation="softmax")]
    return models.Sequential(seq, name="improved_cnn_ahcd")


def train(cfg, seed, x, y, epochs, validation=None):
    tf.keras.utils.set_random_seed(seed)
    model = build(cfg, seed)
    steps = epochs * int(np.ceil(len(x) / cfg["batch"]))
    optimizer = {"adam": tf.keras.optimizers.Adam, "nadam": tf.keras.optimizers.Nadam}[cfg["opt"]]
    model.compile(optimizer=optimizer(tf.keras.optimizers.schedules.CosineDecay(1e-3, steps)),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"], jit_compile=False)
    history = model.fit(x, y, batch_size=cfg["batch"], epochs=epochs, shuffle=True, verbose=2,
                        validation_data=validation)
    return model, {k: [float(v) for v in vals] for k, vals in history.history.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["select", "final", "report"])
    p.add_argument("--config", choices=CONFIGS, required=True)
    p.add_argument("--data", help="AHCD CSV zip from github.com/mloey/Arabic-Handwritten-Characters-Dataset")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--threads", type=int, default=0)
    a = p.parse_args()

    if a.mode == "report":
        runs = sorted(OUT.glob(f"final_{a.config}_seed*"))
        probs = np.stack([np.load(r / "test_probs.npy") for r in runs])
        labels = np.load(runs[0] / "test_labels.npy")
        result = {"config": a.config, "settings": CONFIGS[a.config],
                  "seed_test_accs": [float((q.argmax(1) == labels).mean()) for q in probs],
                  "ensemble_test_acc": float((probs.mean(0).argmax(1) == labels).mean())}
        result["mean_test_acc"] = float(np.mean(result["seed_test_accs"]))
        (OUT / "summary.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
        return

    if a.threads:
        tf.config.threading.set_intra_op_parallelism_threads(a.threads)
    cfg = CONFIGS[a.config]
    xt, yt, xe, ye = load_ahcd(a.data)
    folder = OUT / f"{a.mode}_{a.config}_seed{a.seed}"
    folder.mkdir(parents=True, exist_ok=True)

    if a.mode == "select":
        x, xv, y, yv = train_test_split(xt, yt, test_size=0.15, stratify=yt, random_state=42)
        _, history = train(cfg, a.seed, x, y, a.epochs, validation=(xv, yv))
        (folder / "history.json").write_text(json.dumps(history))
        print("FINAL_VAL_ACC", a.config, history["val_accuracy"][-1])
    else:
        model, history = train(cfg, a.seed, xt, yt, a.epochs)
        (folder / "history.json").write_text(json.dumps(history))
        model.save(folder / "model.keras")
        probs = model.predict(xe, batch_size=256, verbose=0)
        np.save(folder / "test_probs.npy", probs)
        np.save(folder / "test_labels.npy", ye)
        print("TEST_ACC", a.config, a.seed, float((probs.argmax(1) == ye).mean()))


if __name__ == "__main__":
    main()
