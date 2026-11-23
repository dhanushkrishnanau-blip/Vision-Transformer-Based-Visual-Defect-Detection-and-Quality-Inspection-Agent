from pathlib import Path
from anomalib.engine import Engine
from anomalib.models import Patchcore

checkpoint = Path("results/Patchcore/MVTecAD/bottle/v0/weights/lightning/model.ckpt")
image = Path("data/mvtec/bottle/test/broken_large/000.png")

print("Loading PatchCore checkpoint...")
model = Patchcore.load_from_checkpoint(checkpoint)

print("Running prediction...")
engine = Engine(accelerator="auto", devices=1)
results = engine.predict(
    model=model,
    data_path=image,
    return_predictions=True,
)

print("Prediction returned:", results is not None)
print("Prediction count:", len(results) if results else 0)
print("Prediction:", results[0] if results else "No prediction")
