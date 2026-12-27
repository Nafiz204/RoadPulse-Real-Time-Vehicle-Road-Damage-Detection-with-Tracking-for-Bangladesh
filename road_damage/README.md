# Bangladesh road damage detection with YOLO26n

This CSE445 experiment trains a single-class detector on 1,406 road images. The dataset uses the label `Pothole-Detection`. The notebook displays it as **Road damage**. It does not distinguish potholes from cracks. The RoadPulse application and its deployed models are unchanged.

## Use the trained model

Extract `CSE445_road_damage_YOLO26n.zip` for the weights, training history, settings, and test metrics. Its `README.txt` includes a Python example. See the [validation image](CSE445_road_damage_validation_example.png) for sample predictions.

## Reproduce the training run

1. Get `Bangladesh-Road-Damage-Dataset.zip` from [Tanim, Khan and Moni, Bangladesh Road Damage Detection Dataset v1](https://data.mendeley.com/datasets/ktnx66vtmc/1) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), or restore the identical ZIP from the five parts here.
2. Open `CSE445_Bangladesh_Road_Damage_YOLO26n.ipynb` in Google Colab, select a GPU runtime, and run the cells in order.
3. Select the complete ZIP when prompted. The notebook checks its SHA-256 before training.

### Restore the ZIP from this folder

Keep `.001` through `.005` together. Run this Python code in that directory to join the five parts and verify the original archive.

```python
from pathlib import Path
import hashlib

archive = Path("Bangladesh-Road-Damage-Dataset.zip")
parts = [Path(f"{archive}.{i:03d}") for i in range(1, 6)]
data = b"".join(part.read_bytes() for part in parts)
expected = "00dc2f25a9acec7fabde63a37cb6d4f8ca2e92497b2f2956e4a4719d959e8085"
if hashlib.sha256(data).hexdigest() != expected:
    raise ValueError("Check the five downloaded parts before training.")
with archive.open("xb") as output:
    output.write(data)
print("Verified and restored", archive)
```

The base model is [Ultralytics YOLO26n](https://huggingface.co/Ultralytics/YOLO26) (AGPL-3.0).
