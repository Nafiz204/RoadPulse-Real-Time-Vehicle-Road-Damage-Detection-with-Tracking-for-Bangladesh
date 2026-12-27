# Bangladesh road damage detection with YOLO26n

This CSE445 experiment trains a detector on 1,406 images of roads in Bangladesh. The dataset groups potholes, cracks and broken surfaces under a single label, `Pothole-Detection`. A detection indicates road damage without identifying its type.

The experiment is separate from the vehicle tracker and the road damage model used by the RoadPulse app.

## Use the trained model

Extract [the model archive](CSE445_road_damage_YOLO26n.zip) to get `road_damage_yolo26n.pt`, training history, settings and test metrics. The included `README.txt` shows how to run inference. See the [validation example](CSE445_road_damage_validation_example.png) for sample predictions.

## Reproduce the experiment

1. Download `Bangladesh-Road-Damage-Dataset.zip` from [Mendeley Data, version 1](https://data.mendeley.com/datasets/ktnx66vtmc/1). Keep the ZIP intact.
2. Download the [training notebook](CSE445_Bangladesh_Road_Damage_YOLO26n.ipynb), open it in Google Colab and select a GPU runtime.
3. Run the cells in order. Select the dataset ZIP when prompted. The notebook checks its SHA-256 before training.

Expected SHA-256 for the ZIP is `00dc2f25a9acec7fabde63a37cb6d4f8ca2e92497b2f2956e4a4719d959e8085`.

## Credits

Tanvir Hasan Tanim, Md Rafiz Khan and Md. Monirul Islam Moni published the [Bangladesh Road Damage Detection Dataset](https://doi.org/10.17632/ktnx66vtmc.1) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The base model is [Ultralytics YOLO26n](https://huggingface.co/Ultralytics/YOLO26) (AGPL-3.0).
