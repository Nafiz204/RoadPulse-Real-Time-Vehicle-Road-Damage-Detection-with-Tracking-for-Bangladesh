# Real-Time Bangladesh Vehicle and Road-Damage Detection with ByteTrack Using OpenVINO-Accelerated YOLO26n

---

## 1. Title Page

- **Project Title:** Real-Time Bangladesh Vehicle and Road-Damage Detection with ByteTrack Using OpenVINO-Accelerated YOLO26n
- **Project Group / Lead / Submitter:** Nafiz Imtiaz *(and Team Members, if applicable)*
- **Course / Section / Department:** CSE 445: Machine Learning — Department of Electrical and Computer Engineering, North South University, Dhaka, Bangladesh
- **Semester / Date:** Fall 2026 (December 27, 2026)

---

## 2. Project Abstract (Summary)

Road safety and traffic monitoring in developing countries such as Bangladesh require automated systems capable of recognizing both heterogeneous local vehicles (e.g., rickshaws, CNGs, buses, trucks, motorbikes) and pavement distress (cracks and potholes) under real-world dashcam conditions. Most existing deep-learning detectors rely on discrete GPUs, making them impractical for low-cost, CPU-only edge devices. In this project, we design and deploy a CPU-optimized, dual-branch computer vision system using **YOLO26n** (an NMS-free and DFL-free architecture) accelerated with **Intel OpenVINO (FP32 and INT8)** and paired with **ByteTrack** multi-object tracking. Two specialized models are trained on cloud GPUs: (1) a **17-class Bangladesh Vehicle Detector** trained on `ODS_New` (`17,326` images), achieving **`0.8461` mAP@50** and **`0.8040` F1-score** on the held-out test split (`0.8356` mAP@50 in OpenVINO INT8); and (2) a **4-class Road-Damage Detector** trained on the `Unified Road Defect Dataset` (`RDD2022` + `UAV-PDD2023` + `RoadDamageVision`), achieving **`0.6381` mAP@50** and **`0.6340` F1-score** on the held-out test split (`0.6203` mAP@50 in OpenVINO INT8). Both branches are integrated into a **FastAPI** web application with live MJPEG streaming, separate vehicle and road-condition count panels, and annotated MP4 export.

**Keywords—** Machine Learning, Object Detection, YOLO26n, OpenVINO, INT8 Quantization, ByteTrack, Road Damage Detection, Vehicle Detection, Bangladesh Traffic.

---

## 3. Project Introduction, Objectives, Motivations & Contributions

### Motivations
Bangladesh's road network faces severe traffic congestion and rapid pavement deterioration. Manual inspection of dashcam footage for traffic volume analysis and pothole/crack mapping is slow, expensive, and error-prone. Furthermore, standard global object detectors (such as COCO-pretrained models) fail to recognize region-specific vehicles like **CNG auto-rickshaws**, **rickshaws**, and **vans**, while heavy GPU-dependent models cannot run in real time on standard CPU-only laptops or desktops.

### Objectives
- **Objective 1 (Accurate Local Vehicle Detection):** Train a lightweight `YOLO26n` detector on 17 Bangladesh road-user classes (`ODS_New`) achieving at least `0.80` mAP@50 on an unseen test split.
- **Objective 2 (Multi-Class Road-Damage Detection):** Train a `YOLO26n` detector on the 4-class CRDDC schema (`D00` Longitudinal Crack, `D10` Transverse Crack, `D20` Alligator Crack, `D40` Pothole) using a stratified `train/val/test` split.
- **Objective 3 (CPU-Only Real-Time Inference & Tracking):** Export both models to **OpenVINO FP32 and INT8** and integrate **ByteTrack** to maintain persistent object IDs without a discrete GPU.
- **Objective 4 (Usable Web Application):** Build a FastAPI web interface supporting single-branch or simultaneous dual-branch inference, confidence tuning, road ROI cropping, and downloadable annotated MP4 output.

### Key Contributions
1. A modular **two-branch CPU pipeline** that runs vehicle detection and road-damage detection independently or together with separate ByteTrack trackers.
2. Full **OpenVINO FP32 and INT8** quantization benchmarking showing minimal accuracy drop (`< 0.018` mAP@50) while enabling real-time CPU throughput.
3. An end-to-end **FastAPI + HTML5** web application (`app.py`) and CLI benchmarking tool (`track_vehicles.py`) ready for local CPU deployment.

---

## 4. Project Background

- **Context and Rationale:** Automated road-asset management and intelligent transportation systems (ITS) rely on timely detection of both moving traffic and static road defects. In Bangladesh, mixed traffic (non-motorized and motorized vehicles sharing lanes) and monsoon-accelerated road damage create a strong need for a unified, low-cost monitoring tool.
- **Historical and Scientific Context:** Object detection has evolved from two-stage detectors (R-CNN family) to single-stage real-time detectors (YOLO series). Recent NMS-free and DFL-free architectures such as **YOLO26n** remove post-processing bottlenecks, while **OpenVINO** graph compilation and **INT8** quantization unlock high throughput on x86 CPUs. Pairing detection with **ByteTrack** associates low- and high-confidence bounding boxes across frames for stable counting.
- **Significance to the Broader Domain:** Demonstrating that two specialized nano-scale models can run accurately on CPU-only hardware lowers the barrier for municipal road surveys, dashcam-based fleet monitoring, and smart-city analytics in resource-constrained regions.

---

## 5. Literature Review

- **Existing Knowledge and Theoretical Basis:** Modern real-time vision pipelines combine single-shot convolutional/attention backbones (YOLO) with Kalman-filter-based multi-object tracking (SORT, DeepSORT, ByteTrack) [1], [2]. For pavement distress, the **CRDDC / RDD2022** benchmark standardizes four core damage categories (`D00`, `D10`, `D20`, `D40`) [3].
- **Gaps and Limitations in Previous Studies:**
  1. Many published road-damage studies evaluate only on clean, single-country datasets or require high-end GPUs for inference.
  2. Standard vehicle detectors trained on Western datasets (COCO, KITTI) miss South Asian vehicle classes such as CNGs, rickshaws, and easy-bikes.
  3. Combining vehicle and road-damage detection into a single monolithic dataset often requires expensive cross-labeling.
- **Relevant Case Studies:** Knowledge-distilled and multi-country merged datasets (combining ground-level RDD2022 with aerial/drone road imagery) improve generalization across camera angles and lighting conditions [3].
- **Project's Relativity and Advantage:** Our project addresses these gaps by keeping two clean, specialized `YOLO26n` models—one tailored to 17 Bangladesh vehicle classes and one trained on the merged 4-class road-damage dataset—and accelerating both with OpenVINO INT8 for CPU-only execution.

---

## 6. Design Methodology / Approach

### Overview of Approach
Instead of forcing one model to learn all 21 classes from incompatible datasets, we use a **modular two-branch architecture**:
- **Vehicle Branch:** Processes the full frame (`640x640`, default confidence `0.35`) with ByteTrack A.
- **Road-Damage Branch:** Processes the full frame or an optional lower-55% road ROI crop (`640x640`, default confidence `0.25`) with ByteTrack B.

### Pipeline of the ML Project
1. **Data Preprocessing & Splitting:**
   - **Vehicle Dataset (`ODS_New`):** `17,326` eye-level Bangladesh road images (`13,860` train / `1,735` valid / `1,731` test) across `17` classes.
   - **Road-Damage Dataset (`Unified_Road_Defect_Dataset`):** Combines RDD2022, UAV-PDD2023, and RoadDamageVision into 4 CRDDC classes. Since the source only provided `train` and `val`, a stratified **10% `test` split** was carved from `train` (leaving 90% `train`, original `val`, and 10% `test`).
2. **Training Pipeline:**
   - Both models were trained from `yolo26n.pt` on cloud GPUs (Google Colab / Kaggle T4) at `imgsz=640`, `batch=16`, `flipud=0.0`, and `close_mosaic=10`.
   - `vehicle_bd_yolo26n` trained for **44 epochs**; `road_damage_unified_yolo26n` trained for **50 epochs**.
3. **Testing & Export Pipeline:**
   - Evaluated `best.pt` strictly on each dataset's held-out `test` split.
   - Exported both models to **OpenVINO FP32** and **OpenVINO INT8** (using NNCF calibration) and re-evaluated on `test` to verify quantization fidelity.

### System Architecture

```mermaid
flowchart LR
    A["Video / Webcam / Sample Images"] --> B["Frame Reader (OpenCV)"]
    B --> C{"Pipeline Mode"}
    C -->|"Vehicles / Both"| D["Vehicle Branch: YOLO26n (OpenVINO INT8/FP32)"]
    C -->|"Damage / Both"| E["Optional Bottom-55% ROI Crop"]
    E --> F["Road-Damage Branch: YOLO26n (OpenVINO INT8/FP32)"]
    D --> G["ByteTrack A (Vehicle IDs)"]
    F --> H["ByteTrack B (Damage IDs)"]
    G --> I["Frame Annotator + Separate Class Counters"]
    H --> I
    I --> J["FastAPI MJPEG Stream (/video_feed) + MP4 Export (outputs/)"]
```

### Tools and Resources
- **Deep Learning & Export:** Python 3.13, PyTorch, Ultralytics (`YOLO26n`), OpenVINO (`2024.6+`), NNCF.
- **Tracking & Vision:** OpenCV (`opencv-python`), ByteTrack (`lap`).
- **Web Backend & UI:** FastAPI, Uvicorn, HTML5/CSS/JavaScript.
- **Training & Target Hardware:** Google Colab & Kaggle (T4 GPU) for training; Intel Core i5-13500 (desktop) and AMD Ryzen 5 PRO 5650U (laptop) CPUs for inference.

---

## 7. Testing Methodology & Results

### How Success Is Measured
- **Detection Accuracy:** Measured on the unseen `test` split using **Precision**, **Recall**, **F1-Score**, **mAP@50**, and **mAP@50-95** (standard object-detection metrics; regression metrics such as RMSE/MAE are not applicable to bounding-box detection).
- **Quantization Fidelity:** Comparing PyTorch `best.pt` against OpenVINO FP32 and INT8 on the same `test` split.
- **System Integration:** Verified end-to-end FastAPI endpoints (`/`, `/api/start`, `/api/stop`, `/api/stats`, `/video_feed`, `/api/download`) and consecutive video switching with ByteTrack state reset.

### Table I: Vehicle Detection (`vehicle_bd_yolo26n`) — Held-Out Test Split Results
| Model Format | Precision | Recall | F1-Score | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|---:|
| PyTorch `best.pt` | `0.8308` | `0.7818` | `0.8040` | `0.8461` | `0.6265` |
| OpenVINO FP32 | `0.8153` | `0.7751` | `0.7932` | `0.8398` | `0.6234` |
| OpenVINO INT8 | `0.8273` | `0.7640` | `0.7926` | `0.8356` | `0.6177` |

### Table II: Road-Damage Detection (`road_damage_unified_yolo26n`) — Held-Out Test Split Results
| Model Format | Precision | Recall | F1-Score | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|---:|
| PyTorch `best.pt` | `0.7136` | `0.5708` | `0.6340` | `0.6381` | `0.3338` |
| OpenVINO FP32 | `0.7020` | `0.5618` | `0.6239` | `0.6261` | `0.3186` |
| OpenVINO INT8 | `0.7046` | `0.5532` | `0.6197` | `0.6203` | `0.3127` |

### Overfitting / Underfitting Analysis
- **Vehicle BD (`44` epochs):** `train/box_loss` (`1.425 → 1.098`) and `val/box_loss` (`1.205 → 1.066`) decreased together, with peak `mAP@50 = 0.8595` at epoch 44—indicating a **well-fitted** model with no overfitting.
- **Road Damage Unified (`50` epochs):** `train/box_loss` (`2.219 → 1.693`) and `val/box_loss` (`2.105 → 1.695`) converged closely, with `mAP@50 = 0.6304` still rising at epoch 50—indicating **no overfitting** and slight room for additional epochs if higher accuracy is desired.

### Monitoring and Reporting
Training progress and validation curves were logged via Ultralytics (`results.csv`, `results.png`, confusion matrices, PR/F1 curves) and archived in each model's `analytics_report/` directory.

---

## 8. Project Timeline

| Phase | Milestone | Duration |
|---|---|---|
| **Phase 1** | Problem formulation, dataset acquisition (`ODS_New` & `Unified_Road_Defect_Dataset`), EDA | Weeks 1–2 |
| **Phase 2** | `YOLO26n` training on Colab/Kaggle GPUs, test-split evaluation, OpenVINO FP32/INT8 export | Weeks 3–5 |
| **Phase 3** | FastAPI web UI, dual-branch ByteTrack integration, MP4 export, project restructuring | Weeks 6–7 |
| **Final Deliverable** | Complete CPU-ready application, analytics reports, and final project report | Week 8 (Dec 27, 2026) |

---

## 9. Budget

| Category | Details | Estimated Cost |
|---|---|---|
| **Personnel** | Student project team (academic coursework) | \$0 |
| **Compute / Cloud** | Google Colab & Kaggle free-tier T4 GPUs | \$0 |
| **Software / Tools** | Open-source stack (Python, Ultralytics, OpenVINO, FastAPI, OpenCV) | \$0 |
| **Hardware** | Existing local CPU-only desktop/laptop | \$0 |
| **Total Budget** | | **\$0 (Open-Source & Free-Tier)** |

---

## 10. Team Members and Roles

- **Nafiz Imtiaz (Project Lead / ML & Systems Engineer):** Dataset preparation, `YOLO26n` model training, OpenVINO FP32/INT8 optimization, FastAPI + ByteTrack web application development, and evaluation.

---

## 11. Risks and Mitigation Strategies

- **Risk 1: CPU Inference Bottleneck in Dual-Model Mode**
  - *Mitigation:* Exported both models to **OpenVINO INT8** and added an optional **bottom-55% road ROI crop** for the road-damage branch to reduce unnecessary background computation.
- **Risk 2: Tracker State Corruption When Switching Videos**
  - *Mitigation:* Implemented `reset_tracker()` using `delattr(model.predictor, "trackers")` between runs so cached models re-initialize ByteTrack cleanly without `NoneType` errors.
- **Risk 3: Domain Shift Between Training Data and Bangladesh Dashcam Video**
  - *Mitigation:* Trained the vehicle branch on eye-level Bangladesh road imagery (`ODS_New`) and the road-damage branch on a multi-source dataset (`RDD2022` + `UAV-PDD2023` + `RoadDamageVision`) with `test`-split verification.

---

## 12. Conclusion and Limitations

This project successfully delivers a **CPU-only, real-time vehicle and road-damage detection and tracking system** tailored to Bangladesh road conditions. By combining **YOLO26n**, **OpenVINO INT8**, and **ByteTrack** inside a **FastAPI** web interface, the system achieves **`0.8356` mAP@50** (INT8) on 17 Bangladesh vehicle classes and **`0.6203` mAP@50** (INT8) on 4 road-damage classes without requiring a discrete GPU.

### Limitations & Future Work
- **GPS & Severity Scoring:** Geospatial logging and perspective-normalized pothole severity estimation are deferred to V2.
- **Night / Heavy Rain Robustness:** Expanding training data with more low-light and monsoon dashcam frames would further improve recall.

---

## 14. References

[1] Ultralytics, "Ultralytics YOLO Documentation," 2026. [Online]. Available: https://docs.ultralytics.com  
[2] Y. Zhang, P. Sun, Y. Jiang, D. Yu, F. Weng, Z. Yuan, P. Luo, W. Liu, and X. Wang, "ByteTrack: Multi-Object Tracking by Associating Every Detection Box," in *Proc. European Conference on Computer Vision (ECCV)*, 2022, pp. 1–21.  
[3] D. Arya, H. Maeda, S. K. Ghosh, D. Toshniwal, and Y. Sekimoto, "RDD2022: A multi-national image dataset for automatic road damage detection," *Geoscience Data Journal*, 2022, doi: 10.1002/gdj3.260.  
[4] Intel Corporation, "OpenVINO Toolkit Documentation," 2026. [Online]. Available: https://docs.openvino.ai  
