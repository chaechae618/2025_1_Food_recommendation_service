<div align="center">

# 🍱 Food Photo to Nutrition-Aware Recommendation

### Snap your lunch, and the app recognises the dish and plans a balanced next meal

<img src="https://img.shields.io/badge/YOLOv8s-98%20Korean%20dishes-111F68?style=for-the-badge" alt="YOLOv8s 98 Korean dishes"> <img src="https://img.shields.io/badge/FastAPI-backend-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI backend"> <img src="https://img.shields.io/badge/Expo-React%20Native-000020?style=for-the-badge&logo=expo&logoColor=white" alt="Expo React Native"> <img src="https://img.shields.io/badge/Neo4j-GraphRAG-4581C3?style=for-the-badge&logo=neo4j&logoColor=white" alt="Neo4j GraphRAG">

[Journey](docs/JOURNEY.md)

</div>

| 🎯 Problem | 🛠️ What I built | 📈 Result |
|:--|:--|:--|
| People stop food logging after a few days because typing every dish is tedious | The vision part of a team app: a YOLOv8s detector for 98 Korean dishes from about 100 labels each, wired into a nutrition recommender | **97.5 %** on training-pool images, **55.3 %** on 436 unseen photos<br>Out-of-menu dishes still named **68.7 %** of the time<br>Tried by about **30** demo day visitors |

| | |
| --- | --- |
| Context | Prometheus (university AI club), team of five, March to August 2025; demo day booth on August 2, 2025 |
| My role | Vision AI: data preprocessing, YOLOv8s fine-tuning and evaluation, inference module |
| Team | 김현아 (design), [Sung-young](https://github.com/Sung-young), [Songjaeheon0923](https://github.com/Songjaeheon0923), [chaechae618](https://github.com/chaechae618), [hyun-jin891](https://github.com/hyun-jin891) (lead) |
| Stack | Ultralytics YOLOv8s, FastAPI, React Native (Expo), OpenAI API, FAISS, Neo4j |

## 📌 Overview

Take a photo of what you are about to eat, and the app recognises the dish, looks up its nutrition and recommends what to eat next so the day's carbohydrate, protein and fat come out balanced. A fine-tuned YOLOv8s detector recognises 98 Korean dishes. A nutrition database and an LLM pick the next dish, and a Neo4j knowledge graph (GraphRAG) explains side effects of overeating and nutrients still missing.

This repository is the team's service. My part was the vision pipeline: building the dataset from about 10,000 labelled images, fine-tuning YOLOv8s, choosing checkpoints, and the inference module the back end calls. The service was tested by about **30 visitors at the club's demo day**, then fixed and redeployed. Looking at it again for this write-up, the evaluation below shows that the reported validation score was measured on training images, and that half of the detector's labels cannot be found by the recommendation step. Re-tested on 436 independent photos the model never saw, the dish the app shows is correct for **55.3%** of photos (box mAP50 **0.653**), against **97.5%** (mAP50 0.981) on images from its training pool.

<img width="560" alt="Service screens" src="https://github.com/user-attachments/assets/f5ff3be6-d9d2-41af-9ed6-9ccbca77cd7f" />

## 💡 Why this exists

> 🍲 *Is that kimchi jjigae, doenjang jjigae or sundubu? Your diet app wants you to type it. After three days, you stop.*

A food recommender needs to know what you ate. Typing or searching every dish is the friction that kills food logging. A photo removes it, but only if recognition works on real phone photos: odd angles, plates, lighting, and Korean home food where a dozen stews look alike.

My part of the team project was the vision model: recognise many dishes reliably from only about 100 labelled images each, and hand the answer to the nutrition step in a form it can use.

**The question:** does recognition hold up on photos the model has never seen, and does its answer actually reach the recommender?

## 🏗️ Architecture

```mermaid
%%{init: {"htmlLabels": false}}%%
flowchart LR
    P(["📸 Phone photo"]):::input --> Y["🔍 YOLOv8s<br/>98 dishes, top box"]:::ai
    Y --> U["👆 User confirms the dish"]:::input
    U --> N[("🥗 Nutrition DB<br/>exact name lookup")]:::store
    N --> F["⚖️ Balance carbs, protein, fat<br/>5 : 3 : 2"]:::rule
    F --> L["🤖 LLM picks the next dishes"]:::ai
    L --> G["🕸️ GraphRAG on Neo4j<br/>side effects and gaps"]:::ai
    G --> O["🍽️ Next meal plan"]:::out
    classDef input fill:#FFF3E0,stroke:#FB8C00,stroke-width:2px,color:#E65100
    classDef ai fill:#EDE7F6,stroke:#7E57C2,stroke-width:2px,color:#4527A0
    classDef rule fill:#E8F5E9,stroke:#43A047,stroke-width:2px,color:#1B5E20
    classDef store fill:#E3F2FD,stroke:#1E88E5,stroke-width:2px,color:#0D47A1
    classDef out fill:#FCE4EC,stroke:#D81B60,stroke-width:2px,color:#880E4F
    classDef warn fill:#FFEBEE,stroke:#E53935,stroke-width:2px,color:#B71C1C
    classDef hw fill:#ECEFF1,stroke:#546E7A,stroke-width:2px,color:#263238
```

1. **Data.** 98 dish classes, about 100 labelled images each (10,130 labels in total), YOLO format. Labelled pairs became the training set (9,265 images, of which 33 had corrupt labels); the remaining 18,674 unlabelled images were set aside.
2. **Training.** YOLOv8s pretrained, 640 px, batch 32, learning rate 0.001 with cosine decay, mosaic, mixup 0.2, copy-paste 0.3 and albumentations, 100 epochs with patience 30. The best checkpoint by mAP50 was trained for 17 more epochs, then for 10 more with Korean class names so the app could show them directly.
3. **Inference.** `backend/module/model.py` loads `best.pt` and returns the top box's class and confidence for `/analyze`.

## 🧭 Design decisions

| Decision | Alternative we rejected | Why |
| --- | --- | --- |
| Fine-tune pretrained YOLOv8s | Train a detector from scratch | About 100 labelled images per dish is far too few to learn visual features from scratch; COCO-pretrained features transfer |
| Detection (boxes) rather than classification | Image classifier | A photo often holds several dishes and background. Boxes localise the dish and leave room for multi-dish trays later |
| YOLOv8s (small) | Larger YOLOv8 variants | The model runs on the API server for every upload; small keeps latency and cost down |
| Strong augmentation (mosaic, mixup, copy-paste, albumentations) | Plain training | Compensates for few images per class and for real photo variety |
| Choose checkpoints by mAP50, then continue training from the best one | Train once and ship the last epoch | Gives a selection point and lets training be extended without restarting |
| Grow the data from labelled images toward the unlabelled pool | Label everything by hand | About 10,000 labelled images and a larger unlabelled pool; the plan was to pseudo-label with the trained detector |
| Return the class with its confidence | Return a bare class name | The app can show uncertainty, and the recommender could refuse a low-confidence answer |

The full decision log is in [docs/JOURNEY.md](docs/JOURNEY.md).

## 🚀 Quick start

    cd backend
    pip install -r requirements.txt
    uvicorn main:app --reload            # needs OPENAI_API_KEY and the Neo4j settings for /recommend

    cd frontend
    npm install && npx expo start

Vision checks:

    python vision/check_labels.py                                   # runs on the committed model, no PyTorch needed
    python vision/independent_eval.py --data /path/to/team_folder   # deployed model on photos it never saw
    python vision/holdout_eval.py --src /path/to/labelled_classes   # retrain and test on a held-out split

## 📊 Evaluation

> [!WARNING]
> The training-time score (mAP50 0.993) was measured on training images. On **436 independent photos** the dish shown is right **55.3 %** of the time, against 97.5 % on images from the training pool.

### 1. Recognition accuracy

Training reached mAP50 **0.993** at epoch 83, and that epoch's checkpoint was selected. The notebook's dataset file, however, says `val: images/train`, and the validation log confirms it: every epoch was scored on the same 9,232 training images. The number shows the model fits its training data. **It does not measure recognition of new photos**, and with about 100 images per class some memorisation is expected.

The honest number has to come from images the model never saw. The exact labelled archive used for training lives on the team's drive, so [vision/holdout_eval.py](vision/holdout_eval.py) (re-split and retrain) could not be run. [vision/independent_eval.py](vision/independent_eval.py) uses what is on the project machine instead: two photo sets the team collected and box-labelled in March 2025 for an earlier model, separate from the 98-class archive. Photos with several dishes, duplicates between the two sets and any photo matching an archive image (same bytes, or a near-identical difference hash) were removed, and folder names were mapped to the model's classes (닭볶음탕 and 닭도리탕, which the model keeps as two classes, both count as correct). The app's own rule was reproduced: the top box at the default confidence 0.25. Output: [vision/independent_eval_result.txt](vision/independent_eval_result.txt).

| Test set | Images | Dish shown is correct | No detection | Box mAP50 |
| --- | --- | --- | --- | --- |
| Images from the training pool (labelled archive, 20 per class) | 1,581 | 97.5% | | 0.981 |
| **Independent photos of dishes the model knows** (17 of the 98 dishes) | 436 | **55.3%** | 9.9% | **0.653** |

The gap between the two rows is the size of the overestimate in the training-time score. The mistakes are mostly between similar dishes: 순두부찌개 read as 된장찌개, 갈치조림 as 꽁치조림 or 고등어조림, 냉면 as 비빔냉면, 파전 as 호박전. Per dish, 파전 (50 of 65), 백김치 (18 of 23) and 짜장면 (34 of 49) held up best; 냉면 (3 of 13), 닭볶음탕 (11 of 32) and 제육볶음 (16 of 43) worst.

A third check matters for a real app: users also photograph dishes the model was never taught. On 163 independent photos of 16 such dishes (비빔밥, 김밥, 불고기, 오징어볶음 and others), the app still named one of its 98 dishes for **68.7%** of them, for example 오징어볶음 as 회무침 and 비빔밥 as 메밀국수, and the recommender would then plan the next meal around the wrong food.

These photos come from the team's own collection, so they are closer to the training images than a stranger's phone photos; 17 dishes with 1 to 65 photos each is a partial picture, not a per-class score.

### 2. Does the detector's answer reach the recommender?

[vision/check_labels.py](vision/check_labels.py) reads the class names stored in the deployed `best.pt` and compares them with the nutrition database, which the recommender searches by exact name. Output: [vision/label_check_result.txt](vision/label_check_result.txt).

| Check | Result |
| --- | --- |
| Classes in the deployed model | 98 |
| Name used by two classes | **약밥**, for class 29 ("Honey rice cake", which the database lists as 꿀떡) and class 38 ("Korean sweet rice with nuts") |
| Found by exact name in the nutrition DB | **50 of 98** |
| Only as a variant (for example 김치찌개_돼지고기) | 15 |
| Not in the DB at all (for example 계란말이, 깍두기, 멸치볶음) | 33 |

So for about half of the dishes the detector can recognise, the recommendation step raises "not found". That may explain part of the demo day feedback about understanding how recognition and recommendation connect.

### 3. Users

About 30 demo day visitors went through upload, recognition and recommendation. Their feedback was about deployment errors and about understanding the recognition and recommendation results; we fixed the deployment issues and redeployed. We did not record per-photo correctness, so there is no field accuracy number.

### Limitations

- The independent test covers 17 of 98 dishes; a full held-out score still needs `holdout_eval.py` on the team's labelled archive.
- `/analyze` returns only the top box at the default 0.25 confidence, so a weak guess is shown as the answer, a dish outside the 98 classes is answered with one of them (68.7% of the time in section 1), and a tray with several dishes yields one dish.
- The unlabelled pool was never pseudo-labelled and checked, so dataset expansion is still a plan.

## 🔭 What came next

The service ran at the Prometheus demo day on August 2, 2025, and was redeployed after the feedback. The vision work also set a pattern I used later: evaluate the whole chain, not only the model (see how the evaluation of [gongsiri](https://github.com/chaechae618/gongsiri) and [SeoulFit](https://github.com/chaechae618/seoulfit) checks what reaches the user).

Roadmap, in priority order:

1. Run `vision/holdout_eval.py` on the full labelled archive for a per-class held-out score, and add the confused pairs found in section 1 (찌개 types, 조림 fish, 냉면 types) as targeted training photos.
2. An "unknown dish" answer: a higher threshold plus a top-three choice for the user, since 68.7% of out-of-menu photos currently get a confident wrong name.
3. One label map from detector class to nutrition DB entry, checked in CI by `check_labels.py`, so every class resolves (and 꿀떡 stops being 약밥).
4. Every user choice from the top three becomes a new labelled photo.
5. Pseudo-label the unlabelled pool with high-confidence predictions only, spot-check a sample, and retrain.
6. Multi-dish trays: return every box and sum the nutrition.

## 🗂️ Repository layout

| Path | Contents |
| --- | --- |
| `food_detection_classification_fintuning_data100.ipynb` | Dataset building, YOLOv8s training, checkpoint selection, Korean class names |
| `backend/` | FastAPI: `/analyze` (detector), `/recommend`, `/final-analyze`; `module/model.py`, `recommendation.py`, `graphrag.py` |
| `frontend/` | Expo app |
| `recommendation.ipynb`, `vectorStore.ipynb` | Recommendation and vector store experiments |
| `vision/` | Label and database check, independent-photo evaluation with its result, held-out retraining script |
| `docs/JOURNEY.md` | Decision log of the vision part |

## 🧠 What I learned

A training curve that climbs to 0.99 felt like success, and it was measured on the wrong images. A detector that is right is still useless if its label does not match the name the next component searches for. In a service, the model is one link, and the evaluation has to follow the answer all the way to the user.
