Engineering journey (vision part)
=================================

| Stage | Question | Outcome | Next decision |
| --- | --- | --- | --- |
| 1 | What blocks food logging? | Typing the dish | Recognise it from a photo |
| 2 | Enough data to train? | About 100 labelled images per dish | Fine-tune a pretrained detector, augment hard |
| 3 | Which checkpoint to ship? | mAP50 0.993 at epoch 83 | Continue from best, add Korean names |
| 4 | Does it work for users? | Demo day, about 30 users | Fix deployment, redeploy |
| 5 | Was the score real? | Validation set was the training set. On 436 independent photos: 55.3% correct, mAP50 0.653 (97.5% and 0.981 on training-pool images) | Targeted photos for confused dishes, an "unknown" answer |
| 6 | Does the answer reach the recommender? | 50 of 98 labels found, one name used twice | One checked label map |


1. Why a photo
--------------

The recommender only works if it knows what the user ate, and typing a dish name is the step people skip. A photo replaces typing. That moved the hard part to recognition: phone photos of Korean home food, with similar-looking stews, soups and side dishes, taken at any angle and on any plate.


2. Few labels per dish
----------------------

The labelled set had 98 dishes and 10,130 labels, about 100 per dish, plus a larger set of unlabelled photos. Training from scratch was not realistic, so YOLOv8s pretrained on COCO was fine-tuned. Detection rather than classification was chosen because photos contain background and sometimes several dishes. Mosaic, mixup, copy-paste and albumentations augmentation stretched the small set. Of the 9,265 labelled images, 33 had corrupt label files and were skipped by the trainer.

The longer plan was to label the unlabelled photos with the trained model itself and grow the set several times over. The pool was set aside (18,674 images in the training run) but pseudo-labelling was not carried out before demo day.


3. Choosing the checkpoint
--------------------------

Training ran 100 epochs with early-stopping patience 30. The best epoch by mAP50 was 83, at 0.993. Training continued from that checkpoint for 17 more epochs, then 10 more after switching the class names to Korean so that the app could show them without a mapping table. The model was put behind `/analyze`, which returns the top box's class and confidence.


4. Demo day
-----------

About 30 visitors tried the full flow: upload, recognition, recommendation. The feedback was about deployment errors and about understanding what the recognition and recommendation results meant. The deployment problems were fixed and the service redeployed.


5. The score was measured on the wrong images
---------------------------------------------

Writing this up, I went back to the training notebook. Its `dataset.yaml` has `val: images/train`, and every validation line in the log reports the same 9,232 images that were trained on. The `split=0.15` argument passed to training does not create a validation set for detection. So 0.993 says the model fits its training images; it says nothing about a new photo. That is the most important correction in this project.

The fix is a per-class split of the labelled images into train, validation and test, retraining, and selecting the checkpoint on validation only (`vision/holdout_eval.py`). It needs the exact labelled archive on the team's drive, so in December 2026 I measured the deployed model a different way. The project machine still had two photo sets the team had collected and labelled in March 2025 for an earlier model. After removing multi-dish photos, duplicates and anything matching an archive image, 436 photos of 17 known dishes remained. The app's rule (top box at confidence 0.25) named the right dish for 55.3% of them, with box mAP50 0.653, while images from the training pool scored 97.5% and 0.981. The errors cluster in look-alike dishes: two kinds of 찌개, three braised fish, two kinds of 냉면.

The same run asked what happens with dishes outside the 98 classes, which a real user photographs all the time. For 68.7% of 163 such photos (비빔밥, 김밥, 불고기 and others) the app still answered with one of its dishes. A detector trained only on known classes has no way to say "I don't know", so the app needs one: a higher threshold and a top-three choice for the user.


6. The label has to match the next component
--------------------------------------------

The second check followed the detector's answer into the recommender. `get_nutrition_info()` finds a dish by exact name in the nutrition database. Reading the class names stored in the deployed model (`vision/check_labels.py`) showed:

1. **Two classes share one name.** "Honey rice cake" and "Korean sweet rice with nuts" were both translated as 약밥. The first is 꿀떡, which the database lists under that name.
2. **Half of the labels are not in the database.** 50 of 98 names match exactly, 15 exist only as variants such as 김치찌개_돼지고기, and 33 (계란말이, 깍두기, 멸치볶음 and others) are not there at all.

A correct recognition of 계란말이 therefore still ends in "not found". The model and the database were each fine on their own; the contract between them was never checked.

The next step is one explicit map from detector class to database entry, verified by `check_labels.py` in CI so that every class resolves, followed by the held-out evaluation and then pseudo-labelling of the unlabelled pool with a spot-checked confidence threshold.
