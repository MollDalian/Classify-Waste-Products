# Classify Waste Products with Transfer Learning (VGG16)

![Python](https://img.shields.io/badge/Python-3.x-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange) ![License](https://img.shields.io/badge/License-MIT-green)

An image classifier that sorts waste into **Organic (O)** or **Recyclable (R)**, built with TensorFlow/Keras and a pre-trained VGG16 network. The scenario: EcoClean, a waste-management organisation in GreenCity, wants to automate manual sorting, which is slow and error-prone.

This was the final project of an IBM/Coursera deep-learning course (graded 20/20).

## Approach

Two transfer-learning strategies are compared on the same data:

| Model | VGG16 layers | Learning rate | Test accuracy |
|---|---|---|---|
| Extract features | All frozen | 1e-4 | 86.5% |
| Fine-tuned | `block5` unfrozen | 1e-5 | 85.0% |

Both models put the same classifier head on top of VGG16: Flatten, Dense(512), Dropout(0.3), Dense(512), Dropout(0.3), Dense(1, sigmoid). They train with binary cross-entropy and Adam for 5 epochs.

**Data:** a reduced O-vs-R set with 800 training, 200 validation and 200 test images at 150x150 pixels (pixels rescaled to 0-1; 80/20 train/validation split). The notebook downloads it automatically.

## Results

| Extract features: accuracy | Fine-tuned: accuracy | Fine-tuned: loss |
|---|---|---|
| ![](images/extract_features_accuracy.png) | ![](images/fine_tuned_accuracy.png) | ![](images/fine_tuned_loss.png) |

Example predictions (test image index 1):

| Extract features | Fine-tuned |
|---|---|
| ![](images/extract_features_prediction.png) | ![](images/fine_tuned_prediction.png) |

With only 5 epochs and a small dataset, fine-tuning did not beat plain feature extraction. More epochs, data augmentation and a larger dataset are the obvious next steps.

## Run it

```bash
pip install -r requirements.txt
jupyter lab "Final project.ipynb"   # notebook with saved outputs
# or
python classify_waste.py            # same pipeline as a script
```

Training runs on CPU in roughly 15-30 minutes.

## Files

- `Final project.ipynb`: executed notebook with all outputs
- `classify_waste.py`: the same code as a standalone script
- `images/`: figures exported from the notebook
- `requirements.txt`: dependencies

## License

MIT, see [LICENSE](LICENSE).
