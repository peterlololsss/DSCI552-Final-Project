# DSCI 552 Final Project: Transfer Learning for Image Classification

Ivan Sun (GitHub: peterlololsss)

The notebook is `notebook/Sun_Ivan_Final_Project.ipynb`. It classifies seven scene classes with frozen ImageNet features from ResNet50, ResNet101, EfficientNetB0 and VGG16. The images are in `data/seg_train/` and `data/seg_test/`, and the notebook reads them through relative paths, so it runs from a fresh clone.

```
pip install -r requirements.txt
jupyter lab notebook/Sun_Ivan_Final_Project.ipynb
```

On an Apple Silicon Mac, `pip install tensorflow-metal==1.2.0` adds GPU support for TensorFlow 2.18. The first code cell turns off TensorFlow's graph optimizer, which works around a Metal bug that skips the ReLU in VGG16's dense layers; on other platforms the line has no effect on results.
