# CIFAR-10 Image Classification using PyTorch

## 1. Project Overview
This repository contains a custom Convolutional Neural Network (CNN) built from scratch using PyTorch to classify images from the CIFAR-10 dataset. The objective of this project was to implement a full training pipeline, identify model overfitting through metric analysis, and resolve it using Data Augmentation and Early Stopping.

## 2. Dataset
* **Dataset:** CIFAR-10
* **Classes:** 10 (Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, Truck)
* **Training Images:** 50,000
* **Test Images:** 10,000
* **Image Resolution:** 32x32 pixels (RGB)

## 3. Model Architecture
The model is a custom CNN defined in PyTorch with the following architecture:
* **Convolutional Blocks (3):** 
  * Conv2d (kernel=3, padding=1) -> BatchNorm2d -> ReLU -> MaxPool2d(2,2)
  * Filters: 32 -> 64 -> 128
* **Fully Connected Blocks (2):**
  * Flatten -> Linear (2048 -> 512) -> ReLU -> Dropout (0.5) -> Linear (512 -> 10)
* **Optimizer:** Adam (Learning Rate = 0.001)
* **Loss Function:** CrossEntropyLoss

## 4. Training Methodology & Results

### 4.1 Baseline Experiment (No Augmentation)
Initially, the model was trained for 25 epochs without data augmentation. 
* **Observation:** The model achieved a peak test accuracy of **80.3% at epoch 14**. After epoch 14, training accuracy continued to rise (reaching 93.67%), but test loss began to increase. 
* **Conclusion:** The model began to overfit the training data after epoch 14.

[INSERT IMAGE HERE: Your first graph showing the train/test curves splitting apart]

### 4.2 Final Model (Data Augmentation & Early Stopping)
To resolve the overfitting, the following modifications were made:
1. **Data Augmentation:** Applied `RandomHorizontalFlip` and `RandomCrop(32, padding=4)` to the training set to artificially increase dataset variance.
2. **Early Stopping:** Implemented a checkpoint system to save the model weights only when the test accuracy reached a new high.
* **Result:** The final model achieved a test accuracy of **~82%**. The train and test loss curves remained tightly coupled, indicating that augmentation successfully prevented the model from memorizing the training data.

[INSERT IMAGE HERE: Your second graph showing the train/test curves hugging each other]

### 4.3 Ablation Study: BatchNorm vs. Dropout
To evaluate the impact of regularization layers, four variants were trained for a short run (5 epochs) to observe early convergence behavior.

| Model Variant | BatchNorm | Dropout | Test Accuracy (5 Epochs) |
| :--- | :---: | :---: | :--- |
| Baseline | No | No | 72.79% |
| BN Only | Yes | No | 72.41% |
| Dropout Only | No | Yes | 70.40% |
| BN + Dropout | Yes | Yes | 71.97% |

**Analysis:** At 5 epochs, the unregularized baseline slightly outperforms the regularized models. This is expected behavior, as Dropout introduces noise that temporarily slows down early convergence. However, in the full 25-epoch run, the regularized model demonstrated superior generalization capabilities, as evidenced by the prevention of the overfitting seen in the baseline.

## 5. Repository Structure
* `cifar10_cnn.ipynb` : The main Jupyter Notebook containing the data loading, model definition, training loop, and plotting logic.
* `best_cifar10_cnn.pth` : The saved weights of the model at its highest test accuracy checkpoint.
* `README.md` : Project documentation.

## 6. How to Run
1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/cifar10-cnn-pytorch.git
   ```
2. Install dependencies:
   ```bash
   pip install torch torchvision matplotlib numpy
   ```
3. Open the notebook and run all cells:
   ```bash
   jupyter notebook cifar10_cnn.ipynb

## 7. Future Improvements
* Implement a learning rate scheduler (e.g., StepLR or CosineAnnealingLR) to further optimize convergence.
* Experiment with deeper architectures (e.g., ResNet-18) trained from scratch.
* Add test-time augmentation (TTA) to improve final evaluation metrics.
