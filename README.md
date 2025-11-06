# AI-Powered Image Classification System Project Report

## 1. Introduction
- To design, train, and evaluate an AI model capable of classifying images into multiple categories using deep learning techniques.
- To classify 5 diffrent class of flowers - rose, daisy, sunflower, dandelion, tulip

## 2. Objectives
- To apply proper image data processing technique
- To design and train a flower classifying model using CNN
- To evaluate and analyze flower_model's performance  
- To use flower_model for deployment 

## 3. Dataset & Preprocessing [`Preprocessing`](/notebooks/data_preprocessing.ipynb)

### 3.1 Dataset
- Used custom flower dataset
- 5 flower class - rose, daisy, sunflower, dandelion, tulip
- Split the data into training (70%), validation (15%), and testing (15%)
- Used [`flowerdata_divider.ipynb`](notebooks/flowerdata_divider.ipynb) to organize and split all the flower class data into data splits

### 3.2 Data Pre-processing
- Labelled flower's class name with numeric label
- Re-sized all images into 64x64
- Set the color channel of all images to RGB
- Normalized RGB value from (0-255) to (0-1)

### 3.3 Dataset Creation
- Created a dataset by converting all images into numpy array along with their class label
- Shuffled dataset to prevent bias

### 3.4 Dataset Visualization
- Visualized first 10 images with matplotlib  
- ![Alt text](/pics/pre-processed_dataset.png)

### 3.5 Saved Dataset
- [`dataset.pkl`](processed_data/dataset.pkl)

## 4. Model Development

### 4.1 Dataset Pre-processing
- Converted class labels into one-hot labels
- Augmented training data to reduce overfitting

### 4.2 CNN Building
- **First Block [Detects blobs, edges, lines]**
  - First Layer: Conv2D, hyperparameters - [filters: 32, activation: relu, kernel_size: 3x3]
  - Second Layer: BatchNormalization - Normalizes output from first layer
  - Third Layer: MaxPooling2D - Reduces feature map
- **Second Block [Detects petal edges, petal lines]**
  - First Layer: Conv2D, hyperparameters - [filters: 64, activation: relu, kernel_size: 3x3, padding: same]
  - Second Layer: BatchNormalization - Normalizes output from first layer
  - Third Layer: MaxPooling2D - Reduces feature map
- **Third Block [Detects petals, stems, flower center]**
  - First Layer: Conv2D, hyperparameters - [filters: 128, activation: relu, kernel_size: 3x3, padding: same]
  - Second Layer: BatchNormalization - Normalizes output from first layer
  - Third Layer: MaxPooling2D - Reduces feature map
- Flatten Layer: 3D output → 1D Vector
- Dense + Dropout Layer  

![CNN Sequential](/pics/CNN_Sequential.png)

### 4.3 Model Training
- Optimizer: adam
- Loss: categorical_crossentropy
- Metrics: accuracy
- Epochs: 25  
- Batch size: 32

### 4.4 Saved Model
- [`dataset.pkl`](flower_model.h5)

## 5. Model Evaluation

### Accuracy
![Alt text](/pics/accuracy.png)

### Loss
![Alt text](/pics/loss.png)

### 5.1 Evaluation on validation data
- Accuracy: 0.6464  
- Loss: 1.0173

### 5.2 Evaluation on testing data
- Accuracy: 0.6743  
- Loss: 0.9543

### 5.3 Confusion Matrix
![Alt text](/pics/confusion_matrix.png)

### 5.4 Precision, Recall, F1 Score
![Alt text](/pics/precision_recall.png)

## 6. Deployment
- Used Streamlit to deploy locally

## 7. Issues & Improvements

### 7.1 Issue: Dataset was ordered, sequentially class-wise
- Fix: Shuffled dataset randomly to prevent bias

### 7.2 Issue: Overfitting in classifier
- Fix: Used more data images and augmented dataset
- Initial accuracy  
![Accuracy](/pics/accuracy_1.png)
- Initial loss  
![Loss](/pics/loss_1.png)

## 7. Additional Ideas
- Sometimes the user might upload an image that is not in any of the five flower classes.
- Added a confidence check based on the model’s softmax output.
- If the confidence is below a certain threshold, the image is treated as unknown or random. 

## 8. Conclusion
- Developed a CNN model that can identify five different types of flowers.
- Prepared and augmented the dataset to enhance the model’s learning and performance.
- Assessed the model with metrics like accuracy, loss, confusion matrix, and precision/recall, achieving satisfactory results.
- Added a confidence-based mechanism to detect images outside the known flower classes.
- Set up a local Streamlit app to allow interactive use of the model.

## 9. Demo
- **Sunflower**  
  ![Alt text](/pics/sunflower.png)
- **Rose**  
  ![Alt text](/pics/rose.png)
- **Tulip**  
  ![Alt text](/pics/tulip.png)
- **Maple**  
  ![Alt text](/pics/maple.png)
- **Bicycle**  
  ![Alt text](/pics/cycle.png)
