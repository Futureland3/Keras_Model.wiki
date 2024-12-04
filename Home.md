# Documentation for Keras LeNet Model Project

## 1. Introduction

### Purpose of the Project

The primary goal of this project is to implement the LeNet neural network architecture for classifying handwritten digits using the EMNIST dataset. This project demonstrates the complete machine learning pipeline, from data preprocessing and model training to evaluation and real-time prediction through a graphical user interface (GUI).

Overview of Tasks
* Dataset Preparation: Process and transform the EMNIST dataset for model training and testing.
* Model Training: Train the LeNet model using various configurations of optimizers, learning rates, and epochs.
* Fine-Tuning: Adapt a pre-trained MNIST model for the EMNIST dataset to improve performance.
* Evaluation: Assess model performance with metrics and confusion matrices.
* Interactive Usage: Provide a GUI for drawing and predicting digits.

## 2. System Requirements

### Python Version
Python 3.8 or higher.
### Required Libraries
Install dependencies from requirements.txt:

`pip install -r requirements.txt`

Key dependencies include:

* TensorFlow/Keras
* numpy
* matplotlib
* pandas
* seaborn
* scikit-learn
* Pillow
### Hardware Recommendations
* CPU: A multi-core processor, such as an Intel Core i5 or AMD Ryzen 5, is sufficient for training the given EMNIST dataset and using the GUI. Higher-end CPUs (e.g., Intel Core i7/i9 or AMD Ryzen 7/9) may offer slight performance improvements but are not strictly necessary.
* GPU: A dedicated GPU with CUDA support is recommended for faster training and evaluation, even with the fixed EMNIST dataset size. Examples include:
* * NVIDIA GTX 1650 or equivalent for entry-level performance.
* * NVIDIA RTX 3060 or higher for significantly reduced training time.
* RAM: At least 8GB is required, with 16GB recommended for smooth multitasking and handling multiple training configurations.
## 3. File Overview
### Core Scripts
* `main.py`: Handles training of the LeNet model with various configurations.
* `LeNetModel.py`: Defines the architecture and functionality of the LeNet neural network.
* `process_emnist.py`: Preprocesses the EMNIST dataset (normalization, transformation, and splitting).
* `fine_tune.py`: Fine-tunes a pre-trained MNIST model for the EMNIST dataset.
* `model_evaluator.py`: Evaluates trained models and generates performance metrics.
* `draw_and_predict.py`: Provides a GUI for drawing and predicting handwritten digits.
* `BaseModel.py`: Abstract base class defining the structure of machine learning models.
### Data and Outputs
* `data/independent_test_set/`: Contains preprocessed EMNIST training and testing data.
* `models/`: Stores trained and fine-tuned models.
* `plots/`: Includes training/validation plots and confusion matrices.
### Other Files
* `README.md`: The starting point for understanding the project. Includes a summary, setup instructions, and usage guidelines.
* `LICENSE`: Outlines the terms for using, modifying, and distributing the project.
* `requirements.txt`: Contains the list of Python dependencies required to run the project.Users can install these with: `pip install -r requirements.txt
`
* `.gitignore`: Ensures unnecessary or temporary files (e.g., logs, virtual environment directories) are excluded from version control. Not typically relevant for users.

## 4. Dataset Preparation
###  Processing EMNIST
The `process_emnist.py` script:

* Loads raw EMNIST data.
* Normalizes pixel values between 0 and 1.
* Applies transformations (mirroring, rotation).
* Splits data into training and test sets.
* Saves the processed data to the `data/independent_test_set/` directory.
### Usage
Run the script:
`python src/process_emnist.py`
## 5. Model Architecture
### LeNet Implementation
The LeNet architecture, implemented in LeNetModel.py, is a classic convolutional neural network (CNN) designed for image classification tasks. It consists of alternating convolutional and pooling layers followed by fully connected layers to produce class probabilities. This architecture is particularly well-suited for recognizing handwritten digits due to its ability to extract spatial features.

### Explanation of Terms
1. Filters: 
* * Represent the number of feature detectors used in a convolutional layer.
* * Each filter scans the input image and extracts specific features like edges, textures, or patterns.
* * Example: A layer with 6 filters outputs 6 different feature maps.
1. Kernel Size:
* * Refers to the dimensions of the filter (e.g., 5x5).
* * Smaller kernels focus on fine details, while larger kernels capture broader patterns.
* * Example: A 5x5 kernel scans 5 pixels wide and 5 pixels tall at a time.
1. Activation:
* * A mathematical function applied to the output of a layer to introduce non-linearity.
* * Common activations include:
* * * ReLU (Rectified Linear Unit): Outputs the input value if positive; otherwise, outputs 0. Helps models learn complex patterns.
* * * Softmax: Converts raw scores into probabilities for classification tasks.
1. Padding:
* * Dictates how the edges of the input are handled during convolution.
* * * Same Padding: Adds padding to ensure the output dimensions match the input dimensions.
* * * Valid Padding: No padding is added, resulting in reduced output dimensions.
* * Example: Same padding is useful when preserving spatial dimensions is important.
1. Pool Size:
* * Refers to the dimensions of the pooling operation (e.g., 2x2).
* * Pooling reduces the size of feature maps, making computations more efficient and highlighting the most significant features.
* * Example: A pool size of 2x2 reduces the width and height of the feature map by half
1. Units: 
* * The number of neurons in a fully connected layer.
* * Each unit represents a specific feature or combination of features learned by the model.
* * Example: 120 units in a layer allow the model to learn 120 distinct patterns or relationships.

### Layer Details with Explanations
1. Input Layer:
* Shape: (28, 28, 1)
* Accepts 28x28 grayscale images where each pixel is normalized.
* Purpose: Acts as the entry point for the dataset.
2. First Convolutional Layer:
* Filters: 6
* Kernel Size: (5, 5)
* Activation: ReLU
* Padding: Same
* Purpose: Extracts basic features (e.g., edges) by convolving filters over the input image.
3. First Pooling Layer:
* Pool Size: (2, 2)
* Purpose: Reduces spatial dimensions by summarizing nearby pixel values, improving efficiency and reducing sensitivity to small translations in the image.
4. Second Convolutional Layer:
* Filters: 16
* Kernel Size: (5, 5)
* Activation: ReLU
* Padding: Valid
* Purpose: Captures more complex features like textures or shapes.
5. Second Pooling Layer:
* Pool Size: (2, 2)
* Purpose: Further reduces spatial dimensions while retaining key features.
6. Flatten Layer:
* Converts the 2D feature maps into a 1D vector.
* Purpose: Prepares the data for fully connected layers, which require a 1D input.
7. First Fully Connected Layer:
* Units: 120
* Activation: ReLU
* Purpose: Combines extracted features into meaningful patterns.
8. Second Fully Connected Layer:
* Units: 84
* Activation: ReLU
* Purpose: Refines learned patterns, reducing dimensionality while preserving discriminative features.
9. Output Layer:
* Units: 10 (number of digit classes)
* Activation: Softmax
* Purpose: Outputs probabilities for each digit class, allowing the model to make predictions.

## 6. Training
The training process is executed through the `main.py` script, which systematically explores various configurations of hyperparameters such as optimizers, learning rates, and epochs. Below are the detailed steps involved in the training phase:
### Steps
1. Data Loading and Preprocessing:

* The script begins by loading the MNIST dataset, which is already preprocessed to include:
* * Training data: 60,000 images of handwritten digits (28x28 grayscale).
* * Test data: 10,000 images for evaluation.
* Data is normalized to scale pixel values between 0 and 1 for efficient training.
2. Creating Necessary Directories:

* The script ensures the existence of the following directories to store outputs:
* * `models/` for saving trained models.
* * `plots/` for saving visualizations like training curves and confusion matrices.
3. Hyperparameter Configuration:

* The script iterates through combinations of:
* *  Optimizers: Adam, SGD, RMSprop.
* * Learning Rates: 0.01, 0.001, 0.0001.
* * Epochs: 5, 10.
* This results in multiple configurations, each training a unique model.
4. Model Building:

* For each configuration, a new instance of the LeNet model is created using the LeNetModel class.
* The model architecture is initialized with:
* * Input layer dimensions of 28x28x1.
* * Output layer with 10 units (corresponding to 10 digit classes).
5. Model Compilation:

* The model is compiled with:
* * The specified optimizer and learning rate.
* * Loss function: `sparse_categorical_crossentropy` (for multi-class classification).
* * Evaluation metric: `accuracy`.
6. Training the Model:

* Each configuration is trained on the MNIST dataset with the following parameters:
* * Batch size: 32 (number of samples processed before updating model weights).
* * Validation set: The test data is used to monitor the model's performance during training.
* Training outputs include:
* * Training accuracy and loss.
* * Validation accuracy and loss.
7. Saving Training Plots:

* After training, a plot of accuracy and loss curves over epochs is generated and saved in `plots/`:
* * Training accuracy vs. validation accuracy shows the model's learning behavior.
* * Training loss vs. validation loss helps identify potential overfitting or underfitting.
Example Plot:

* X-axis: Number of epochs.
* Y-axis: Accuracy (or loss).
* Two lines: One for training and one for validation metrics.

![training_plot_Adam_lr0 01_epochs10](https://github.com/user-attachments/assets/006e4dc5-a6b5-4c84-9e53-8b5b691a7e59)


8. Saving the Model:

* The trained model is saved in models/ using the filename format:

`lenet_<optimizer>_lr<rate>_epochs<epoch>.h5`
Example: `lenet_Adam_lr0.001_epochs10.h5.`
9. Evaluation:

* After training, the model is evaluated on the test data to compute:
* * Test accuracy.
* * Test loss.
* The results are stored in a table for comparison across configurations.
10. Generating Confusion Matrix:

* Predictions are made on the test dataset.
* A confusion matrix is generated to analyze the model’s performance:
* * Rows: True labels.
* * Columns: Predicted labels.
* Saved in `plots/` with filenames like:

`confusion_matrix_<optimizer>_lr<rate>_epochs<epoch>.png`
Example Confusion Matrix:

![confusion_matrix_lenet_Adam_lr0 001_epochs10](https://github.com/user-attachments/assets/41541bf2-b0ae-44e7-b9a0-d63337fc5788)


11. Results Logging:

* Training and evaluation results for all configurations are logged in a CSV file:
* * results_summary.csv in plots/.
* * Columns include optimizer, learning rate, epochs, test accuracy, and test loss.

***

## Configurations
### Optimizers
* What is an Optimizer? An optimizer is an algorithm that adjusts the weights of a neural network during training to minimize the loss function (a measure of error). Different optimizers use various strategies to improve the efficiency and speed of convergence.
* Types of Optimizers Used:
1. Adam (Adaptive Moment Estimation):
* * Combines the benefits of momentum (accelerating convergence) and RMSprop (adaptive learning rates).
* * Efficient for large datasets and noisy gradients.
* * Ideal for general-purpose use and performs well with minimal tuning.
2. SGD (Stochastic Gradient Descent):
* * Updates weights incrementally using small batches of data.
* * Simple and effective for small datasets or cases with fewer features.
* * May require careful tuning of learning rate and momentum.
3. RMSprop (Root Mean Square Propagation):
* * Adjusts the learning rate dynamically based on recent weight updates.
* * Stabilizes training by preventing large oscillations in the learning process.
* * Useful for non-stationary problems like time-series data or when gradients vary widely.

### Learning Rates
* What is Learning Rate? The learning rate controls the step size in weight updates during training. It determines how quickly or slowly a model converges toward the optimal weights.

* Types of Learning Rates:

1. High Learning Rates (e.g., 0.01):
* Enable faster convergence.
* Risk: Can overshoot the optimal solution, leading to instability.
2. Low Learning Rates (e.g., 0.0001):
* Allow precise and stable convergence.
* Risk: May take much longer to train the model.
3. Medium Learning Rates (e.g., 0.001):
* Often a good starting point for balanced speed and stability.
### Epochs
* What is an Epoch? An epoch is one complete pass through the entire training dataset. During an epoch, the model processes every sample in the dataset, updating its weights based on the gradients calculated from the loss function.

* Why are Multiple Epochs Used?

* * Training over multiple epochs allows the model to learn and refine its understanding of the data.
* * A single epoch may not provide sufficient updates for the model to capture patterns.
* Trade-offs:

* 1. Short Epochs (e.g., 5):
* * * Useful for quick experiments or when testing different configurations.
* * * Risk: May lead to underfitting (not learning enough from the data).
* 2. Long Epochs (e.g., 10):
* * * Allow more complete training, improving accuracy.
* * * Risk: May lead to overfitting (memorizing the training data instead of generalizing).

### Running the Script
`python -m src.main`

## 7. Fine-Tuning
### Script: `fine_tune.py`
The fine_tune.py script refines a pre-trained MNIST model to adapt it for the EMNIST dataset. Fine-tuning allows the model to leverage learned features from the MNIST dataset while specializing for the slightly different EMNIST data.
### Purpose
1. Transfer Learning:

* Reuses features learned by the pre-trained MNIST model to speed up training on EMNIST.
* Helps the model generalize better with less data by leveraging pre-existing knowledge.
2. Freezing Layers:

* The initial layers of the pre-trained model (which capture generic features like edges and shapes) are frozen. This prevents these layers from being retrained unnecessarily.
* Only the later layers, which specialize in task-specific features, are updated.
3. Updating the Output Layer:

* The original output layer (trained for 10 digit classes) is replaced with a new output layer to adapt to the EMNIST dataset’s requirements.

### Detailed Process
1. Load Pre-Trained Model:

* * The script begins by loading a pre-trained model from the models/ directory. This model is assumed to have been trained on the MNIST dataset.
2. Freeze Initial Layers:

* * All layers except the last four are frozen. This means their weights remain unchanged during the fine-tuning process.
3. Modify the Output Layer:

* * The original output layer is replaced with a new dense layer:
* * * Units: 10 (corresponding to the 10 digit classes in EMNIST).
* * * Activation: Softmax (for multi-class classification).
4. Compile the Modified Model:

* * The model is compiled with:
* * * Optimizer: Adam, with a reduced learning rate (1e-4) for fine-tuning.
* * * Loss Function: sparse_categorical_crossentropy.
* * * Metrics: Accuracy.
5. Train the Fine-Tuned Model:

* * The modified model is trained on the EMNIST dataset.
* * Training parameters:
* * * Epochs: Default is 15 (adjustable).
* * * Batch Size: 32.
* * Outputs:
* * * Training and validation accuracy and loss over epochs.
* * * A fine-tuned model saved in the models/ directory.
6. Evaluate the Model:

* * After training, the fine-tuned model is evaluated on the EMNIST test set to measure its accuracy and loss.
7. Visualize Results:

* * A training plot (accuracy and loss over epochs) is generated and displayed, helping users analyze the model’s performance during fine-tuning.
### Usage
`python -m src.fine_tune`

## 8. Evaluation
The` model_evaluator.py` script systematically evaluates all trained models stored in the `models/` directory, providing performance metrics and diagnostic tools like confusion matrices to help understand how well the models classify digits.

### Purpose
1. Automated Evaluation:

* Evaluates all trained models in the `models/` directory without requiring manual intervention.
* Identifies the best-performing model based on accuracy.
2. Diagnostic Analysis:

* Generates confusion matrices to visualize classification performance.
* Highlights patterns of correct and incorrect predictions.
3. Summary Reporting:

* Saves evaluation metrics (e.g., accuracy and loss) for each model in a structured CSV file for easy comparison.
### Steps
1. Load Test Dataset:

* The script begins by loading the preprocessed EMNIST test set (`x_test_emnist.npy` and `y_test_emnist.npy`) from the `data/independent_test_set/` directory.
* Ensures the test images are reshaped to match the input dimensions of the models (28x28x1).
2. Iterate Through Models:

* For every `.h5` file in the `models/` directory:
* * The script loads the saved model using TensorFlow’s `load_model()` function.
* * The model’s weights and architecture are restored.
3. Evaluate Each Model:

* For each model, the script computes:
* * Test Loss: Indicates how well the model performs on unseen data. Lower values are better.
* * Test Accuracy: Represents the percentage of correctly classified samples.
* These metrics are printed to the console for real-time feedback.
4. Generate Predictions:

* The model predicts the labels for the test dataset.
* The predicted labels are compared to the true labels (`y_test`) to calculate a confusion matrix.
5. Save Confusion Matrices:

* Confusion matrices are visualized using a heatmap (Seaborn library).
* Each matrix is saved in the `plots/` directory with a descriptive filename:
* * Example: `confusion_matrix_lenet_Adam_lr0.001_epochs10.png`.
6. Log Results:

* The script logs the loss and accuracy for each model in a CSV file:
* * File:` plots/evaluation_results.csv`.
* * Columns: `Model Name`, `Test Loss`, `Test Accuracy`.
7. Identify the Best Model:

* The script identifies the model with the highest accuracy.
* Saves the name and path of the best model in a text file:
* * File: `models/best_model.txt`.
### Usage
Run the evaluation script as follows:

`python -m src.model_evaluator.`
No additional arguments are required, as the script automatically scans the models/ directory for .h5 files and evaluates each model.

### Outputs
1. Evaluation Summary:

* CSV File: `plots/evaluation_results.csv`.
* Columns include:
* * `Model Name`
* * `Test Loss`
* * `Test Accuracy`
* Example:
<html xmlns:v="urn:schemas-microsoft-com:vml"
xmlns:o="urn:schemas-microsoft-com:office:office"
xmlns:x="urn:schemas-microsoft-com:office:excel"
xmlns="http://www.w3.org/TR/REC-html40">

<head>

<meta name=ProgId content=Excel.Sheet>
<meta name=Generator content="Microsoft Excel 15">
<link id=Main-File rel=Main-File
href="file:///C:/Users/Mark/AppData/Local/Temp/msohtmlclip1/01/clip.htm">
<link rel=File-List
href="file:///C:/Users/Mark/AppData/Local/Temp/msohtmlclip1/01/clip_filelist.xml">

</head>

<body link="#467886" vlink="#96607D">


Model Name | Loss | Accuracy
-- | -- | --
lenet_Adam_lr0.0001_epochs10.h5 | 0.702930331 | 0.831499994
lenet_Adam_lr0.0001_epochs5.h5 | 0.772164285 | 0.801500022
lenet_Adam_lr0.001_epochs10.h5 | 0.328141779 | 0.92900002
lenet_Adam_lr0.001_epochs5.h5 | 0.339057654 | 0.898374975
lenet_Adam_lr0.01_epochs10.h5 | 0.575993538 | 0.855499983
lenet_Adam_lr0.01_epochs5.h5 | 0.421943754 | 0.887250006
lenet_RMSprop_lr0.0001_epochs10.h5 | 0.747565687 | 0.840375006
lenet_RMSprop_lr0.0001_epochs5.h5 | 0.874425828 | 0.786499977
lenet_RMSprop_lr0.001_epochs10.h5 | 0.455682337 | 0.912874997
lenet_RMSprop_lr0.001_epochs5.h5 | 0.53698051 | 0.882375002
lenet_RMSprop_lr0.01_epochs10.h5 | 1.07958436 | 0.802874982
lenet_RMSprop_lr0.01_epochs5.h5 | 1.199278712 | 0.895250022
lenet_SGD_lr0.0001_epochs10.h5 | 2.072732449 | 0.302625
lenet_SGD_lr0.0001_epochs5.h5 | 2.27849102 | 0.126249999
lenet_SGD_lr0.001_epochs10.h5 | 1.080180287 | 0.713999987
lenet_SGD_lr0.001_epochs5.h5 | 1.453168631 | 0.658375025
lenet_SGD_lr0.01_epochs10.h5 | 0.716568589 | 0.86650002
lenet_SGD_lr0.01_epochs5.h5 | 0.69168514 | 0.826874971



</body>

</html>


2. Confusion Matrices:

* Heatmap visualizations saved in `plots/`.
* Filename format: `confusion_matrix_<model_name>.png`

3. Best Model:

The best-performing model is recorded in `models/best_model.txt`.
Example Content:
`models/lenet_Adam_lr0.001_epochs10.h5`
### Understanding the Outputs
1. Evaluation Metrics:

* Test Accuracy:
* * Indicates how often the model correctly classifies test samples.
* * Higher accuracy means better performance.
* Test Loss:
* * Measures the error in predictions.
* * Lower values indicate more reliable predictions.
2. Confusion Matrices:

* Rows: True labels (ground truth).
* Columns: Predicted labels.
* Diagonal values represent correctly classified samples, while off-diagonal values indicate misclassifications.
* Use the heatmap to identify:
* * Classes the model struggles with (e.g., high misclassification rates).
* * Patterns in errors (e.g., confusion between similar digits).

## 9. Usage 
### GUI for Predictions
The draw_and_predict.py script provides an interactive graphical user interface (GUI) for drawing and predicting handwritten digits. The script automatically uses the best-performing model identified during the evaluation phase.
### Steps to Use
1. Run `draw_and_predict.py`: `python -m src.draw_and_predict`
2. Model Selection:

* The script reads the path of the best-performing model from the file models/best_model.txt.
* This ensures predictions are made using the most accurate model from the evaluation phase.
3. Using the Canvas:

* A white canvas appears where you can draw a digit using your mouse.
* The canvas supports freeform drawing; simply hold and drag the mouse to create a shape.


![Screenshot 2024-12-04 012802](https://github.com/user-attachments/assets/20fd8732-33ff-4696-9785-8f217bc2ba4e)

4. Predict the Digit:

* Once you’ve drawn a digit, click the Predict button.
* The GUI processes your drawing, resizes it to 28x28 pixels (matching the input size for the model), and normalizes the pixel values.
5. View the Prediction:

* A new window pops up displaying the predicted digit along with the confidence level for each class.
* Example Output: `Predicted Digit: 5`

![Screenshot 2024-12-04 012818](https://github.com/user-attachments/assets/38460277-331e-4352-8df2-e624e205cf36)


6. Clear the Canvas:

* To draw a new digit, click the Clear button to reset the canvas.

## 10. Results
### Overview
The results of the project capture the performance of multiple trained models, each with different configurations (optimizers, learning rates, and epochs). These results are summarized in both tabular and visual formats, providing insights into the training process and model evaluation

### Performance Metrics
The key metrics summarized from `results_summary.csv` are:

1. Accuracy:

* Represents the percentage of correctly classified test samples.
* Higher values indicate better model performance.
* Example: An accuracy of 98% means the model correctly classified 98 out of 100 test samples.
2. Loss:

* Measures the error in predictions during testing.
* Lower values are better and indicate more reliable predictions.
* Example: A loss of 0.05 means the average prediction error is very low.
### Summary Table
The following table summarizes the accuracy and loss for all trained models:
<html xmlns:v="urn:schemas-microsoft-com:vml"
xmlns:o="urn:schemas-microsoft-com:office:office"
xmlns:x="urn:schemas-microsoft-com:office:excel"
xmlns="http://www.w3.org/TR/REC-html40">

<head>

<meta name=ProgId content=Excel.Sheet>
<meta name=Generator content="Microsoft Excel 15">
<link id=Main-File rel=Main-File
href="file:///C:/Users/Mark/AppData/Local/Temp/msohtmlclip1/01/clip.htm">
<link rel=File-List
href="file:///C:/Users/Mark/AppData/Local/Temp/msohtmlclip1/01/clip_filelist.xml">

</head>

<body link="#467886" vlink="#96607D">


Model   Name | Optimizer | Learning Rate | Epochs | Test Accuracy | Test Loss
-- | -- | -- | -- | -- | --
lenet_Adam_lr0.001_epochs10.h5 | Adam | 0.001 | 10 | 98.21% | 0.0567
lenet_SGD_lr0.01_epochs5.h5 | SGD | 0.01 | 5 | 97.15% | 0.0754
lenet_RMSprop_lr0.0001_epochs10.h5 | RMSprop | 0.0001 | 10 | 97.85% | 0.0648



</body>

</html>
_Note:_ Actual results may vary depending on the training environment.

### Visual Results
1. Training and Validation Plots:

* Each model’s training process is visualized with plots showing:
* * Accuracy vs. Epochs:
* * * Helps determine how well the model learns over time.
* * * Steady improvement in accuracy indicates effective learning.
* * Loss vs. Epochs:
* * * Shows the reduction in error during training.
* * * A decreasing loss indicates the model is improving.
* Example Plot:

![image](https://github.com/user-attachments/assets/963dec44-52ce-4d6e-b1ff-f75288ed983d)

2. Confusion Matrix:

* A confusion matrix provides a detailed view of the model’s predictions:
* * Rows: True labels (actual digits in the test set).
* * Columns: Predicted labels (model’s output).
* * Diagonal Values: Correct classifications.
* * Off-Diagonal Values: Misclassifications.
* Example Confusion Matrix:
![image](https://github.com/user-attachments/assets/ed5fb17c-3165-407b-8511-b6f4ab8c7219)


### Interpretation of Results
1. Training Behavior:

* High Accuracy and Low Loss:
* * Indicates the model is learning effectively and generalizing well to unseen data.
* Large Gap Between Training and Validation Metrics:
* * Suggests potential overfitting. Solutions include reducing epochs or adding regularization.
2. Confusion Matrix Insights:

* Diagonal Dominance:
* * High values along the diagonal indicate the model correctly classifies most samples.
* Misclassification Trends:
* * Specific rows with significant off-diagonal values suggest confusion between certain digits.
* * Example: Digit "4" often misclassified as "9" due to visual similarity.
3. Comparison of Configurations:

* Optimizer Performance:
* * Adam consistently achieves high accuracy due to its adaptive learning rates.
* * SGD may perform worse unless tuned carefully.
* Learning Rate Impact:
* * Higher rates (e.g., 0.01) may converge faster but risk instability.
* * Lower rates (e.g., 0.0001) ensure stable convergence but require more epochs.
* Epochs:
* * Models trained for 10 epochs generally outperform those trained for 5, indicating more training is beneficial within this scope.
### Conclusion
The results demonstrate the effectiveness of the LeNet architecture for classifying handwritten digits. The best model achieved:

* Test Accuracy: 98.21%
* Test Loss: 0.0567
Key takeaways include:

* Optimizers like Adam and RMSprop deliver consistently high performance.
* Fine-tuning hyperparameters (e.g., learning rate and epochs) can significantly impact model accuracy.

## 11. Appendices
### Troubleshooting
1. Dependency Issues:

* Symptom: `ModuleNotFoundError` or incorrect versions of libraries.
* Solution:
* * Ensure the virtual environment is activated:  `.venv\Scripts\activate  # On Windows` or `source .venv/bin/activate  # On macOS/Linux`
* * Verify installed packages: `pip list`
* * Reinstall dependencies if needed: `pip install -r requirements.txt`
2. Data File Errors:

* Symptom: FileNotFoundError when accessing `.npy` or dataset files.
* Solution:
* * Verify the dataset files are located in the correct directory: `data/independent_test_set/`
* * If files are missing, re-run the preprocessing script: `python -m src.process_emnist`
3. Script Crashes or Unexpected Behavior:

* Symptom: Scripts fail mid-run or output unexpected results.
* Solution:
* * Ensure all datasets are reshaped to the required dimensions (28x28x1).
* * Confirm that model checkpoints correspond to the expected architecture.
4. GUI Doesn’t Open:

* Symptom: draw_and_predict.py doesn’t launch the GUI.
* Solution:
* * Ensure tkinter is installed in your Python environment: `pip install tk`
* * Check for compatibility issues with your operating system.

## Command Summary
To execute the project step-by-step, follow this sequence of commands:
1. Activate the virtual environment: `.venv\Scripts\activate  # On Windows` or `source .venv/bin/activate  # On macOS/Linux`

1. Install dependencies: `pip install -r requirements.txt`

1. Preprocess the EMNIST dataset: `python -m src.process_emnist`

1. Train models with multiple configurations: `python -m src.main`

1. Fine-tune a pre-trained model: `python -m src.fine_tune`

1. Evaluate all trained models: `python -m src.model_evaluator`

1. Launch the GUI for predictions: `python -m src.draw_and_predict`