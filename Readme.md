# **Industrial Machine Classifier (CNN & InceptionNet-V3)**

This project details the development of an image classification model to identify four types of industrial machinery: **CNC Machines, Lathe Machines, 3D Printers, and Hydraulic Press Machines**.

The study compares three different architectures:

1. A **Custom CNN** trained from scratch (Baseline: 74.81% accuracy)  
2. **MobileNetV3-Small** (Transfer Learning attempt, failed with 41.48% accuracy)  
3. **InceptionNet-V3** (Transfer Learning, successful with **87.23% Test Accuracy**)

The final, high-performance InceptionNet-V3 model is converted to the TensorFlow Lite (.tflite) format for efficient deployment on mobile or edge devices.

## **Project Workflow**

The project is broken down into a sequential pipeline, with scripts for each step:

1. **Data scraper.py**: Scrapes images from Google and Bing for the four target classes using various keywords.  
2. **1 Split Folders.py**:  
   * Flattens the directory structure of the scraped images.  
   * Splits the master dataset into train, val, and test folders using an 80/10/10 ratio.  
3. **Model Training**:  
   * **CNN Training.py**: Trains the custom "weaker" CNN model from scratch.  
   * **2 Training.py**: Trains the (unsuccessful) MobileNetV3 transfer learning model.  
   * *(Note: The successful InceptionNet-V3 training script is detailed in the report, following a similar structure).*  
4. **3 Splits Integrity checker.py**: A utility script to check the number of samples and class indices in the generated test split.  
5. **4 Accuracy Test.py**:  
   * Loads a saved .keras model.  
   * Evaluates it against the unseen test set.  
   * Provides a method to test a single image and print the confidence for each class.  
6. **Convert to TFLITE.py**: Loads the final trained .keras model, applies optimizations, and saves it as machine\_classifier.tflite.

## **How to Use This Project**

1. **Clone the Repository**  
   git clone \[https://github.com/your-username/your-repository-name.git\](https://github.com/your-username/your-repository-name.git)  
   cd your-repository-name

2. **Create a Virtual Environment (Recommended)**  
   python \-m venv venv  
   source venv/bin/activate  \# On Windows: venv\\Scripts\\activate

3. **Install Dependencies**  
   pip install \-r requirements.txt

4. **Prepare Data**  
   * Create a folder named ML Dataset.  
   * Run the data scraper:  
     python "Data scraper.py"

   * Once scraping is complete, run the splitting script:  
     python "1 Split Folders.py"

   * This will create a new folder ML\_SPLIT with train, val, and test subdirectories.  
5. **Train a Model**  
   * Create a models/ directory to store training outputs.  
   * Run one of the training scripts:  
     python "CNN Training.py"

   * *Note: You will need to modify the file paths in all scripts to use relative paths (e.g., 'models/' instead of 'E:/ML\_Training/models'). See the "Important Note on Paths" section.*  
6. **Evaluate the Model**  
   * Modify 4 Accuracy Test.py to point to the model you want to test.  
   * Run the script:  
     python "4 Accuracy Test.py"

7. **Convert to TFLite**  
   * Modify Convert to TFLITE.py to point to your final .keras model.  
   * Run the script:  
     python "Convert to TFLITE.py"

## **Final Results**

The InceptionNet-V3 model proved to be the most effective, achieving a final, unbiased accuracy of **87.23% on the test set**.

| Model | Architecture | Best Accuracy |
| :---- | :---- | :---- |
| Custom CNN | De Novo (From Scratch) | 74.81% |
| MobileNetV3 | Transfer Learning | 41.48% (Failed) |
| **InceptionNet-V3** | **Transfer Learning** | **87.23% (Success)** |

## **Credits**

This project was developed by:

* Harsh Pandya