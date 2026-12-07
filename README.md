\# Lung Cancer Classification Using Deep Learning



\## Project Overview



This project focuses on classifying lung histopathology images into three categories using Deep Learning and Transfer Learning techniques.



The project compares two approaches:

1\. \*\*CNN-based Classification:\*\* Using pretrained CNN architectures with a newly trained classification head.

2\. \*\*Traditional Machine Learning:\*\* Extracting deep features from pretrained CNN models and classifying them using Support Vector Machine (SVM).



\## Dataset



The project uses three lung tissue image classes:



\- `lung\_aca` — Lung Adenocarcinoma

\- `lung\_n` — Normal Lung Tissue

\- `lung\_scc` — Lung Squamous Cell Carcinoma



| Class | Number of Images |

|---|---:|

| lung\_aca | 4,727 |

| lung\_n | 4,744 |

| lung\_scc | 4,724 |

| \*\*Total\*\* | \*\*14,195\*\* |



All images were resized to 224 × 224 pixels and normalized using ImageNet mean and standard deviation values.



The dataset was divided into training, validation, and testing sets using group-based splitting:



\- Training: 9,912 images

\- Validation: 2,130 images

\- Testing: 2,153 images



\*\*Dataset source:\*\* \[Add the confirmed dataset URL here]



\## Models and Methodology



Two pretrained CNN architectures were used:



\- \*\*ResNet50\*\*

\- \*\*GoogLeNet\*\*



The pretrained backbones were used as frozen feature extractors, with a new classification head trained for the three target classes.



The project also uses the extracted CNN features with an SVM classifier using an RBF kernel.



\### Approaches



\*\*Approach 1 — Deep Learning Classification\*\*

\- Pretrained ResNet50 and GoogLeNet.

\- Frozen feature extraction layers.

\- Trainable fully connected classification head.

\- Cross-entropy loss and Adam optimizer.



\*\*Approach 2 — CNN Features + SVM\*\*

\- Extract deep features from the pretrained CNNs.

\- Standardize extracted features.

\- Train an SVM classifier with an RBF kernel.

\- Select hyperparameters using validation data.



\## Evaluation



The models are evaluated using:



\- Accuracy

\- Precision

\- Recall

\- F1-score

\- Confusion Matrix



The `Results/` directory contains evaluation reports, CSV files, comparison results, and visualizations.



\## Project Structure



```text

Lung-Cancer-Classification/

│

├── Dataset Analysis.py

├── Dataset Cleaning.py

├── Feature Extraction.py

├── Final Comparison.py

├── GoogLeNet Model.py

├── Grad CAM.py

├── Group Validation.py

├── Image Prediction.py

├── Image Preprocessing.py

├── Model Evaluation.py

├── Remove Duplicates.py

├── ResNet50 Model.py

├── Results Visualization.py

├── Split Dataset.py

├── SVM Evaluation.py

├── Train GoogLeNet.py

├── Train ResNet50.py

├── Train SVM.py

├── UI.py

├── main.py

├── requirements.txt

├── Results/

└── README.md

```



Large dataset files, generated feature files, and saved model checkpoints are not included in this repository.



\## Installation



1\. Clone the repository:



```bash

git clone https://github.com/abdulrhmanatef17-hash/Lung-Cancer-Classification.git

cd Lung-Cancer-Classification

```



2\. Create and activate a virtual environment:



```bash

python -m venv .venv

.venv\\Scripts\\activate

```



3\. Install the required packages:



```bash

pip install -r requirements.txt

```



For GPU acceleration, install the PyTorch build compatible with your CUDA environment.



\## Running the Application



After preparing the required dataset and model checkpoint files, run:



```bash

python UI.py

```



\## Hardware and Software



\- Operating System: Windows 11

\- Python: 3.13

\- PyTorch: 2.7.1

\- Torchvision: 0.22.1

\- GPU: NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM)



\## Authors



\*\*Abdelrahman Atef\*\*



\## Disclaimer



This project is developed for educational and academic purposes. It is not intended to replace professional medical diagnosis.

