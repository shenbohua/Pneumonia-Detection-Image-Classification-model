# Pneumonia Diagnosis Classification Model

## Project Overview
This project aims to build a convolutional neural network (CNN) for binary classification of pneumonia diagnosis based on chest X-ray images. Pneumonia is a serious infectious disease that causes inflammation of the alveoli in one or both lungs. Every year, more children under the age of 5 die from pneumonia than from any other infectious disease, such as AIDS, malaria, or tuberculosis. Diagnosis is usually based on symptoms and physical examination, and chest X-ray is one of the key diagnostic methods. This project achieves intelligent distinction between pneumonia and normal chest conditions through deep learning technology, assisting clinical decision-making.

The project uses a labeled chest X-ray image dataset constructed by Hathan Khatkar, which contains 5,856 validated chest X-ray images. The images are divided into training and test sets, with different patients in each set. The label format of the images is: (Disease: Normal/Bacteria/Virus)-(Random Patient ID)-(Patient Image Number). The images are selected from a retrospective cohort of pediatric patients aged 1 to 5 years from Guangzhou Women and Children's Medical Center, and are posteroanterior (PA/AP) chest X-rays.

## Technical Approach
1. **Data Preprocessing**: To address the data imbalance issue in the dataset, **data augmentation** technology is used to expand existing samples and generate new training samples, improving the model's ability to learn from minority class samples.
2. **Model Architecture**: ResNet50 is used as the backbone network, and fine-tuned for the pneumonia diagnosis task to adapt to binary classification requirements. An **SE (Squeeze-and-Excitation) block** is embedded in the model to enhance the impact of key features on model decision-making by adaptively adjusting feature weights, thereby improving model performance.
3. **Overfitting Prevention Strategies**: **Early stopping** and **checkpoint** mechanisms are used during training to monitor validation set performance. Training stops when the model's generalization ability decreases, and the model weights with the best performance are saved.
4. **Class Weight Adjustment**: Adjusted class weights are set as a further precaution to mitigate the impact of imbalanced class representation during training, preventing the model from being biased towards the majority class.
5. **Model Evaluation**: After model training is completed, comprehensive evaluation of model performance is conducted through multi-dimensional indicators to verify the diagnostic accuracy and generalization ability of the model.

## Dataset Description
- **Source**: https://www.kaggle.com/datasets/tolgadincer/labeled-chest-xray-images/data
- **Scale**: A total of 5,856 chest X-ray images, divided into training and test sets by patient, with the test set containing independent patient data.
- **Labeling Rules**: The image naming labels contain three core pieces of information: disease type (Normal/Bacteria/Pneumonia/Virus), patient ID, and image number.
- **Clinical Background**: The images are from a retrospective cohort of pediatric patients aged 1-5 years at Guangzhou Women and Children's Medical Center, providing clinically relevant data support for the training of pediatric pneumonia diagnosis models.

## Environment Dependencies
```txt
numpy==2.3.3
matplotlib==3.10.6
seaborn==0.13.2
scikit-learn==1.7.2
tensorflow==2.20.0
pillow==11.3.0
scipy==1.16.2
pandas==2.3.3
```


## Quick Start
**1. Environment Setup**
```txt
# Clone the project
git clone https://github.com/shenbohua/Pneumonia-Detection-Image-Classification-model.git
cd Pneumonia-Detection-Image-Classification-model


# Install dependencies
pip install -r requirements.txt
```

**2. Path Correction**

Modify the corresponding parameters according to your own situation.

```txt
base_dir = './autodl-fs/data/'
train_dir = os.path.join(base_dir, 'train')
test_dir = os.path.join(base_dir, 'test')
save_path="ig_result.jpg"
cam_path="cam.jpg"
```


## License
This project is only used for academic research and learning, and follows the MIT open source license. For details, please refer to the LICENSE file.
