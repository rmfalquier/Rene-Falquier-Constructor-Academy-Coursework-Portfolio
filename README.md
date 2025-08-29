# Constructor Academy Data Science Certificate
# René Falquier Coursework Portfolio
**Motivation:** The purpose of this repository is to showcase some of the project-work completed in order to receive my certificate in Data Science from [Constructor Academy](https://academy.constructor.org/data-science/zurich) (Fall 2024 batch, Zürich). Although not an exhaustive showcase of the certificate coursework and corresponding skillsets, it is nonetheless a valuable insight into the progression of machine-learning related work from basic data-wrangling through CNNs:

1. [Aviation Emergency Data Exploration](#project-1-aviation-data-exploration) 
2. [ML for Churn Analysis and Prediction](#project-2-churn-analysis) 
3. [CNNs and Transfer Learning for Brain Tumor Detection](#project-3-cnns-and-transfer-learning-for-brain-tumor-detection) 

**NOTE** This coursework is separate to my related, but separate, Constructor Academy industry-project, which can be found [here](https://github.com/rmfalquier/FFL_delay_predictor). 

### Team-Members
I was lucky enough to have met [Ralf Reuvers](https://www.linkedin.com/in/ralf-reuvers-265b34282/), [Christian Schmid-Schönbein](https://www.linkedin.com/in/christian-schmid-sch%C3%B6nbein-86730668/), and [Roberto Gonzalez](https://www.linkedin.com/in/-ragd/) during my bootcamp. I enjoyed working with each of them on these three projects, and can recommend them fullheartedly. 

# Project 1: Aviation Data Exploration, SQUAWKing and Learning
## Motivation
The purpose of the project was to gain experience framing a reasearch question, sourcing data, cleaning it, and presenting results. 

Due to time-constraints, we found an interesting dataset first, and then framed a research question around it. The date we found was a list corresponding to flights that declared an in-flight emergency (as defined by aircraft transponder SQUAWK code 7700) compiled by the [OpenSkyNetwork](https://opensky-network.org/)

## Goal / Research Question
We wanted to establish whether the number of in-flight emergencies for a given aircraft-model is proportional to the number of instances of that aircraft-model which were produced. 

## Approach
### 1a. Data Extraction
**[Aircraft Data Extraction Notebook](Aviation_Emergency_Analysis/Notebooks/01_API_aircraft_data_extraction_by_registration.ipynb)**

Aircraft identification is challenging because the identifying keys - aircraft registration number (similar to a car's physical license plate) and the aircraft's Icao24 Transponder Identification Code (like a digitical license plate) - are both mutable. However, we noticed that pairing on both creates a more unique identification. 

Using the list of in-flight emergencies provided on the [OpenSkyNetwork](https://opensky-network.org/), as well as their API for flight data, we were able to pair the aircraft that had declared emergencies with a wider set of information about those aircraft using the corresponding API.

### 1b. Data Cleaning and Compiling
**[Aircraft Data Cleaning and Compiling Notebook](Aviation_Emergency_Analysis/Notebooks/02_aircraft_data_response_extraction_to_df.ipynb)**

Having a good set of raw data, we compiled it into a Pandas datafame for further analysis. In parallel, we conducted an intensive manual internet search (sometimes you just have to roll up your sleeves) and built a dictionary for the aircraft manufacturers and the number of each aircraft model present in our dataset which had been produced to date. 

### 1c. Data Extraction
**[Statistical Comparison Notebook](Aviation_Emergency_Analysis/Notebooks/03_statistical_comparison.ipynb)**

Having a clean dataset and a parallel dictionary for the number of each aircraft model produced (feature name "productionLine"), we performed a set of statistical tests and settled on a z-test for proportions to establish whether the difference between the proportion of emergencies and the proportion of production was statistically significant.

## Results
### Full Dataset with Highlighted Outliers
![Dataset with outliers](01_Aviation_Emergency_Analysis/Images/outliers_highlight.png)
### Top 5 Overrepresented Outliers
![Overrepresented Outliers](01_Aviation_Emergency_Analysis/Images/overrep.png)
### Top 5 Underrepresented Outliers
![Underrepresented Outliers](01_Aviation_Emergency_Analysis/Images/underrep.png)

## Caveats
* Number of aircraft produced does not correspond to the number of aircraft flying. Old aircraft are retired at the end of their service lifetimes. As such, one may expect many emergencies for a high number of aircraft produced, but if most of those aircraft have already retired, it may lead to an outlier being marked as "underrepresented".
* Age is a significant factor which may lead to in-flight emergencies and is not necessarily captured in the number of aircraft produced.
* Geographic considerations of where the data was captured (ADS-B transponder captures based in Europe) will impact the number of aircraft for a given model captured in the dataset because that proportion is not constant across geographies. 

## Lessons Learned 
* Being mindful of confirmation bias (e.g. against Boeing given the high awareness of accidents surrounding their MAX models in the late 2010's)
* Thinking in terms of normalized data and proportions; their corresponding value for intuitive visualizations.
* Resourcefullness in sourcing data, finding APIs, and learning how to link the unique identifiers, as well as building more robust ones from available information.

### Project Team-Member(s)
* [Ralf Reuvers](https://www.linkedin.com/in/ralf-reuvers-265b34282/)
* [René Falquier](https://www.linkedin.com/in/rmfalquier/)

### Methods Used
* Data Visualization 
* Data Wrangling
* Statistics (Z-Test and Chi-Square Test)

### Technologies
* APIs
* Jupyter
* Matplotlib
* Numpy
* Pandas
* Python
* Seaborn

# Project 2: Churn Analysis
## Motivation
The purpose of the project was to gain experience with classical machine learning methods and business partnership by analyzing a well known industry problem: customer churn.

**NOTE:** Our team's presentation for this project is available on [Gamma](https://gamma.app/docs/Telecom-Churn-Prediction-Unveiling-Customer-Insights-mf2w2ivovg5aidk)

## Goal
The goal was to set up and train a machine learning model to predict which customers were likely to churn, apply explainability methods, and compile recommendations for the simulated company that we ran the analysis for.

## Approach 
**[Churn Analysis Machine Learning Notebook](02_Churn_Analysis/compiled_workflow.ipynb)**

Data was loaded and pre-processed, a pipeline with appropriate pre-processors was built using SKLearn, the Pycaret AutoML library was set up, a model was selected and tuned, and explainability methods were applied. 

## Results
* The Linear Regression Model performed best overall (F1 criteria for balance)
* Recall was the toughest metric with many false negatives for churn
* Tenure was the strongest explainability factor
* Our results were presented using [Gamma](https://gamma.app/docs/Telecom-Churn-Prediction-Unveiling-Customer-Insights-mf2w2ivovg5aidk)
### AutoML Results: Linear Regression!
![LR](02_Churn_Analysis/images/pycaret.png)
### Machine Learning Pipeline
![MLPipe](02_Churn_Analysis/images/pipeline.png)
### Accuracy Report
![Acc](02_Churn_Analysis/images/report.png)
### Confusion Matrix
![CM](02_Churn_Analysis/images/confusion_matrix.png)
### Explainability Factors
![Exp](02_Churn_Analysis/images/explainability.png)

## Caveats
* AutoML was used superficially, can likely be tuned much further.
* Churn has factors not necessarily captured in dataset (e.g. did someone move to an area where the service provider doesn't have coverage?).
* Explainability factors were fuzzy.
## Lessons Learned
* AutoML is not a fix-all and requires a critical mindset in order to assess its outputs.
* Importance of correct pipeline setup.
* K.I.S.S - sometimes a good old linear regression is all you need!

### Project Team-Member(s)
* [Christian Schmid-Schönbein](https://www.linkedin.com/in/christian-schmid-sch%C3%B6nbein-86730668/)
* [Ralf Reuvers](https://www.linkedin.com/in/ralf-reuvers-265b34282/)
* [René Falquier](https://www.linkedin.com/in/rmfalquier/)

### Methods Used
* Data Wrangling
* Explainability
* Machine Learning

### Technologies
* Google Colab / Jupyter
* Pandas
* Python
* Pycaret
* SKLearn

# Project 3: CNNs and Transfer Learning for Brain Tumor Detection
## Motivation
The motivation for the project was to learn how to apply neural networks to image classification, how to create dataset generators for data augmentation, to learn how to apply transfer learning from a high performance VGG model, and to learn how to adjust class weights for model fine-tuning. 

## Goal
The goal was to achieve upwards of 99% recall for glioma (the most aggressive cancer type in our dataset) because we want to save as many lives as possible (false negatives costs lives, false positives don't).

## Approach
**[CNN Transfer Learning for Brain Tumor Classification](03_Brain_Tumor_Detector/Brain_Tumor_Detector_MAIN_V3_ipynb.ipynb)**

The first step was to load the dataset and create generators for the data augmentation process. The high performance VGG CNN model was then loaded and the layers were sequentially unlocked with a low learning rate to retrain the CNN via transfer learning. Fine tuning was then performed by adjusting class weights. 

## Results
### Data Augmentation
93% achieved sollely with horizontal flip, MRI's are standardized images so too much augmentation makes things worse!
![data augmentation](03_Brain_Tumor_Detector/images/augmentation.png)
### Precision Recall Across Classes
![PR curve](03_Brain_Tumor_Detector/images/precision_recall.png)
### Classification Scores Across Classes
![Scores](03_Brain_Tumor_Detector/images/results.png)
### Confusion Matrix Across Classes
![CM](03_Brain_Tumor_Detector/images/confusion_matrix.png)

## Caveats
* The results apply to the images in the dataset only! Without knowing how representative they are, it is hard to predict how the model would perform in the "real world". This is a key consideration in classification for critical applications where a false negative may cost lives. 

## Lessons Learned
* CNNs are really really cool :)
* Data augmentation generally makes things better but only up to a certain point. Important to consider the image context to apply the most fruitful augmentation techniques e.g. MRIs are already fairly standardized so what can be done to augment the dataset in a way that exposes it to things outside the dataset in a realistic way.
* Transfer Learning is powerful.

### Project Team-Member(s)
* [Ralf Reuvers](https://www.linkedin.com/in/ralf-reuvers-265b34282/)
* [René Falquier](https://www.linkedin.com/in/rmfalquier/)
* [Roberto Gonzalez](https://www.linkedin.com/in/-ragd/) 

### Methods Used
* Data Augmentation
* Neural Networks (CNNs) for Image Classification
* Transfer Learning

### Technologies
* Google Colab / Jupyter
* Keras
* Pandas
* Python
* SKLearn
* Tensorflow
* VGG Model

# Closing Remarks on Portfolio
Thank you for taking a look at the coursework I completed with my teammates during our time at Constructor Academy. It was a high paced course but we were taught by incredibly talented and knowledgeable industry-professionals who shared many important lessons on applying these methods in the field. Please do not hesitate to reach out to myself or any of the team members! 