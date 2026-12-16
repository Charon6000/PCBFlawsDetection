# PCBFlawsDetection

## Set up environment
Get into the backend folder and install neccessery depedencies
```bash
cd backend
python -m venv venv

#For Windows
./venv/Scripts/activate
#For Linux
source venv/bin/activate

pip install -r requirements.txt
```
## Dataset
For this project I am using [PCB Defect dataset](https://www.kaggle.com/datasets/norbertelter/pcb-defect-dataset/data) from kaggle.
We are setting those data in "data" folder inside of "backend".
The starting folder architecture looks like this:
```
    > data
        |--------> test
        |            |-----> images
        |            |-----> labels
        |--------> train
        |            |-----> images
        |            |-----> labels
        |--------> val
                     |-----> images
                     |-----> labels
```

The test, train and val folders contains folder of images and labels with kind of flaw and coordinates of the failure (bounding box).
For this project we will need only 1 folder with images and 1 folder with labels.
We can just start the program ```sorting.py``` which switch starting architecture into the one we actually need.

```bash
python image_preparation/sorting.py
 ```