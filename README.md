# Tosh - Data Preprocessing

This repository contains a machine learning data preprocessing project completed in Python. The project demonstrates how to prepare a dataset for machine learning by handling missing values, encoding categorical variables, removing outliers, scaling features, and creating train/test splits.

A video demonstration is also available showing the code running locally in Visual Studio Code.

## Video Demonstration

Watch the local VS Code coding demonstration on YouTube:

[https://www.youtube.com/watch?v=ua5fC3K0cfU](https://www.youtube.com/watch?v=ua5fC3K0cfU)

The uploaded source video file is:

```text
Tosh - Data Preprocessing.mp4
```

This video shows the machine learning preprocessing code being run locally using VS Code.

## Project Files

```text
.
├── Data.csv
├── Tosh - Data Preprocessing.ipynb
├── Tosh_Data_Preprocessing.ipynb
├── Tosh - Data Preprocessing.mp4
└── README.md
```

### File Descriptions

| File | Description |
| --- | --- |
| `Data.csv` | Dataset used by both the local VS Code notebook and the Google Colab notebook. This file must be available before running the notebook. |
| `Tosh - Data Preprocessing.ipynb` | Jupyter Notebook version intended to be compiled and run locally in Visual Studio Code. |
| `Tosh_Data_Preprocessing.ipynb` | Google Colab version of the notebook. This version reads the uploaded dataset from `/content/Data.csv`. |
| `Tosh - Data Preprocessing.mp4` | Local VS Code screen-recording demonstration. This video was uploaded to YouTube. |
| `README.md` | Project documentation. |

## Project Objective

The goal of this project is to demonstrate the basic data preprocessing steps commonly used before building a machine learning model.

The notebook covers:

- Loading a CSV dataset with pandas
- Separating independent features and the target column
- Handling missing numerical values using median imputation
- Handling missing categorical values
- Encoding categorical data
- Creating dummy variables
- Detecting and removing outliers using the IQR method
- Feature scaling with `StandardScaler`
- Splitting the processed feature data into training and testing sets

## Dataset

The dataset file is included in this project as:

```text
Data.csv
```

Both notebooks use the same dataset. The local VS Code notebook expects `Data.csv` to be in the same folder as the notebook. The Google Colab notebook expects `Data.csv` to be uploaded into the Colab runtime, usually at this path:

```text
/content/Data.csv
```

The dataset contains 500 rows and the following columns:

| Column | Description |
| --- | --- |
| `Country` | Categorical location field, such as `Newyork`, `California`, or `Texas`. |
| `Age` | Numerical age value. |
| `Salary` | Numerical salary value. |
| `Purchased` | Target/output column with values such as `Yes` or `No`. |

The uploaded `Data.csv` file contains some missing values that are handled during preprocessing:

| Column | Missing Values |
| --- | ---: |
| `Country` | 4 |
| `Age` | 4 |
| `Salary` | 8 |
| `Purchased` | 0 |

The notebook output shows the original dataset contains 500 rows. After removing an outlier from the `Age` column, the processed feature dataset contains 499 rows.

## Preprocessing Workflow

### 1. Import Libraries

The project uses the following Python libraries:

```python
import pandas as pd
import numpy as np
```

Additional preprocessing utilities are imported from scikit-learn:

```python
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
```

### 2. Load the Dataset

Local VS Code notebook:

```python
df = pd.read_csv('Data.csv')
```

Google Colab notebook:

```python
df = pd.read_csv('/content/Data.csv')
```

### 3. Separate Features and Target

```python
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values
```

`X` contains the feature columns, and `y` contains the target column.

### 4. Handle Missing Numerical Values

Missing numerical values in the `Age` and `Salary` columns are replaced using the median value:

```python
imputer = SimpleImputer(missing_values=np.nan, strategy="median")
X[:, 1:3] = imputer.fit_transform(X[:, 1:3])
```

### 5. Handle Missing Categorical Values

Missing values in the `Country` column are filled with `California`:

```python
df['Country'] = df['Country'].fillna('California')
```

### 6. Encode Categorical Data

The `Country` column is converted into category codes:

```python
df['Country'] = df['Country'].astype('category')
df['Country'] = df['Country'].cat.codes
```

Dummy variables are then created:

```python
df = pd.get_dummies(df, columns=['Country'], drop_first=True)
```

### 7. Remove Outliers

The project uses the Interquartile Range, also known as the IQR method, to remove outliers from the `Age` column:

```python
def remove_outlier(df_in, col_name):
    q1 = df_in[col_name].quantile(0.25)
    q3 = df_in[col_name].quantile(0.75)
    iqr = q3 - q1
    fence_low = q1 - 1.5 * iqr
    fence_high = q3 + 1.5 * iqr
    df_out = df_in.loc[(df_in[col_name] > fence_low) & (df_in[col_name] < fence_high)]
    return df_out
```

The function is applied to the `Age` column:

```python
df = remove_outlier(df, 'Age')
```

### 8. Scale the Features

The feature values are standardized using `StandardScaler`:

```python
sc_X = StandardScaler()
X = sc_X.fit_transform(X)
```

### 9. Train/Test Split

The processed features are split into training and testing sets using an 80/20 split:

```python
X_train, X_test = train_test_split(X, test_size=0.2)
```

The notebook output shows:

```text
X_train shape: 399 rows x 4 columns
X_test shape: 100 rows x 4 columns
```

## Running the Project Locally in VS Code

1. Install Python.
2. Open the project folder in Visual Studio Code.
3. Install the VS Code Python and Jupyter extensions.
4. Create and activate a virtual environment.
5. Install the required packages.
6. Place `Data.csv` in the same folder as the notebook.
7. Open and run:

```text
Tosh - Data Preprocessing.ipynb
```

### Example Setup Commands

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```bash
.venv\Scripts\activate
```

Activate the virtual environment on macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install pandas numpy scikit-learn jupyter
```

## Running the Project in Google Colab

The Colab notebook file is:

```text
Tosh_Data_Preprocessing.ipynb
```

The Colab version of the notebook reads the dataset from:

```python
df = pd.read_csv('/content/Data.csv')
```

Because of this, `Data.csv` must be uploaded to the Colab runtime before running the data-loading cell.

### How to Upload `Data.csv` in Google Colab

Follow these steps to upload the dataset manually in Colab:

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload or open the notebook file:

   ```text
   Tosh_Data_Preprocessing.ipynb
   ```

3. In the left sidebar of Colab, click the **Files** icon. It looks like a folder.
4. Click the **Upload to session storage** button. This is usually shown as an upload icon.
5. Select the file:

   ```text
   Data.csv
   ```

6. Wait until the upload finishes. The file should appear in the Colab file list.
7. Confirm that the file is available by running this code cell:

   ```python
   import os

   os.path.exists('/content/Data.csv')
   ```

   If the output is `True`, the file was uploaded correctly.

8. Load the dataset using pandas:

   ```python
   import pandas as pd

   df = pd.read_csv('/content/Data.csv')
   df.head()
   ```

9. After confirming that the dataset loads correctly, run the remaining notebook cells from top to bottom.

### Alternative Upload Method Using Code

You can also upload `Data.csv` by running this code cell in Colab:

```python
from google.colab import files

uploaded = files.upload()
```

After running the cell, Colab will show a file picker. Select:

```text
Data.csv
```

Then load the file:

```python
import pandas as pd

df = pd.read_csv('/content/Data.csv')
df.head()
```

If the file is uploaded with the exact name `Data.csv`, the path `/content/Data.csv` will work.

### Important Colab Note

Files uploaded using the Colab file sidebar or `files.upload()` are stored only in the current Colab runtime session. If the runtime disconnects, restarts, or is reset, you may need to upload `Data.csv` again before running the notebook.

To check the files currently available in the Colab runtime, run:

```python
!ls -l /content
```

You should see `Data.csv` listed in the output.

## Requirements

The project requires:

```text
Python 3.x
pandas
numpy
scikit-learn
jupyter
```

Optional for local development:

```text
Visual Studio Code
VS Code Python extension
VS Code Jupyter extension
```

## Key Learning Outcomes

By completing this project, you will understand how to:

- Prepare raw data for machine learning
- Identify and fill missing values
- Convert categorical data into numerical form
- Create dummy variables for model-ready data
- Remove outliers using the IQR method
- Standardize feature values
- Split data into training and testing sets
- Run the same preprocessing workflow locally in VS Code and in Google Colab
- Upload and use `Data.csv` inside a Google Colab runtime

## Notes

- `Data.csv` is included as the dataset for this project.
- The local notebook is designed for VS Code execution.
- The Colab notebook is designed for execution in Google Colab.
- The YouTube video demonstrates the local VS Code workflow.
- `Data.csv` must be available before running either notebook.
- In VS Code, keep `Data.csv` in the same folder as `Tosh - Data Preprocessing.ipynb`.
- In Colab, upload `Data.csv` so it is available at `/content/Data.csv`.
- The demonstrated notebook focuses on preprocessing and does not train a final machine learning model.

