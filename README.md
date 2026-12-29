# Pass-or-fail predictor

Created by Shubham Salunke for Workora, AI & Machine Learning, Task 7.

This web app estimates the chance that a student passes an exam from five study habits. A pass is a final score of 40 or more. It is a practice project built on made-up data.

A teacher could use an app like this to start a conversation about extra help.

## About the model

- **Model:** logistic regression from scikit-learn, trained on 320 made-up students and tested on 80 others.
- **Inputs:** study hours per week, attendance, sleep hours, practice tests taken and previous score.
- **Output:** the chance of passing. The app warns when it is below 60%.

| Measure on the 80 test students | Value |
|---|---|
| Accuracy | 0.900 |
| Accuracy of saying "pass" for everyone | 0.775 |
| Precision for fail | 0.750 |
| Recall for fail | 0.833 |

The model warned 20 students, and 15 of them did fail. It missed 3 of the 18 students who failed.

The usual cut-off is 50%. With it, recall for fail is 0.667 and the model misses 6 failing students. I used 60% because missing a student who needs help is the worse mistake.

The [model report](model-report.pdf) covers the data, the weaknesses and the fairness concerns.

## Run the app on your computer

You need Python 3.10 or newer. Download this repository, open a terminal in its folder and run these commands one at a time.

1. Make a virtual environment.

   ```
   python -m venv .venv
   ```

2. Turn it on. Use the line for your system.

   | System | Command |
   |---|---|
   | Windows PowerShell | `.venv\Scripts\Activate.ps1` |
   | Windows cmd.exe | `.venv\Scripts\activate.bat` |
   | macOS or Linux | `source .venv/bin/activate` |

   If PowerShell says that running scripts is disabled, open cmd.exe and use its line.

3. Install the packages.

   ```
   pip install -r requirements.txt
   ```

4. Train the model. This saves `model.joblib` and `model_info.json`.

   ```
   python train_model.py
   ```

5. Start the app. It opens in your browser.

   ```
   streamlit run app.py
   ```

Press Ctrl+C in the terminal to stop the app.

## Files

| File | What it is |
|---|---|
| `app.py` | The Streamlit app |
| `train_model.py` | Trains, tests and saves the model |
| `requirements.txt` | The Python packages the app needs |
| `ml_student_scores_v1.csv` | The made-up student data |
| `model-report.pdf` | The model report |

## Limits

- Do not use this app to make decisions about real students. The model learned from made-up data.
- The app must never decide who may sit an exam, who is admitted or who is punished.
- The model does not know about health, family, teaching or exam difficulty.
- I chose the 60% cut-off using the same 80 test students, so the results on new students may be worse.

The app and the training script are based on the Workora task kit.
