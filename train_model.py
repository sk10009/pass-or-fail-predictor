"""Train the pass-or-fail model from Task 3 and save it for the app.

Created by: Shubham Salunke
Run it from this folder:   python train_model.py
It writes model.joblib (the trained model) and model_info.json (the facts the app shows about it).
The student data is made up. Based on the Workora task kit, AI & Machine Learning, Task 7.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
DATA = HERE / 'ml_student_scores_v1.csv'
FEATURES = ['study_hours_per_week', 'attendance_pct', 'sleep_hours', 'practice_tests_taken', 'previous_score']
LABELS = {'study_hours_per_week': 'Study hours per week', 'attendance_pct': 'Attendance (%)',
          'sleep_hours': 'Sleep hours per night', 'practice_tests_taken': 'Practice tests taken',
          'previous_score': 'Previous score (0 to 100)'}
STEPS = {'study_hours_per_week': 0.5, 'attendance_pct': 1, 'sleep_hours': 0.5, 'practice_tests_taken': 1,
         'previous_score': 1}
PASS_MARK = 40
WARN_BELOW = 0.6    # warn when the chance of passing is below this, as chosen in Task 3


def measure(y_true, p_pass, cutoff):
    """Compare the warnings at one cut-off with the real results. 1 = pass, 0 = fail."""
    pred = (p_pass >= cutoff).astype(int)
    return {'cutoff': cutoff,
            'accuracy': round(float(accuracy_score(y_true, pred)), 3),
            'precision_fail': round(float(precision_score(y_true, pred, pos_label=0)), 3),
            'recall_fail': round(float(recall_score(y_true, pred, pos_label=0)), 3),
            'warned': int((pred == 0).sum()),
            'failed_and_warned': int(((pred == 0) & (y_true == 0)).sum())}


def train():
    """Train on 80% of the students, test on the other 20%, and describe the result."""
    df = pd.read_csv(DATA)
    y = (df['final_score'] >= PASS_MARK).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], y, test_size=0.2, random_state=42, stratify=y)
    model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                          LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train)
    p_pass = model.predict_proba(X_test)[:, 1]
    info = {
        'purpose': f'Estimate the chance that a student passes (final score {PASS_MARK} or more)',
        'data': f'{len(df)} made-up students, {len(X_train)} for training and {len(X_test)} for testing',
        'n_students': len(df),
        'n_test': len(X_test),
        'n_test_failed': int((y_test == 0).sum()),
        'ranges': {c: [float(df[c].min()), float(df[c].max())] for c in FEATURES},
        'medians': {c: float(df[c].median()) for c in FEATURES},
        'always_pass_accuracy': round(float((y_test == 1).mean()), 3),
        'metrics': measure(y_test, p_pass, WARN_BELOW),
        'metrics_at_half': measure(y_test, p_pass, 0.5),
        'scikit_learn': sklearn.__version__,
    }
    return model, info


def load_or_train():
    """Load the saved model if it exists. Otherwise train it now."""
    if (HERE / 'model.joblib').exists() and (HERE / 'model_info.json').exists():
        model = joblib.load(HERE / 'model.joblib')    # load only model files you made yourself
        info = json.loads((HERE / 'model_info.json').read_text(encoding='utf-8'))
        return model, info
    return train()


def chance_of_passing(model, values: dict) -> float:
    row = pd.DataFrame([values], columns=FEATURES)
    return float(model.predict_proba(row)[0][list(model.classes_).index(1)])


if __name__ == '__main__':
    model, info = train()
    joblib.dump(model, HERE / 'model.joblib')
    (HERE / 'model_info.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print('Saved model.joblib and model_info.json')
    print('Test results with the 0.5 cut-off:', info['metrics_at_half'])
    print(f'Test results with the {WARN_BELOW} cut-off used in the app:', info['metrics'])
    print('scikit-learn version:', info['scikit_learn'])
