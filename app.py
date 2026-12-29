"""Pass-or-fail predictor: a small Streamlit app around the Task 3 model.

Created by: Shubham Salunke
Run it from this folder:   streamlit run app.py
The student data is made up. Based on the Workora task kit, AI & Machine Learning, Task 7.
"""
import streamlit as st

import train_model as tm

st.set_page_config(page_title='Pass-or-fail predictor', layout='centered')


@st.cache_resource          # load (or train) the model once, not on every change
def get_model():
    return tm.load_or_train()


model, info = get_model()
m = info['metrics']
missed = info['n_test_failed'] - m['failed_and_warned']

st.title('Pass-or-fail predictor')
st.caption('Created by Shubham Salunke')
st.info(
    f"**What this app is for.** It is a practice project. It estimates a student's chance of passing from five "
    f"study habits, using a model trained on made-up students.\n\n"
    f"**Its limits.** The model was right for {m['accuracy']:.0%} of the {info['n_test']} test students. "
    f"It missed {missed} of the {info['n_test_failed']} students who failed. It does not know about health, "
    f"family or the exam itself. Do not use it to make decisions about real students."
)

st.subheader('Enter the study habits')
left, right = st.columns(2)
values = {}
for i, col in enumerate(tm.FEATURES):
    low, high = info['ranges'][col]
    start = info['medians'][col]
    box = left if i % 2 == 0 else right
    if tm.STEPS[col] == 1:          # whole numbers
        values[col] = box.number_input(tm.LABELS[col], min_value=int(low), max_value=int(high),
                                       value=int(round(start)), step=1)
    else:
        values[col] = box.number_input(tm.LABELS[col], min_value=float(low), max_value=float(high),
                                       value=float(start), step=tm.STEPS[col])
st.caption('Each box accepts only values within the range of the training data.')

p_pass = tm.chance_of_passing(model, values)
st.subheader('Prediction')
shown = 'Over 99%' if p_pass > 0.99 else 'Under 1%' if p_pass < 0.01 else f'{p_pass:.0%}'
st.metric('Chance of passing', shown)
if p_pass >= m['cutoff']:
    st.success('Likely to pass.')
else:
    st.warning('At risk of failing. A student like this could be offered extra help.')
st.caption(f"The app gives a warning when the chance of passing is below {m['cutoff']:.0%}.")

with st.expander('About the model'):
    st.write(f"Logistic regression, trained and tested on {info['data']}.")
    st.table({'Measure (test students)': ['Accuracy', 'Accuracy of always saying pass',
                                          'Precision for fail', 'Recall for fail'],
              'Value': [f"{m['accuracy']:.3f}", f"{info['always_pass_accuracy']:.3f}",
                        f"{m['precision_fail']:.3f}", f"{m['recall_fail']:.3f}"]})
    st.caption('Precision for fail is the share of warnings that were correct. '
               'Recall for fail is the share of failing students who got a warning.')
