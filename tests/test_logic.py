from churn import evaluate
import numpy as np

def test_perfect_ranking():
    y=np.array([1]*8+[0]*12)
    assert evaluate(y, y)['average_precision']==1
    assert evaluate(y,y)['capacity'][-1]['flagged_inactive']==8
