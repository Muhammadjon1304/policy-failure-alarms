import numpy as np

from fa.demo import first_alarm, verdict


def test_first_alarm_is_first_query_above_threshold():
    t = np.array([0, 8, 16, 24])
    assert first_alarm(dict(t=t, D=np.array([0.2, 1.0, 1.1, 2.0]))) == 16   # 1.0 itself is not an alarm
    assert first_alarm(dict(t=t, D=np.array([0.2, 0.3, 0.4, 0.5]))) is None


def test_verdict_covers_all_four_outcomes():
    assert verdict(None, True) == "no alarm, correct"
    assert verdict(None, False) == "MISSED FAILURE"
    assert verdict(8, True).startswith("FALSE ALARM")
    assert verdict(8, False) == "failure detected at step 8"
