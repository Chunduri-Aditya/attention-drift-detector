"""One quick case, so that docs/showcase/blind_spots.py keeps working."""
from docs.showcase.blind_spots import Case, judge, run_case


def test_a_head_turned_far_to_the_side_is_judged(tmp_path):
    case = Case("turned 30 degrees", [(6, 0, 30)], "drifting")

    result = run_case(case, tmp_path)

    assert result.at_the_screen == "focused"
    assert result.then == "drifting"
    assert result.reminders == 1
    assert judge(case, result) == "yes"


def test_the_judge_knows_a_miss():
    from docs.showcase.blind_spots import Result

    phone = Case("phone", [(8, -38, 0)], "drifting")
    assert judge(phone, Result("focused", "absent", 0)) == "MISS"
    assert judge(phone, Result("focused", "drifting", 0)) == "MISS"
    glance = Case("glance", [(2, 0, 38)], "drifting")
    assert judge(glance, Result("focused", "focused", 0)) == "yes"
    assert judge(glance, Result("focused", "drifting", 1)) == "MISS"
    assert judge(Case("in between", [(8, -15, 0)], None), Result("focused", "drifting", 1)) == "-"
