import polars as pl

from experiments.question_routing.full import shared_questions


# Both directions keep only the questions both answered, row for row in one order.
def test_shared_questions_align_both_directions() -> None:
    up = pl.DataFrame({"task": ["a", "a", "b"], "question_id": ["1", "2", "3"], "score": [1, 2, 3]})
    down = pl.DataFrame({"task": ["b", "a"], "question_id": ["3", "1"], "score": [30, 10]})
    aligned = shared_questions({"up": up, "down": down})
    keys = ["task", "question_id"]
    assert aligned["up"].select(keys).equals(aligned["down"].select(keys))
    assert sorted(aligned["up"]["score"].to_list()) == [1, 3]
    assert [s // 10 for s in aligned["down"]["score"]] == aligned["up"]["score"].to_list()
