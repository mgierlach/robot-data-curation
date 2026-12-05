from robot_data_curation.progress import parse, voc


def test_parse_renumbered_and_braced():
    txt = "Frame 46: Task Completion Percentages:{14}%\nFrame 47:\nTask Completion Percentage: 79%\nFrame 48: 50%"
    assert parse(txt, 31, 3) == [14.0, 79.0, 50.0]


def test_parse_exact_labels():
    assert parse("Frame 1: Task Completion Percentages:10%\nFrame 2: Task Completion Percentages:20%", 1, 2) == [10.0, 20.0]


def test_voc_orders_by_time():
    assert voc([90, 10, 50], order=[30, 1, 15]) == 1.0
    assert voc([10, 90, 50], order=[30, 1, 15]) == -1.0
