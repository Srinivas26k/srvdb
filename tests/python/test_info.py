"""Check the Python binding's database summaries."""

import srvdb


def test_database_summary_reports_dimension_and_current_count(tmp_path):
    dimension = 4
    vectors = [
        [0.123457, 1.0, 0.0, 0.0],
        [0.0, 1.0, 7.654321, 0.0],
        [1.0, 0.0, 0.0, 0.987654],
    ]
    with srvdb.create(str(tmp_path / "db"), dimension, "flat") as db:
        assert "vectors=0" in db.info()
        db.add(["first", "second", "third"], vectors, ["{}"] * 3)
        summary = db.info()
        assert isinstance(summary, str)
        assert "dimension=4" in summary
        assert "vectors=3" in summary

        representation = repr(db)
        assert "SrvDB(" in representation
        for value in ("0.123457", "7.654321", "0.987654"):
            assert value not in representation
