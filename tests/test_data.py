from app.data import FEATURES, TARGET, generate_demo_data, validate_training_frame


def test_demo_data_has_expected_schema_and_classes() -> None:
    frame = generate_demo_data(500)
    assert set(FEATURES + [TARGET]).issubset(frame.columns)
    assert frame[TARGET].nunique() == 2
    assert len(validate_training_frame(frame)) == 500

