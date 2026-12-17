from unittest.mock import Mock

import torch

import scripts.inference_with_distance as inference


def test_invalid_detection_is_skipped_and_later_detections_continue(
    monkeypatch, tmp_path, capsys
):
    model_path = tmp_path / "best.pt"
    model_path.touch()
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    image_path = image_dir / "frame.jpg"
    image_path.touch()
    output_dir = tmp_path / "output"

    class FakeBoxes:
        xyxy = torch.tensor(
            [
                [10.0, 10.0, 30.0, 50.0],  # valid cone
                [40.0, 20.0, 60.0, 20.0],  # invalid zero-height cone
                [70.0, 10.0, 90.0, 90.0],  # valid person
            ]
        )
        cls = torch.tensor([0.0, 0.0, 2.0])
        conf = torch.tensor([0.90, 0.80, 0.95])

    class FakeModel:
        names = {0: "cone", 1: "stop_sign", 2: "person"}

        def __init__(self, _model_path):
            pass

        def predict(self, **_kwargs):
            return [type("FakeResult", (), {"boxes": FakeBoxes()})()]

    class FakeImage:
        shape = (100, 100, 3)

    monkeypatch.setattr(inference, "MODEL_PATH", model_path)
    monkeypatch.setattr(inference, "IMAGE_DIR", image_dir)
    monkeypatch.setattr(inference, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(inference, "YOLO", FakeModel)
    monkeypatch.setattr(
        inference, "select_demo_images", lambda max_per_class: [image_path]
    )
    monkeypatch.setattr(inference.cv2, "imread", lambda _path: FakeImage())
    monkeypatch.setattr(inference.cv2, "rectangle", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(inference.cv2, "putText", lambda *_args, **_kwargs: None)
    imwrite = Mock(return_value=True)
    monkeypatch.setattr(inference.cv2, "imwrite", imwrite)

    inference.main()

    output = capsys.readouterr().out
    assert "frame.jpg: cone" in output
    assert "Warning: skipping invalid detection in frame.jpg (cone" in output
    assert "bbox=(40.0, 20.0, 60.0, 20.0)" in output
    assert "frame.jpg: person" in output
    assert output.index("frame.jpg: cone") < output.index("Warning:")
    assert output.index("Warning:") < output.index("frame.jpg: person")
    imwrite.assert_called_once()
    assert imwrite.call_args.args[0] == str(output_dir / "frame.jpg")
