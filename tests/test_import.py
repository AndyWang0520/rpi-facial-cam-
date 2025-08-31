def test_import():
    import importlib
    assert importlib.import_module('src.facial_cam') is not None
