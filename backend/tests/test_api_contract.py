def test_upload_limits_are_positive():
    import os
    limit_mb = float(os.getenv("MAX_UPLOAD_MB", "8"))
    assert limit_mb > 0


def test_allowed_image_types_are_explicit():
    from backend.app.main import ALLOWED_TYPES
    assert ALLOWED_TYPES == {"image/jpeg", "image/png"}
