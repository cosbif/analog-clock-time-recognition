from app.auth import get_password_hash, verify_password


def test_password_hash_verification() -> None:
    hashed_password = get_password_hash("secret123")

    assert verify_password("secret123", hashed_password)
    assert not verify_password("wrong123", hashed_password)
