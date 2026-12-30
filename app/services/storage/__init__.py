from app.core.config import settings
from app.services.storage.base import StorageService
from app.services.storage.local import LocalStorageService
from app.services.storage.mongo import MongoStorageService

_storage_instance = None


def get_storage_service() -> StorageService:
    global _storage_instance
    if _storage_instance is None:
        provider = settings.STORAGE_PROVIDER.lower()
        if provider == "s3":
            from app.services.storage.s3 import S3StorageService

            _storage_instance = S3StorageService()
        elif provider == "local":
            _storage_instance = LocalStorageService(settings.STORAGE_LOCAL_DIR)
        else:
            _storage_instance = MongoStorageService(settings.STORAGE_LOCAL_DIR)
    return _storage_instance
