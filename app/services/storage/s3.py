import asyncio
from typing import Literal

from app.core.config import settings
from app.services.storage.base import StorageService


class S3StorageService(StorageService):
    """S3-compatible object storage provider (AWS S3, Cloudflare R2, MinIO)."""

    def __init__(self):
        import boto3
        from botocore.config import Config

        session = boto3.session.Session()
        client_kwargs = {
            "service_name": "s3",
            "region_name": settings.S3_REGION_NAME,
            "config": Config(signature_version="s3v4"),
        }
        if settings.S3_ENDPOINT_URL:
            client_kwargs["endpoint_url"] = settings.S3_ENDPOINT_URL
        if settings.S3_ACCESS_KEY_ID and settings.S3_SECRET_ACCESS_KEY:
            client_kwargs["aws_access_key_id"] = settings.S3_ACCESS_KEY_ID
            client_kwargs["aws_secret_access_key"] = settings.S3_SECRET_ACCESS_KEY

        self.s3_client = session.client(**client_kwargs)
        self.bucket_private = settings.STORAGE_BUCKET_PRIVATE
        self.bucket_public = settings.STORAGE_BUCKET_PUBLIC

    def _get_bucket_for_key(self, key: str) -> str:
        return self.bucket_private if key.startswith("private/") else self.bucket_public

    async def save_file(
        self, content: bytes, area: Literal["private", "public"], ext: str = "jpg"
    ) -> str:
        key = self.generate_key(area, ext)
        bucket = self.bucket_private if area == "private" else self.bucket_public

        def _upload():
            self.s3_client.put_object(
                Bucket=bucket,
                Key=key,
                Body=content,
                ContentType=f"image/{ext.lstrip('.').lower()}",
            )

        await asyncio.to_thread(_upload)
        return key

    async def get_file(self, key: str) -> bytes:
        bucket = self._get_bucket_for_key(key)

        def _download():
            response = self.s3_client.get_object(Bucket=bucket, Key=key)
            return response["Body"].read()

        return await asyncio.to_thread(_download)

    def get_url(self, key: str) -> str:
        """Generates a secure presigned GET URL valid for 15 minutes (900 seconds)."""
        bucket = self._get_bucket_for_key(key)
        return self.s3_client.generate_presigned_url(
            "get_object",
            Params={"Bucket": bucket, "Key": key},
            ExpiresIn=900,
        )

    async def delete_file(self, key: str) -> bool:
        bucket = self._get_bucket_for_key(key)

        def _delete():
            self.s3_client.delete_object(Bucket=bucket, Key=key)
            return True

        return await asyncio.to_thread(_delete)
