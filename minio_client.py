"""Common MinIO connection used across the data pipeline."""

import os
from pathlib import Path

import boto3
from dotenv import load_dotenv


# Locate the project root and load its environment variables.
PROJECT_DIR = Path(__file__).resolve().parent

load_dotenv(PROJECT_DIR / ".env")


def get_minio_client():
    """Create a MinIO client using the project configuration."""

    # Read the connection settings from environment variables.
    endpoint = os.getenv("MINIO_ENDPOINT")
    access_key = os.getenv("MINIO_ACCESS_KEY")
    secret_key = os.getenv("MINIO_SECRET_KEY")

    # Stop execution if the connection settings are missing.
    if not endpoint or not access_key or not secret_key:
        raise ValueError(
            "Missing MinIO configuration in the .env file."
        )

    # Return the configured S3-compatible MinIO client.
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="us-east-1"
    )