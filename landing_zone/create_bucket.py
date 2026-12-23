from botocore.exceptions import ClientError
from minio_client import get_minio_client

# Define the three object storage zones
BUCKETS = [
    "landingzone",
    "formattedzone",
    "trustedzone"
]

# Define the two areas of the Landing Zone
LANDING_FOLDERS = [
    "temporal_landing/",
    "persistent_landing/"
]


def ensure_bucket(s3, bucket):
    """Create a bucket only if it does not already exist."""

    try:
        # Check whether the bucket exists
        s3.head_bucket(Bucket=bucket)

        print(f"Bucket {bucket} already exists")

    except ClientError as error:

        # Create the bucket only if it is missing
        if error.response["Error"]["Code"] in (
            "404", "NoSuchBucket", "NotFound"
        ):
            s3.create_bucket(Bucket=bucket)

            print(f"Bucket {bucket} created")

        else:
            raise


def ensure_folder(s3, bucket, folder):
    """Create a folder marker only if it does not exist."""

    try:
        s3.head_object(Bucket=bucket, Key=folder)

        print(f"Folder {folder} already exists")

    except ClientError as error:

        if error.response["Error"]["Code"] in (
            "404", "NoSuchKey", "NotFound"
        ):
            # MinIO represents folders using object key prefixes
            s3.put_object(
                Bucket=bucket,
                Key=folder,
                Body=b""
            )

            print(f"Folder {folder} created")

        else:
            raise


def main():

    # Connect to MinIO using the common connection function
    s3 = get_minio_client()

    # Create all object storage zones
    for bucket in BUCKETS:
        ensure_bucket(s3, bucket)

    # Create the Landing Zone folder structure
    for folder in LANDING_FOLDERS:
        ensure_folder(s3, "landingzone", folder)

    print("\nMinIO infrastructure setup completed!")


if __name__ == "__main__":
    main()