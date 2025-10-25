import boto3
import pytest


@pytest.fixture(scope="session")
def s3_client():
    return boto3.client(
        "s3",
        region_name="us-east-2",
        endpoint_url="http://localhost:30566",
    )


@pytest.fixture(scope="session")
def s3_bucket(s3_client):
    bucket_name = "test-bucket"
    s3_r = boto3.resource("s3", endpoint_url="http://localhost:30566")
    try:
        bucket = s3_r.Bucket(bucket_name)
        bucket.objects.all().delete()
        bucket.delete()
    except Exception:
        pass
    s3_client.create_bucket(
        Bucket=bucket_name,
        CreateBucketConfiguration={"LocationConstraint": "us-east-2"},
    )
    return bucket_name
