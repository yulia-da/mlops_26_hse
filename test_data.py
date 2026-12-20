from io import BytesIO
from unittest.mock import Mock

import pandas as pd
import pytest
from botocore.exceptions import ClientError
from airbnb_model import prepare_data, read_data, read_s3_csv, split_data


def test_read_s3_csv(listings):
    client = Mock()
    client.get_object.return_value = {"Body": BytesIO(listings.to_csv(index=False).encode())}
    result = read_s3_csv("test-bucket", "listings.csv", client)
    client.get_object.assert_called_once_with(Bucket="test-bucket", Key="listings.csv")
    pd.testing.assert_frame_equal(result, listings)


def test_local_fallback(listings, tmp_path):
    path = tmp_path / "listings.csv"
    listings.to_csv(path, index=False)
    client = Mock()
    client.get_object.side_effect = ClientError({"Error": {"Code": "AccessDenied"}}, "GetObject")
    pd.testing.assert_frame_equal(read_data("bucket", "key", path, client), listings)
    with pytest.raises(ClientError):
        read_data("bucket", "key", s3_client=client)


def test_prepare_data(listings):
    bad = listings.iloc[:3].copy()
    bad["price"] = [0, -50, float("nan")]
    missing_id = listings.iloc[:1].assign(listing_id=float("nan"))
    result = prepare_data(pd.concat([listings, bad, missing_id], ignore_index=True))
    assert len(result) == len(listings)
    assert result["price"].gt(0).all()
    assert result["listing_id"].notna().all()


def test_split_by_listing_id(listings):
    train, test = split_data(listings)
    assert len(train) + len(test) == len(listings)
    assert not set(train.listing_id) & set(test.listing_id)
    assert len(train) and len(test)
    pd.testing.assert_frame_equal(train, split_data(listings)[0])
