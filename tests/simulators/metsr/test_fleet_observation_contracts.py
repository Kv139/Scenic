"""The established vehicle RPC supports complete mixed-namespace batches."""

import pytest

from scenic.simulators.metsr.client import METSRClient


def capture_client(response):
    client = object.__new__(METSRClient)
    sent = []

    def send(message, **kwargs):
        sent.append(message)
        return response

    client.send_receive_msg = send
    return client, sent


def test_mixed_namespace_batch_preserves_full_kinematic_response():
    records = [
        {
            "vehicleId": 7,
            "isPrivate": private,
            "x": 100.0 + private,
            "y": -20.0,
            "z": 4.0,
            "bearing": 120.0,
            "speed": 8.5 + private,
            "acceleration": -2.5,
            "onRoad": True,
            "onConnector": private,
            "segmentId": "connector" if private else "road",
            "laneIndex": None if private else 0,
            "destinationRoadId": "destination",
            "status": "ok",
        }
        for private in (True, False)
    ]
    response = {"messageType": "vehicle", "status": "ok", "data": records}
    client, sent = capture_client(response)

    actual = client.query_vehicle(
        id=[7, 7], private_veh=[True, False], transform_coords=True
    )

    assert sent == [
        {
            "messageType": "vehicle",
            "data": [
                {"vehicleId": 7, "isPrivate": True, "transformCoordinates": True},
                {"vehicleId": 7, "isPrivate": False, "transformCoordinates": True},
            ],
        }
    ]
    assert actual is response
    assert actual["data"] is records
    assert [record["speed"] for record in actual["data"]] == [9.5, 8.5]
    assert [record["acceleration"] for record in actual["data"]] == [-2.5, -2.5]


@pytest.mark.parametrize("field", ["private_veh", "transform_coords"])
def test_observation_batch_rejects_short_fields_without_truncating(field):
    client, sent = capture_client({"messageType": "vehicle", "data": []})
    with pytest.raises(ValueError, match="same length"):
        client.query_vehicle(id=[7, 8], **{field: [True]})
    assert sent == []


def test_vehicle_rpc_preserves_missing_record_error_for_strict_consumers():
    response = {
        "messageType": "vehicle",
        "status": "partial",
        "data": [
            {
                "vehicleId": 7,
                "isPrivate": True,
                "status": "error",
                "errorCode": "VEHICLE_NOT_FOUND",
            }
        ],
    }
    client, sent = capture_client(response)
    assert client.query_vehicle(7, True, True) is response
    assert len(sent) == 1
