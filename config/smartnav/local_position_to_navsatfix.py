#!/usr/bin/env python3
"""Convert PX4 local NED positions in a ROS 2 bag to WGS84 NavSatFix messages.

The output bag contains only the converted topic. The required origin is the
geodetic location of the PX4 local frame origin.

Example:
    local_position_to_navsatfix.py input_bag output_bag \
        --origin-lat 47.397742 --origin-lon 8.545594 --origin-alt 488.0
"""

import argparse
import math
import os
import sys


WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
INPUT_TOPIC = "/fmu/out/vehicle_local_position"
INPUT_TYPE = "px4_msgs/msg/VehicleLocalPosition"
OUTPUT_TOPIC = "/gps/fix"
OUTPUT_TYPE = "sensor_msgs/msg/NavSatFix"


def lla_to_ecef(latitude_deg, longitude_deg, altitude_m):
    """Convert WGS84 geodetic coordinates to an Earth-centered position."""
    latitude = math.radians(latitude_deg)
    longitude = math.radians(longitude_deg)
    sin_latitude = math.sin(latitude)
    radius = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_latitude**2)

    cos_latitude = math.cos(latitude)
    return (
        (radius + altitude_m) * cos_latitude * math.cos(longitude),
        (radius + altitude_m) * cos_latitude * math.sin(longitude),
        (radius * (1.0 - WGS84_E2) + altitude_m) * sin_latitude,
    )


def ecef_to_lla(x, y, z):
    """Convert an Earth-centered position to WGS84 geodetic coordinates."""
    longitude = math.atan2(y, x)
    p = math.hypot(x, y)
    latitude = math.atan2(z, p * (1.0 - WGS84_E2))

    for _ in range(10):
        sin_latitude = math.sin(latitude)
        radius = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_latitude**2)
        next_latitude = math.atan2(
            z + WGS84_E2 * radius * sin_latitude, p
        )
        if abs(next_latitude - latitude) < 1e-13:
            latitude = next_latitude
            break
        latitude = next_latitude

    sin_latitude = math.sin(latitude)
    cos_latitude = math.cos(latitude)
    radius = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_latitude**2)
    if abs(cos_latitude) > 1e-10:
        altitude = p / cos_latitude - radius
    else:
        altitude = z / sin_latitude - radius * (1.0 - WGS84_E2)

    return math.degrees(latitude), math.degrees(longitude), altitude


def ned_to_lla(north_m, east_m, down_m, origin):
    """Place an NED displacement around a WGS84 origin."""
    origin_latitude, origin_longitude, origin_altitude = origin
    origin_ecef = lla_to_ecef(
        origin_latitude, origin_longitude, origin_altitude
    )
    latitude = math.radians(origin_latitude)
    longitude = math.radians(origin_longitude)
    sin_latitude = math.sin(latitude)
    cos_latitude = math.cos(latitude)
    sin_longitude = math.sin(longitude)
    cos_longitude = math.cos(longitude)
    up_m = -down_m

    dx = (
        -sin_longitude * east_m
        - sin_latitude * cos_longitude * north_m
        + cos_latitude * cos_longitude * up_m
    )
    dy = (
        cos_longitude * east_m
        - sin_latitude * sin_longitude * north_m
        + cos_latitude * sin_longitude * up_m
    )
    dz = cos_latitude * north_m + sin_latitude * up_m

    return ecef_to_lla(
        origin_ecef[0] + dx,
        origin_ecef[1] + dy,
        origin_ecef[2] + dz,
    )


def parse_origin(latitude, longitude, altitude):
    """Validate and package command-line origin arguments."""
    if not -90.0 <= latitude <= 90.0:
        raise ValueError("origin latitude must be within [-90, 90]")
    if not -180.0 <= longitude <= 180.0:
        raise ValueError("origin longitude must be within [-180, 180]")
    if not all(math.isfinite(value) for value in (latitude, longitude, altitude)):
        raise ValueError("origin coordinates must be finite")
    return latitude, longitude, altitude


def configure_reader(rosbag2_py, input_bag, input_topic):
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=input_bag, storage_id="sqlite3"),
        rosbag2_py.ConverterOptions("", ""),
    )
    topics = reader.get_all_topics_and_types()
    matches = [topic for topic in topics if topic.name == input_topic]
    if not matches:
        available = ", ".join(topic.name for topic in topics) or "(none)"
        raise RuntimeError(
            "input topic '{}' not found; available topics: {}".format(
                input_topic, available
            )
        )
    if matches[0].type != INPUT_TYPE:
        raise RuntimeError(
            "input topic '{}' has type '{}', expected '{}'".format(
                input_topic, matches[0].type, INPUT_TYPE
            )
        )
    reader.set_filter(rosbag2_py.StorageFilter(topics=[input_topic]))
    return reader


def configure_writer(rosbag2_py, output_bag, output_topic):
    if os.path.exists(output_bag):
        raise RuntimeError(
            "output bag '{}' already exists; choose a new path".format(output_bag)
        )
    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(uri=output_bag, storage_id="sqlite3"),
        rosbag2_py.ConverterOptions("", ""),
    )
    writer.create_topic(
        rosbag2_py.TopicMetadata(
            name=output_topic,
            type=OUTPUT_TYPE,
            serialization_format="cdr",
        )
    )
    return writer


def create_navsatfix(source, origin, timestamp_ns, frame_id, NavSatFix):
    output = NavSatFix()
    output.header.stamp.sec = timestamp_ns // 1_000_000_000
    output.header.stamp.nanosec = timestamp_ns % 1_000_000_000
    output.header.frame_id = frame_id
    output.latitude, output.longitude, output.altitude = ned_to_lla(
        float(source.x), float(source.y), float(source.z), origin
    )

    coordinates_valid = all(
        math.isfinite(value)
        for value in (output.latitude, output.longitude, output.altitude)
    )
    xy_valid = not hasattr(source, "xy_valid") or bool(source.xy_valid)
    z_valid = not hasattr(source, "z_valid") or bool(source.z_valid)
    if coordinates_valid and xy_valid and z_valid:
        output.status.status = output.status.STATUS_FIX
        output.status.service = output.status.SERVICE_GPS
    else:
        output.status.status = output.status.STATUS_NO_FIX
        output.status.service = 0

    horizontal_error = float(getattr(source, "eph", float("nan")))
    vertical_error = float(getattr(source, "epv", float("nan")))
    if (
        output.status.status == output.status.STATUS_FIX
        and math.isfinite(horizontal_error)
        and math.isfinite(vertical_error)
        and horizontal_error >= 0.0
        and vertical_error >= 0.0
    ):
        output.position_covariance = [
            horizontal_error**2,
            0.0,
            0.0,
            0.0,
            horizontal_error**2,
            0.0,
            0.0,
            0.0,
            vertical_error**2,
        ]
        output.position_covariance_type = (
            output.COVARIANCE_TYPE_DIAGONAL_KNOWN
        )
    else:
        output.position_covariance_type = output.COVARIANCE_TYPE_UNKNOWN

    return output


def convert(args):
    try:
        import rosbag2_py
        from px4_msgs.msg import VehicleLocalPosition
        from rclpy.serialization import deserialize_message, serialize_message
        from sensor_msgs.msg import NavSatFix
    except ImportError as error:
        raise RuntimeError(
            "missing ROS 2 Python dependency: {}; source your ROS 2 and PX4 "
            "workspaces before running this script".format(error)
        ) from error

    origin = parse_origin(
        args.origin_lat, args.origin_lon, args.origin_alt
    )
    reader = configure_reader(rosbag2_py, args.input_bag, args.input_topic)
    writer = configure_writer(rosbag2_py, args.output_bag, args.output_topic)

    converted = 0
    try:
        while reader.has_next():
            _, data, timestamp_ns = reader.read_next()
            local_position = deserialize_message(data, VehicleLocalPosition)
            navsatfix = create_navsatfix(
                local_position, origin, timestamp_ns, args.frame_id, NavSatFix
            )
            writer.write(
                args.output_topic,
                serialize_message(navsatfix),
                timestamp_ns,
            )
            converted += 1
    finally:
        del writer
        del reader

    return converted


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input_bag", help="Input ROS 2 bag directory")
    parser.add_argument("output_bag", help="New output ROS 2 bag directory")
    parser.add_argument(
        "--input-topic",
        default=INPUT_TOPIC,
        help="PX4 local-position topic (default: %(default)s)",
    )
    parser.add_argument(
        "--output-topic",
        default=OUTPUT_TOPIC,
        help="NavSatFix output topic (default: %(default)s)",
    )
    parser.add_argument(
        "--origin-lat", type=float, required=True, help="Origin latitude in degrees"
    )
    parser.add_argument(
        "--origin-lon", type=float, required=True, help="Origin longitude in degrees"
    )
    parser.add_argument(
        "--origin-alt", type=float, required=True, help="Origin altitude in meters"
    )
    parser.add_argument(
        "--frame-id", default="gps", help="NavSatFix frame_id (default: %(default)s)"
    )
    args = parser.parse_args()

    try:
        converted = convert(args)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, "ERROR: {}\n".format(error))

    print(
        "Wrote {} NavSatFix messages to {} on {}".format(
            converted, args.output_bag, args.output_topic
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
